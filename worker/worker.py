"""Bucle principal: toma el candado del pipeline, reclama un trabajo, lo procesa y entrega el resultado.

Qué pasa si algo sale mal:
- El servidor no responde: se espera cada vez más (hasta 5 min) y se sigue intentando.
- El servidor reasignó el trabajo (409): se abandona sin informar nada.
- El worker se detiene (systemctl stop, reinicio): corta el contenedor e informa una falla
  reintentable, para que el trabajo vuelva a la cola sin esperar el plazo.
- El audio no sirve o el PC no tiene LLM: falla no reintentable.
- Cualquier otro error: falla reintentable. Los archivos del trabajo se conservan
  RETENER_FALLIDOS_HORAS para retomarlo sin repetir los pasos ya hechos.
"""
import json
import logging
import threading
import time

from .api import AudioCorrupto, ErrorApi, ServidorNoDisponible, SolicitudRechazada, TrabajoPerdido
from .latido import Latido
from .llm import LlmNoConfigurado, LlmNoDisponible, RespuestaInvalida
from .pipeline import EXTENSION, AudioInvalido, Cancelado, PasoFallido

log = logging.getLogger(__name__)

TIPOS_IA = ("ANALISIS_IA", "REDACCION")


class Worker:
    # Esperas entre reintentos de una llamada al servidor durante un trabajo (unos 5 min en total)
    ESPERAS = (5, 10, 20, 40, 60, 60, 60, 60)
    ESPERA_MAXIMA_SIN_SERVIDOR = 300

    def __init__(self, cfg, api, pipeline, llm, analizador):
        self.cfg = cfg
        self.api = api
        self.pipeline = pipeline
        self.llm = llm
        self.analizador = analizador
        self.detenido = threading.Event()
        self._cancelado_actual: threading.Event | None = None
        self._ocupado_avisado = False

    def parar(self) -> None:
        """Desde el manejador de SIGTERM: termina el bucle y corta el trabajo en curso."""
        self.detenido.set()
        if self._cancelado_actual is not None:
            self._cancelado_actual.set()

    def ejecutar(self, una_vez: bool = False) -> None:
        self.pipeline.limpiar_contenedores()
        self.pipeline.purgar()
        espera = self.cfg.sondeo_seg
        sin_servidor = False
        while not self.detenido.is_set():
            hubo = False
            try:
                hubo = self.vuelta()
                if sin_servidor:
                    log.info("Se recuperó la conexión con el servidor")
                    sin_servidor = False
                espera = self.cfg.sondeo_seg
            except ServidorNoDisponible as e:
                if not sin_servidor:
                    log.warning("Servidor no disponible (%s). Se reintenta cada vez más espaciado.", e)
                    sin_servidor = True
                espera = min(espera * 2, self.ESPERA_MAXIMA_SIN_SERVIDOR)
            except SolicitudRechazada as e:
                log.error("El servidor rechazó el pedido de trabajo: %s", e)
                espera = self.ESPERA_MAXIMA_SIN_SERVIDOR
            if una_vez and hubo:
                break
            if not hubo:
                self.llm.detener_si_inactivo()
                self.pipeline.purgar()
                self.detenido.wait(espera)
        # Al salir (--una-vez o Ctrl+C) nadie más apagaría el LLM: quedaría ocupando la GPU.
        self.llm.detener()

    def vuelta(self) -> bool:
        """Un intento de reclamar y procesar. False si no había trabajo o el pipeline estaba ocupado."""
        with self.pipeline.candado() as tomado:
            if not tomado:
                if not self._ocupado_avisado:
                    log.info("Otra corrida (run.sh) usa el pipeline: se espera a que termine para reclamar")
                    self._ocupado_avisado = True
                return False
            self._ocupado_avisado = False
            trabajo = self.api.reclamar()
            if not trabajo:
                return False
            self.procesar(trabajo)
            return True

    def procesar(self, t: dict) -> None:
        tid, tipo = t["id"], t.get("tipo")
        log.info("Trabajo %s: %s", tid, tipo)
        cancelado = threading.Event()
        self._cancelado_actual = cancelado
        if self.detenido.is_set():
            cancelado.set()
        lat = Latido(self.api, tid, self.cfg.latido_seg, al_perder=cancelado.set).iniciar()
        t0 = time.monotonic()
        try:
            if tipo == "TRANSCRIPCION":
                self._transcribir(t, lat, cancelado)
            elif tipo in TIPOS_IA:
                self._analizar(t, lat, cancelado)
            else:
                raise SolicitudRechazada(f"Tipo de trabajo desconocido: {tipo}")
            log.info("Trabajo %s: entregado en %.0f s", tid, time.monotonic() - t0)
        except (Cancelado, TrabajoPerdido):
            if lat.perdido.is_set() or not self.detenido.is_set():
                log.warning("Trabajo %s: abandonado (el servidor lo reasignó)", tid)
            else:
                log.warning("Trabajo %s: el worker se detiene; vuelve a la cola", tid)
                self._informar(tid, lat.paso, "El worker se detuvo durante el trabajo.", True)
        except (AudioInvalido, LlmNoConfigurado, SolicitudRechazada) as e:
            log.error("Trabajo %s: %s (no se reintenta)", tid, e)
            self._informar(tid, lat.paso, str(e), False)
            if tipo == "TRANSCRIPCION" and t.get("uuid"):
                self._borrar(t["uuid"])
        except Exception as e:
            if isinstance(e, (PasoFallido, ErrorApi, LlmNoDisponible, RespuestaInvalida)):
                log.error("Trabajo %s: %s", tid, _describir(e))
            else:
                log.exception("Trabajo %s: error inesperado en %s", tid, lat.paso)
            self._informar(tid, lat.paso, _describir(e), True)
        finally:
            lat.parar()
            self._cancelado_actual = None

    # ---------- tipos de trabajo

    def _transcribir(self, t: dict, lat: Latido, cancelado: threading.Event) -> None:
        self.llm.detener()  # Canary y pyannote necesitan la GPU entera
        lat.actualizar("PREP", 0)
        extension = (t.get("extensionAudio") or "").lower().lstrip(".")
        if not EXTENSION.match(extension):
            raise SolicitudRechazada(f"Extensión de audio no válida: {extension!r}")
        carpeta = self.pipeline.directorio(t["uuid"])
        carpeta.mkdir(parents=True, exist_ok=True)
        original = carpeta / f"original.{extension}"
        self._con_reintentos(lambda: self._descargar(t, original), cancelado)
        transcript = self.pipeline.transcribir(t, original, lat.actualizar, cancelado)
        # Compacto y validado: un JSON roto no llega al servidor
        datos = json.dumps(json.loads(transcript.read_bytes()), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        lat.actualizar("UNION", 99)
        self._con_reintentos(lambda: self.api.subir_transcripcion(t["id"], datos), cancelado)
        lat.parar()
        self._borrar(t["uuid"])

    def _analizar(self, t: dict, lat: Latido, cancelado: threading.Event) -> None:
        lat.actualizar("CLASIFICACION" if t["tipo"] == "ANALISIS_IA" else "REDACCION", 0)
        ctx = self._con_reintentos(lambda: self.api.contexto(t["id"]), cancelado)
        self.llm.asegurar_cargado(cancelado)
        resultado = self.analizador.procesar(ctx, lat.actualizar, cancelado)
        self._con_reintentos(lambda: self.api.subir_analisis(t["id"], resultado), cancelado)
        lat.parar()

    # ---------- auxiliares

    def _descargar(self, t: dict, destino):
        try:
            return self.api.bajar_audio(t, destino)
        except AudioCorrupto as e:
            log.warning("Trabajo %s: %s Se descarga de nuevo.", t["id"], e)
            return self.api.bajar_audio(t, destino)

    def _con_reintentos(self, accion, cancelado: threading.Event):
        """Repite la llamada mientras el servidor no responda. Un 409 sube enseguida."""
        for espera in (*self.ESPERAS, None):
            if cancelado.is_set():
                raise Cancelado("llamada al servidor")
            try:
                return accion()
            except ServidorNoDisponible as e:
                if espera is None:
                    raise
                log.warning("Servidor no disponible (%s); se reintenta en %d s", e, espera)
                if cancelado.wait(espera):
                    raise Cancelado("llamada al servidor") from None

    def _informar(self, trabajo_id: int, paso: str | None, mensaje: str, reintentable: bool) -> None:
        try:
            self.api.falla(trabajo_id, paso, mensaje, reintentable)
        except TrabajoPerdido:
            pass
        except ErrorApi as e:
            log.warning("Trabajo %s: no se pudo informar la falla (%s); el servidor la verá al vencer el plazo",
                        trabajo_id, e)

    def _borrar(self, uuid: str) -> None:
        try:
            self.pipeline.borrar(uuid)
        except Exception:
            log.exception("No se pudieron borrar los archivos de %s; se purgarán más tarde", uuid)


def _describir(e: Exception) -> str:
    if isinstance(e, (PasoFallido, ErrorApi)):
        return str(e)
    if isinstance(e, (LlmNoDisponible, RespuestaInvalida)):
        return f"LLM: {e}"
    return f"{type(e).__name__}: {e}"
