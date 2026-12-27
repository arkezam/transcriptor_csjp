"""Cliente del backend: las rutas de /api/worker/trabajos (ver README del backend, «API del worker»).

El worker siempre inicia la conexión; nadie entra al PC. Cada llamada se identifica con X-Worker.
"""
import hashlib
import json
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path

from . import VERSION
from .config import Config

log = logging.getLogger(__name__)

BLOQUE = 1 << 20
AGENTE = f"transcriptor-worker/{VERSION}"
MAX_MENSAJE_FALLA = 2000


class ErrorApi(Exception):
    def __init__(self, mensaje: str, estado: int | None = None):
        super().__init__(mensaje)
        self.estado = estado


class ServidorNoDisponible(ErrorApi):
    """Sin red, túnel caído, tiempo agotado o error 5xx: se reintenta más tarde."""


class TrabajoPerdido(ErrorApi):
    """409: venció el plazo y el servidor devolvió el trabajo a la cola. Hay que abandonarlo."""


class SolicitudRechazada(ErrorApi):
    """Otro 4xx: el servidor no acepta el pedido. Repetirlo igual no sirve."""


class AudioCorrupto(ErrorApi):
    """El audio descargado no tiene la huella SHA-256 que informó el servidor."""


def contexto_ssl(cfg: Config) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=cfg.servidor_ca) if cfg.servidor_ca else ssl.create_default_context()
    if cfg.certificado:
        ctx.load_cert_chain(cfg.certificado, cfg.clave_certificado)
    return ctx


def sha256_archivo(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while bloque := f.read(BLOQUE):
            h.update(bloque)
    return h.hexdigest()


class Api:
    def __init__(self, cfg: Config):
        self.raiz = cfg.servidor_url
        self.base = f"{cfg.servidor_url}/api/worker/trabajos"
        self.worker = cfg.worker_id
        self.ssl = contexto_ssl(cfg) if cfg.servidor_url.startswith("https:") else None

    # ---------- rutas

    def reclamar(self) -> dict | None:
        """El trabajo siguiente de la cola, o None si no hay (204)."""
        return self._json("POST", "/reclamar")

    def latido(self, trabajo_id: int, paso: str | None, avance: int | None) -> dict:
        return self._json("PUT", f"/{trabajo_id}/latido", {"paso": paso, "avance": avance})

    def contexto(self, trabajo_id: int) -> dict:
        return self._json("GET", f"/{trabajo_id}/contexto", tiempo=120)

    def subir_transcripcion(self, trabajo_id: int, transcript: bytes) -> None:
        self._json("PUT", f"/{trabajo_id}/resultados/transcripcion", transcript, tiempo=300)

    def subir_analisis(self, trabajo_id: int, resultado: dict) -> None:
        self._json("PUT", f"/{trabajo_id}/resultados/analisis", resultado, tiempo=120)

    def falla(self, trabajo_id: int, paso: str | None, mensaje: str, reintentable: bool) -> None:
        mensaje = (mensaje or "Error sin detalle").strip()
        if len(mensaje) > MAX_MENSAJE_FALLA:
            mensaje = mensaje[:MAX_MENSAJE_FALLA - 1] + "…"
        self._json("POST", f"/{trabajo_id}/falla", {"paso": paso, "mensaje": mensaje, "reintentable": reintentable})

    def salud(self) -> str:
        """Estado de /actuator/health, para el diagnóstico."""
        with self._abrir("GET", f"{self.raiz}/actuator/health", tiempo=15) as r:
            return json.loads(r.read() or b"{}").get("status", "?")

    def bajar_audio(self, trabajo: dict, destino: Path) -> Path:
        """Descarga el audio del trabajo en `destino` y verifica su huella SHA-256.

        Escribe en destino.part y lo renombra al final. Si un intento anterior dejó un .part,
        continúa desde donde quedó con Range; si el servidor responde el archivo completo, empieza de cero.
        """
        esperado = (trabajo.get("sha256Audio") or "").lower()
        if destino.is_file() and esperado and sha256_archivo(destino) == esperado:
            return destino
        parcial = destino.with_name(destino.name + ".part")
        h = hashlib.sha256()
        inicio = parcial.stat().st_size if parcial.is_file() else 0
        if inicio:
            with open(parcial, "rb") as f:
                while bloque := f.read(BLOQUE):
                    h.update(bloque)
        encabezados = {"Accept": "*/*"}
        if inicio:
            encabezados["Range"] = f"bytes={inicio}-"
        url = f"{self.base}/{trabajo['id']}/audio"
        try:
            resp = self._abrir("GET", url, encabezados=encabezados, tiempo=60)
        except SolicitudRechazada as e:
            if e.estado != 416:
                raise
            resp = None  # Range más allá del final: el .part ya estaba completo
        servidor = ""
        if resp is not None:
            with resp:
                servidor = (resp.headers.get("X-Checksum-SHA256") or "").lower()
                if inicio and resp.status != 206:
                    log.info("El servidor no continuó la descarga: se baja el audio desde el principio")
                    inicio, h = 0, hashlib.sha256()
                try:
                    with open(parcial, "ab" if inicio else "wb") as f:
                        while bloque := resp.read(BLOQUE):
                            f.write(bloque)
                            h.update(bloque)
                except (OSError, TimeoutError) as e:
                    raise ServidorNoDisponible(f"La descarga del audio se cortó: {e}") from e
        referencia = esperado or servidor
        if not referencia:
            raise SolicitudRechazada("El servidor no informó la huella del audio: no se puede verificar.")
        if esperado and servidor and esperado != servidor:
            log.warning("La huella del encabezado no coincide con la del trabajo; se usa la del trabajo")
        obtenido = h.hexdigest()
        if obtenido != referencia:
            parcial.unlink(missing_ok=True)
            raise AudioCorrupto(f"El audio descargado no tiene la huella esperada ({obtenido[:12]}… en vez de {referencia[:12]}…).")
        os.replace(parcial, destino)
        return destino

    # ---------- HTTP

    def _json(self, metodo: str, ruta: str, cuerpo=None, tiempo: float = 30):
        datos = None
        if cuerpo is not None:
            datos = cuerpo if isinstance(cuerpo, bytes) else json.dumps(cuerpo, ensure_ascii=False).encode("utf-8")
        with self._abrir(metodo, self.base + ruta, datos=datos, tiempo=tiempo) as r:
            contenido = r.read()
            if r.status == 204 or not contenido:
                return None
            return json.loads(contenido)

    def _abrir(self, metodo: str, url: str, datos: bytes | None = None, encabezados: dict | None = None,
               tiempo: float = 30):
        h = {"X-Worker": self.worker, "Accept": "application/json", "User-Agent": AGENTE}
        if datos is not None:
            h["Content-Type"] = "application/json"
        h.update(encabezados or {})
        pedido = urllib.request.Request(url, data=datos, method=metodo, headers=h)
        ruta = url[len(self.raiz):] or url
        try:
            return urllib.request.urlopen(pedido, timeout=tiempo, context=self.ssl)
        except urllib.error.HTTPError as e:
            raise _error_http(metodo, ruta, e) from None
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            motivo = getattr(e, "reason", None) or e
            raise ServidorNoDisponible(f"{metodo} {ruta}: {motivo}") from e


def _error_http(metodo: str, ruta: str, e: urllib.error.HTTPError) -> ErrorApi:
    detalle = ""
    try:
        cuerpo = e.read()
        datos = json.loads(cuerpo) if cuerpo else {}
        if isinstance(datos, dict):
            detalle = datos.get("detail") or datos.get("title") or ""
    except (ValueError, OSError):
        pass
    finally:
        e.close()
    mensaje = f"{metodo} {ruta}: HTTP {e.code}" + (f" — {detalle}" if detalle else "")
    if e.code == 409:
        return TrabajoPerdido(mensaje, e.code)
    if e.code >= 500 or e.code in (408, 429):
        return ServidorNoDisponible(mensaje, e.code)
    return SolicitudRechazada(mensaje, e.code)
