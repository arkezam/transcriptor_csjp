"""Servidor llama.cpp (servicio llm de docker compose): arrancarlo, esperar el modelo y pedirle JSON.

El esquema JSON va en response_format: llama.cpp lo convierte en una gramática y el modelo no
puede responder fuera de él (por ejemplo, un acto que no está en la lista cerrada).
"""
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request

from .config import Config
from .pipeline import Cancelado, Compose

log = logging.getLogger(__name__)

PENSAMIENTO = re.compile(r"<think>.*?</think>", re.DOTALL)


class LlmNoConfigurado(Exception):
    """El PC no tiene un modelo de lenguaje: reintentar no sirve hasta que alguien lo configure."""


class LlmNoDisponible(Exception):
    """El servidor del LLM no arrancó o no responde: se reintenta el trabajo más tarde."""


class RespuestaInvalida(Exception):
    """La respuesta no es el JSON pedido, se cortó por largo o el pedido no entra en el contexto."""


def leer_json(texto: str) -> dict:
    """El objeto JSON de la respuesta, sin el razonamiento <think> ni texto alrededor."""
    limpio = PENSAMIENTO.sub("", texto or "")
    inicio, fin = limpio.find("{"), limpio.rfind("}")
    if inicio < 0 or fin < inicio:
        raise RespuestaInvalida("La respuesta no trae un objeto JSON.")
    try:
        datos = json.loads(limpio[inicio:fin + 1])
    except ValueError as e:
        raise RespuestaInvalida(f"JSON inválido: {e}") from None
    if not isinstance(datos, dict):
        raise RespuestaInvalida("La respuesta no es un objeto JSON.")
    return datos


class ServidorLlm:
    SERVICIO = "llm"
    PERFIL = "llm"

    def __init__(self, cfg: Config, compose: Compose):
        self.cfg = cfg
        self.compose = compose
        self._cargado = False
        self._ultimo_uso: float | None = None

    @property
    def modelo(self) -> str:
        return self.cfg.llm_modelo or "sin-modelo"

    def salud(self) -> int | None:
        """200 si el modelo está cargado, 503 mientras carga, None si el servidor no responde."""
        try:
            with urllib.request.urlopen(f"{self.cfg.llm_url}/health", timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            e.close()
            return e.code
        except (urllib.error.URLError, OSError, TimeoutError):
            return None

    def asegurar_cargado(self, cancelado: threading.Event | None = None) -> None:
        if not self.cfg.llm_archivo:
            raise LlmNoConfigurado("El PC no tiene un modelo de lenguaje: falta LLM_ARCHIVO en el .env del pipeline.")
        archivo = self.cfg.pipeline_dir / "models" / "llm" / self.cfg.llm_archivo
        if not archivo.is_file():
            raise LlmNoConfigurado(f"No existe models/llm/{self.cfg.llm_archivo} en el PC.")
        if self.salud() == 200:
            self._marcar_uso()
            return
        log.info("Se carga el LLM %s", self.modelo)
        t0 = time.monotonic()
        try:
            self.compose.levantar(self.SERVICIO, self.PERFIL)
        except (RuntimeError, OSError) as e:
            raise LlmNoDisponible(f"No arrancó el contenedor del LLM: {e}") from e
        while time.monotonic() - t0 < self.cfg.llm_espera_carga_seg:
            if cancelado is not None and cancelado.wait(2):
                raise Cancelado("carga del LLM")
            if cancelado is None:
                time.sleep(2)
            if self.salud() == 200:
                log.info("LLM listo en %.0f s", time.monotonic() - t0)
                self._marcar_uso()
                return
        raise LlmNoDisponible(f"El LLM no terminó de cargar en {self.cfg.llm_espera_carga_seg:.0f} s. "
                              f"Revisa: docker compose --profile llm logs llm")

    def detener(self) -> None:
        """Libera la GPU (antes de transcribir: Canary y pyannote no comparten la GPU con el LLM)."""
        if not self._cargado and self.salud() is None:
            return
        log.info("Se detiene el LLM para liberar la GPU")
        try:
            self.compose.detener(self.SERVICIO, self.PERFIL)
        except (RuntimeError, OSError) as e:
            log.warning("No se pudo detener el LLM: %s", e)
        self._cargado = False

    def detener_si_inactivo(self) -> None:
        if (self._cargado and self._ultimo_uso is not None
                and time.monotonic() - self._ultimo_uso > self.cfg.llm_inactivo_min * 60):
            log.info("LLM sin uso hace %g min", self.cfg.llm_inactivo_min)
            self.detener()

    def json(self, mensajes: list[dict], esquema: dict, nombre: str, max_tokens: int, semilla: int = 7) -> dict:
        cuerpo = {
            "model": self.modelo,
            "messages": mensajes,
            "temperature": self.cfg.llm_temperatura,
            "seed": semilla,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": nombre, "strict": True, "schema": esquema}},
            "chat_template_kwargs": {"enable_thinking": self.cfg.llm_pensar},
        }
        pedido = urllib.request.Request(f"{self.cfg.llm_url}/v1/chat/completions", method="POST",
                                        data=json.dumps(cuerpo, ensure_ascii=False).encode("utf-8"),
                                        headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(pedido, timeout=self.cfg.llm_tiempo_respuesta_seg) as r:
                contenido_http = r.read()
            self._marcar_uso()
            datos = json.loads(contenido_http)
        except urllib.error.HTTPError as e:
            detalle = e.read()[:300].decode("utf-8", "replace")
            e.close()
            if e.code >= 500:
                raise LlmNoDisponible(f"El LLM respondió HTTP {e.code}: {detalle}") from None
            raise RespuestaInvalida(f"El LLM rechazó el pedido (HTTP {e.code}): {detalle}") from None
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise LlmNoDisponible(f"El LLM no responde: {getattr(e, 'reason', None) or e}") from e
        except ValueError as e:
            raise RespuestaInvalida(f"El LLM no devolvió JSON: {e}") from None
        try:
            opcion = datos["choices"][0]
            contenido = opcion["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise RespuestaInvalida("Respuesta sin choices[0].message.") from None
        if opcion.get("finish_reason") == "length":
            raise RespuestaInvalida("La respuesta se cortó por largo (max_tokens).")
        return leer_json(contenido)

    def _marcar_uso(self) -> None:
        self._cargado = True
        self._ultimo_uso = time.monotonic()
