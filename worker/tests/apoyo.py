"""Apoyo para las pruebas: configuración, un backend HTTP falso y el contexto de IA de una audiencia ficticia."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from worker.config import Config


def config(pipeline_dir: Path, **cambios) -> Config:
    valores = dict(servidor_url="http://127.0.0.1:9", worker_id="prueba", pipeline_dir=pipeline_dir,
                   llm_archivo="modelo-q8.gguf")
    valores.update(cambios)
    return Config(**valores)


class ServidorFalso:
    """Backend mínimo en un hilo. `rutas[(metodo, ruta)]` = (estado, cuerpo, encabezados) o una función."""

    def __init__(self):
        self.rutas: dict = {}
        self.pedidos: list[dict] = []
        self.audio = b""
        self.respetar_range = True
        servidor = self

        class Manejador(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _atender(self):
                largo = int(self.headers.get("Content-Length") or 0)
                cuerpo = self.rfile.read(largo) if largo else b""
                servidor.pedidos.append({"metodo": self.command, "ruta": self.path,
                                         "encabezados": dict(self.headers), "cuerpo": cuerpo})
                if self.path.endswith("/audio") and self.command == "GET":
                    return self._audio()
                r = servidor.rutas.get((self.command, self.path), (404, {"detail": "no existe"}, {}))
                if callable(r):
                    r = r(cuerpo)
                estado, datos, extra = (r + ({},))[:3] if len(r) == 2 else r
                contenido = b"" if datos is None else json.dumps(datos).encode()
                self.send_response(estado)
                for k, v in extra.items():
                    self.send_header(k, v)
                if contenido:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(contenido)))
                self.end_headers()
                self.wfile.write(contenido)

            def _audio(self):
                datos, estado = servidor.audio, 200
                rango = self.headers.get("Range")
                if rango and servidor.respetar_range:
                    inicio = int(rango.split("=")[1].rstrip("-"))
                    if inicio >= len(datos):
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    datos, estado = datos[inicio:], 206
                import hashlib
                self.send_response(estado)
                self.send_header("X-Checksum-SHA256", hashlib.sha256(servidor.audio).hexdigest())
                self.send_header("Content-Length", str(len(datos)))
                self.end_headers()
                self.wfile.write(datos)

            do_GET = do_POST = do_PUT = _atender

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._hilo = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._hilo.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


# Los 26 actos del backend (TipoActo): código, tipo de redacción, sección por defecto, requiere destino
_ACTOS = [
    ("PEDIR_ACREDITACION", "FORMULA", "ACREDITACION", False), ("ACREDITACION_PARTE", "FUERA", "ACREDITACION", False),
    ("PEDIR_NOTIFICACION", "FORMULA", "ACREDITACION", True), ("INFORME_NOTIFICACION", "INFORME", "ACREDITACION", True),
    ("PEDIR_INCIDENTES", "FORMULA", "INCIDENCIAS", False), ("INFORME_INCIDENTE", "INFORME", "INCIDENCIAS", False),
    ("RESOLUCION", "OFICIAL", "INCIDENCIAS", False), ("CONCEDER_PALABRA", "FORMULA", None, True),
    ("TRASLADO", "FORMULA", None, True), ("ARGUMENTO", "RESUMEN", None, False), ("REPLICA", "RESUMEN", None, False),
    ("DUPLICA", "RESUMEN", None, False), ("PREGUNTAR_MAGISTRADOS", "FORMULA", None, False),
    ("RESPUESTA_JUEZ", "BREVE", None, False), ("PREGUNTA_JUEZ", "RESUMEN", None, False),
    ("RESPUESTA", "RESUMEN", None, False), ("PEDIR_APELACION", "FORMULA", "APELACION", False),
    ("INFORME_APELACION", "INFORME", "APELACION", False), ("DIFERIR_FALLO", "FORMULA", "EMISION", False),
    ("AUTORIZA_CASILLA", "BREVE", "EMISION", False), ("DISPOSICION", "FORMULA", "EMISION", False),
    ("INSTALACION", "FUERA", None, False), ("CIERRE", "FUERA", None, False), ("OMITIR", "FUERA", None, False),
    ("NO_TRANSCRIBIBLE", "FUERA", None, False), ("SIN_CLASIFICAR", "FUERA", None, False),
]


def intervencion(id_, orden, hablante, texto, acto, **extra) -> dict:
    i = {"id": id_, "orden": orden, "inicioSeg": orden * 30.0, "finSeg": orden * 30.0 + 20, "hablante": hablante,
         "lado": None, "texto": texto, "acto": acto, "seccion": None, "destino": None,
         "clasificacionManual": False, "textoManual": False, "redactar": False}
    i.update(extra)
    return i


def contexto(tipo: str, intervenciones: list[dict]) -> dict:
    return {
        "trabajoId": 7, "tipo": tipo, "tipoResolucion": "SENTENCIA", "apelante": "DEMANDADO",
        "actos": [{"codigo": c, "etiqueta": c.replace("_", " ").capitalize(), "tipoRedaccion": t,
                   "seccionPorDefecto": s, "requiereConfirmacion": False, "requiereDestino": d,
                   "entraEnActa": t != "FUERA"} for c, t, s, d in _ACTOS],
        "secciones": [{"codigo": c, "etiqueta": c.capitalize()} for c in ("ACREDITACION", "INCIDENCIAS", "APELACION", "EMISION")],
        "subtiposIncidencia": ["Apersonamiento", "Nulidad de notificación", "Medios de prueba",
                               "Apelación sin efecto suspensivo", "Otros"],
        "intervenciones": intervenciones,
    }
