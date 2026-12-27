"""Latido: renueva el plazo del trabajo e informa el paso y el avance que ve el portal."""
import logging
import threading

from .api import ErrorApi, TrabajoPerdido

log = logging.getLogger(__name__)


class Latido:
    """Hilo que envía un latido al empezar, cada `intervalo` segundos y cada vez que cambia el paso.

    Si el servidor responde 409 (venció el plazo y reasignó el trabajo), marca `perdido` y llama a
    `al_perder`, que corta el paso en curso. Si el servidor no responde, sigue intentando: el plazo
    (10 min) deja margen para varios latidos fallidos.
    """

    def __init__(self, api, trabajo_id: int, intervalo: float, al_perder=None):
        self.api = api
        self.trabajo_id = trabajo_id
        self.intervalo = intervalo
        self.perdido = threading.Event()
        self._al_perder = al_perder
        self._paso: str | None = None
        self._avance = 0
        self._candado = threading.Lock()
        self._despertar = threading.Event()
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._bucle, name=f"latido-{trabajo_id}", daemon=True)

    @property
    def paso(self) -> str | None:
        with self._candado:
            return self._paso

    def iniciar(self) -> "Latido":
        self._hilo.start()
        return self

    def actualizar(self, paso: str | None = None, avance: float | None = None) -> None:
        nuevo_paso = False
        with self._candado:
            if paso and paso != self._paso:
                self._paso, nuevo_paso = paso, True
            if avance is not None:
                self._avance = max(0, min(100, int(avance)))
        if nuevo_paso:
            self._despertar.set()  # el portal muestra el paso nuevo sin esperar al próximo latido

    def parar(self) -> None:
        self._parar.set()
        self._despertar.set()
        if self._hilo.is_alive() and self._hilo is not threading.current_thread():
            self._hilo.join(timeout=45)

    def _bucle(self) -> None:
        while not self._parar.is_set():
            self._enviar()
            self._despertar.wait(self.intervalo)
            self._despertar.clear()

    def _enviar(self) -> None:
        with self._candado:
            paso, avance = self._paso, self._avance
        try:
            self.api.latido(self.trabajo_id, paso, avance)
        except TrabajoPerdido:
            if self._parar.is_set():
                return  # el trabajo ya se entregó: el 409 es de un latido que se cruzó con la entrega
            log.warning("Trabajo %s: el servidor lo reasignó (venció el plazo). Se abandona.", self.trabajo_id)
            self.perdido.set()
            self._parar.set()
            if self._al_perder:
                self._al_perder()
        except ErrorApi as e:
            log.warning("Trabajo %s: latido sin respuesta (%s). Se reintenta.", self.trabajo_id, e)
        except Exception:
            log.exception("Trabajo %s: error inesperado en el latido", self.trabajo_id)
