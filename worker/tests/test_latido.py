import threading
import time
import unittest

from worker.api import ServidorNoDisponible, TrabajoPerdido
from worker.latido import Latido


class ApiLatidos:
    def __init__(self, errores=()):
        self.errores = list(errores)
        self.latidos: list[tuple] = []
        self.recibido = threading.Event()

    def latido(self, tid, paso, avance):
        self.latidos.append((paso, avance))
        self.recibido.set()
        if self.errores:
            raise self.errores.pop(0)
        return {}


def esperar(condicion, segundos=5.0) -> bool:
    limite = time.monotonic() + segundos
    while time.monotonic() < limite:
        if condicion():
            return True
        time.sleep(0.02)
    return False


class LatidoTests(unittest.TestCase):
    def test_envia_al_empezar_y_cuando_cambia_el_paso(self):
        api = ApiLatidos()
        lat = Latido(api, 5, intervalo=3600).iniciar()
        self.assertTrue(esperar(lambda: len(api.latidos) == 1))
        lat.actualizar("ASR", 42.7)
        self.assertTrue(esperar(lambda: ("ASR", 42) in api.latidos))
        lat.actualizar(avance=60)  # sin cambio de paso: espera al próximo latido
        time.sleep(0.2)
        self.assertEqual(len(api.latidos), 2)
        lat.parar()

    def test_409_marca_perdido_y_corta_el_trabajo(self):
        api = ApiLatidos([TrabajoPerdido("409")])
        cancelado = threading.Event()
        lat = Latido(api, 5, intervalo=3600, al_perder=cancelado.set).iniciar()
        self.assertTrue(cancelado.wait(5))
        self.assertTrue(lat.perdido.is_set())
        lat.parar()

    def test_sin_servidor_sigue_intentando(self):
        api = ApiLatidos([ServidorNoDisponible("túnel caído")])
        cancelado = threading.Event()
        lat = Latido(api, 5, intervalo=0.05, al_perder=cancelado.set).iniciar()
        self.assertTrue(esperar(lambda: len(api.latidos) >= 3))
        self.assertFalse(lat.perdido.is_set())
        self.assertFalse(cancelado.is_set())
        lat.parar()


if __name__ == "__main__":
    unittest.main()
