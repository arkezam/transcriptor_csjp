import hashlib
import json
import socket
import tempfile
import unittest
from pathlib import Path

from worker.api import Api, AudioCorrupto, ServidorNoDisponible, SolicitudRechazada, TrabajoPerdido
from worker.tests.apoyo import ServidorFalso, config

BASE = "/api/worker/trabajos"


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.srv = ServidorFalso().__enter__()
        self.api = Api(config(self.dir, servidor_url=self.srv.url, worker_id="ryzen-01"))

    def tearDown(self):
        self.srv.__exit__()
        self.tmp.cleanup()

    def test_reclamar_sin_trabajo_devuelve_none(self):
        self.srv.rutas[("POST", f"{BASE}/reclamar")] = (204, None)
        self.assertIsNone(self.api.reclamar())

    def test_reclamar_se_identifica_y_devuelve_el_trabajo(self):
        self.srv.rutas[("POST", f"{BASE}/reclamar")] = (200, {"id": 5, "tipo": "TRANSCRIPCION"})
        self.assertEqual(self.api.reclamar()["id"], 5)
        self.assertEqual(self.srv.pedidos[-1]["encabezados"]["X-Worker"], "ryzen-01")

    def test_latido_envia_paso_y_avance(self):
        self.srv.rutas[("PUT", f"{BASE}/5/latido")] = (200, {"plazoHasta": "2026-12-25T10:00:00Z"})
        self.api.latido(5, "ASR", 40)
        self.assertEqual(json.loads(self.srv.pedidos[-1]["cuerpo"]), {"paso": "ASR", "avance": 40})

    def test_409_es_trabajo_perdido(self):
        self.srv.rutas[("PUT", f"{BASE}/5/latido")] = (409, {"detail": "ya no está asignado"})
        with self.assertRaises(TrabajoPerdido):
            self.api.latido(5, "ASR", 40)

    def test_500_es_servidor_no_disponible(self):
        self.srv.rutas[("POST", f"{BASE}/reclamar")] = (500, {"title": "Error"})
        with self.assertRaises(ServidorNoDisponible):
            self.api.reclamar()

    def test_400_es_solicitud_rechazada_con_el_detalle(self):
        self.srv.rutas[("PUT", f"{BASE}/5/resultados/transcripcion")] = (400, {"detail": "utterances: no debe ser nulo"})
        with self.assertRaises(SolicitudRechazada) as e:
            self.api.subir_transcripcion(5, b"{}")
        self.assertIn("utterances", str(e.exception))

    def test_servidor_caido_es_no_disponible(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            puerto = s.getsockname()[1]
        api = Api(config(self.dir, servidor_url=f"http://127.0.0.1:{puerto}"))
        with self.assertRaises(ServidorNoDisponible):
            api.reclamar()

    def test_falla_recorta_el_mensaje(self):
        self.srv.rutas[("POST", f"{BASE}/5/falla")] = (204, None)
        self.api.falla(5, "ASR", "x" * 2500, True)
        cuerpo = json.loads(self.srv.pedidos[-1]["cuerpo"])
        self.assertEqual(len(cuerpo["mensaje"]), 2000)
        self.assertEqual((cuerpo["paso"], cuerpo["reintentable"]), ("ASR", True))

    # ---------- audio

    def _trabajo(self, audio: bytes, huella: str | None = None) -> dict:
        self.srv.audio = audio
        return {"id": 5, "sha256Audio": huella or hashlib.sha256(audio).hexdigest()}

    def test_bajar_audio_verifica_la_huella(self):
        audio = bytes(range(256)) * 5000
        destino = self.api.bajar_audio(self._trabajo(audio), self.dir / "original.flac")
        self.assertEqual(destino.read_bytes(), audio)
        self.assertFalse((self.dir / "original.flac.part").exists())

    def test_bajar_audio_continua_un_parcial_con_range(self):
        audio = bytes(range(256)) * 5000
        (self.dir / "original.flac.part").write_bytes(audio[:300_000])
        destino = self.api.bajar_audio(self._trabajo(audio), self.dir / "original.flac")
        self.assertEqual(destino.read_bytes(), audio)
        self.assertEqual(self.srv.pedidos[-1]["encabezados"]["Range"], "bytes=300000-")

    def test_bajar_audio_empieza_de_cero_si_el_servidor_ignora_range(self):
        audio = bytes(range(256)) * 5000
        self.srv.respetar_range = False
        (self.dir / "original.flac.part").write_bytes(b"basura" * 1000)
        destino = self.api.bajar_audio(self._trabajo(audio), self.dir / "original.flac")
        self.assertEqual(destino.read_bytes(), audio)

    def test_bajar_audio_con_parcial_completo(self):
        audio = b"audio completo"
        (self.dir / "original.flac.part").write_bytes(audio)
        destino = self.api.bajar_audio(self._trabajo(audio), self.dir / "original.flac")
        self.assertEqual(destino.read_bytes(), audio)

    def test_huella_distinta_borra_el_parcial(self):
        with self.assertRaises(AudioCorrupto):
            self.api.bajar_audio(self._trabajo(b"audio", huella="0" * 64), self.dir / "original.flac")
        self.assertFalse((self.dir / "original.flac.part").exists())
        self.assertFalse((self.dir / "original.flac").exists())

    def test_audio_ya_descargado_no_se_vuelve_a_pedir(self):
        audio = b"ya estaba"
        (self.dir / "original.flac").write_bytes(audio)
        self.api.bajar_audio(self._trabajo(audio), self.dir / "original.flac")
        self.assertEqual(self.srv.pedidos, [])


if __name__ == "__main__":
    unittest.main()
