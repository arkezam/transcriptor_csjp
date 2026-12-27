import tempfile
import unittest
from pathlib import Path

from worker.config import Config, ConfigInvalida, leer_env


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "worker").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _escribir(self, ruta: str, texto: str) -> None:
        (self.dir / ruta).write_text(texto, encoding="utf-8")

    def test_precedencia_entorno_worker_env_y_env_del_pipeline(self):
        self._escribir(".env", "ASR_MODEL=nvidia/canary-1b-v2\nLLM_ARCHIVO=del-pipeline.gguf\nLLM_PUERTO=9000\n")
        self._escribir("worker/worker.env", "SERVIDOR_URL=http://10.50.0.1:8080/\nWORKER_ID=ryzen-01\n"
                                            "LLM_ARCHIVO=del-worker.gguf\nSONDEO_SEG=30\n")
        cfg = Config.cargar({"SONDEO_SEG": "5"}, pipeline_dir=self.dir)
        self.assertEqual(cfg.servidor_url, "http://10.50.0.1:8080")
        self.assertEqual(cfg.sondeo_seg, 5)
        self.assertEqual(cfg.llm_archivo, "del-worker.gguf")
        self.assertEqual(cfg.llm_modelo, "del-worker")
        self.assertEqual(cfg.llm_url, "http://127.0.0.1:9000")
        self.assertEqual(cfg.asr_model, "nvidia/canary-1b-v2")

    def test_falta_el_servidor(self):
        with self.assertRaises(ConfigInvalida) as e:
            Config.cargar({"WORKER_ID": "x"}, pipeline_dir=self.dir)
        self.assertIn("SERVIDOR_URL", str(e.exception))

    def test_numero_invalido_nombra_la_clave(self):
        with self.assertRaises(ConfigInvalida) as e:
            Config.cargar({"SERVIDOR_URL": "http://a", "WORKER_ID": "x", "LLM_LOTE": "treinta"}, pipeline_dir=self.dir)
        self.assertIn("LLM_LOTE", str(e.exception))

    def test_diarizador_desconocido(self):
        with self.assertRaises(ConfigInvalida):
            Config.cargar({"SERVIDOR_URL": "http://a", "WORKER_ID": "x", "DIAR_BACKEND": "otro"}, pipeline_dir=self.dir)

    def test_leer_env_quita_comillas_y_comentarios(self):
        self._escribir("x.env", "# comentario\nA='uno'\nexport B=\"dos\"\n\nC=tres=cuatro\n")
        self.assertEqual(leer_env(self.dir / "x.env"), {"A": "uno", "B": "dos", "C": "tres=cuatro"})


if __name__ == "__main__":
    unittest.main()
