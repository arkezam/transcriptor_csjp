import contextlib
import json
import tempfile
import threading
import unittest
from pathlib import Path

from worker.api import ServidorNoDisponible, TrabajoPerdido
from worker.llm import LlmNoConfigurado
from worker.pipeline import AudioInvalido, Cancelado, PasoFallido
from worker.tests.apoyo import config
from worker.worker import Worker

UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"
TRABAJO = {"id": 5, "tipo": "TRANSCRIPCION", "uuid": UUID, "extensionAudio": "flac", "sha256Audio": "ab" * 32,
           "duracionAudioSeg": 10.0, "minHablantes": 4, "maxHablantes": 9}


class ApiFalsa:
    def __init__(self, trabajos=()):
        self.trabajos = list(trabajos)
        self.eventos: list[tuple] = []
        self.fallas_subida = 0

    def reclamar(self):
        return self.trabajos.pop(0) if self.trabajos else None

    def latido(self, tid, paso, avance):
        self.eventos.append(("latido", paso))
        return {}

    def bajar_audio(self, t, destino):
        self.eventos.append(("audio", destino.name))
        destino.write_bytes(b"flac")
        return destino

    def subir_transcripcion(self, tid, datos):
        if self.fallas_subida:
            self.fallas_subida -= 1
            raise ServidorNoDisponible("túnel caído")
        self.eventos.append(("transcripcion", json.loads(datos)))

    def contexto(self, tid):
        self.eventos.append(("contexto", tid))
        return {"tipo": "ANALISIS_IA", "intervenciones": []}

    def subir_analisis(self, tid, resultado):
        self.eventos.append(("analisis", resultado))

    def falla(self, tid, paso, mensaje, reintentable):
        self.eventos.append(("falla", mensaje, reintentable))

    def tipos(self) -> list[str]:
        return [e[0] for e in self.eventos if e[0] != "latido"]


class PipelineFalso:
    def __init__(self, base: Path, error: Exception | None = None, al_transcribir=None, libre=True):
        self.base = base
        self.error = error
        self.al_transcribir = al_transcribir
        self.libre = libre
        self.borrados: list[str] = []

    def directorio(self, uuid):
        return self.base / uuid

    @contextlib.contextmanager
    def candado(self):
        yield self.libre

    def transcribir(self, t, original, progreso, cancelado):
        progreso("ASR", 30)
        if self.al_transcribir:
            self.al_transcribir(cancelado)
        if self.error:
            raise self.error
        salida = original.parent / "transcript.json"
        salida.write_text(json.dumps({"utterances": [{"start": 0, "end": 1, "speaker_id": "SPEAKER_00", "text": "hola"}]},
                                     indent=1), encoding="utf-8")
        return salida

    def borrar(self, uuid):
        self.borrados.append(uuid)

    def purgar(self):
        return 0

    def limpiar_contenedores(self):
        pass


class LlmFalso:
    def __init__(self, error=None):
        self.error = error
        self.eventos: list[str] = []

    def detener(self):
        self.eventos.append("detener")

    def detener_si_inactivo(self):
        pass

    def asegurar_cargado(self, cancelado=None):
        if self.error:
            raise self.error
        self.eventos.append("cargar")


class AnalizadorFalso:
    def procesar(self, ctx, progreso, cancelado):
        progreso("REDACCION", 50)
        return {"modelo": "m", "versionPrompt": "v", "clasificaciones": [], "redacciones": []}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        Worker.ESPERAS = (0, 0, 0)

    def tearDown(self):
        self.tmp.cleanup()

    def _worker(self, trabajos=(TRABAJO,), pipeline=None, llm=None):
        api = ApiFalsa(trabajos)
        pipeline = pipeline or PipelineFalso(self.dir)
        llm = llm or LlmFalso()
        w = Worker(config(self.dir, latido_seg=3600), api, pipeline, llm, AnalizadorFalso())
        return w, api, pipeline, llm

    def test_transcripcion_completa(self):
        w, api, pipeline, llm = self._worker()
        self.assertTrue(w.vuelta())
        self.assertEqual(llm.eventos, ["detener"])
        self.assertEqual(api.tipos(), ["audio", "transcripcion"])
        subido = next(e[1] for e in api.eventos if e[0] == "transcripcion")
        self.assertEqual(subido["utterances"][0]["text"], "hola")
        self.assertEqual(pipeline.borrados, [UUID])

    def test_sin_trabajo_no_hace_nada(self):
        w, api, _, _ = self._worker(trabajos=())
        self.assertFalse(w.vuelta())
        self.assertEqual(api.eventos, [])

    def test_pipeline_ocupado_no_reclama(self):
        w, api, _, _ = self._worker(pipeline=PipelineFalso(self.dir, libre=False))
        self.assertFalse(w.vuelta())
        self.assertEqual(len(api.trabajos), 1)

    def test_audio_invalido_no_se_reintenta_y_se_borra(self):
        w, api, pipeline, _ = self._worker(pipeline=PipelineFalso(self.dir, error=AudioInvalido("El WAV dura 6 s")))
        w.vuelta()
        self.assertEqual(api.eventos[-1], ("falla", "El WAV dura 6 s", False))
        self.assertEqual(pipeline.borrados, [UUID])

    def test_paso_fallido_se_reintenta_y_se_conservan_los_archivos(self):
        w, api, pipeline, _ = self._worker(pipeline=PipelineFalso(self.dir, error=PasoFallido("ASR", "código 1")))
        w.vuelta()
        self.assertEqual(api.eventos[-1], ("falla", "ASR: código 1", True))
        self.assertEqual(pipeline.borrados, [])

    def test_trabajo_reasignado_no_informa_falla(self):
        w, api, _, _ = self._worker(pipeline=PipelineFalso(self.dir, error=TrabajoPerdido("409")))
        w.vuelta()
        self.assertNotIn("falla", api.tipos())

    def test_detener_el_worker_devuelve_el_trabajo_a_la_cola(self):
        def al_transcribir(cancelado):
            w.parar()
            self.assertTrue(cancelado.is_set())
            raise Cancelado("ASR")

        w, api, _, _ = self._worker(pipeline=PipelineFalso(self.dir, al_transcribir=al_transcribir))
        w.vuelta()
        self.assertEqual(api.eventos[-1], ("falla", "El worker se detuvo durante el trabajo.", True))

    def test_entrega_reintenta_si_el_servidor_no_responde(self):
        w, api, _, _ = self._worker()
        api.fallas_subida = 2
        w.vuelta()
        self.assertEqual(api.tipos(), ["audio", "transcripcion"])

    def test_analisis_carga_el_llm_y_entrega(self):
        w, api, _, llm = self._worker(trabajos=({"id": 6, "tipo": "ANALISIS_IA"},))
        w.vuelta()
        self.assertEqual(llm.eventos, ["cargar"])
        self.assertEqual(api.tipos(), ["contexto", "analisis"])

    def test_sin_llm_configurado_no_se_reintenta(self):
        w, api, _, _ = self._worker(trabajos=({"id": 6, "tipo": "REDACCION"},),
                                    llm=LlmFalso(error=LlmNoConfigurado("falta LLM_ARCHIVO")))
        w.vuelta()
        self.assertEqual(api.eventos[-1], ("falla", "falta LLM_ARCHIVO", False))

    def test_ejecutar_una_vez_termina_tras_un_trabajo(self):
        w, api, _, _ = self._worker()
        hilo = threading.Thread(target=w.ejecutar, kwargs={"una_vez": True})
        hilo.start()
        hilo.join(10)
        self.assertFalse(hilo.is_alive())
        self.assertIn("transcripcion", api.tipos())

    def test_al_terminar_apaga_el_llm(self):
        w, _, _, llm = self._worker(trabajos=({"id": 6, "tipo": "REDACCION"},))
        hilo = threading.Thread(target=w.ejecutar, kwargs={"una_vez": True})
        hilo.start()
        hilo.join(10)
        self.assertFalse(hilo.is_alive())
        self.assertEqual(llm.eventos[-1], "detener")


if __name__ == "__main__":
    unittest.main()
