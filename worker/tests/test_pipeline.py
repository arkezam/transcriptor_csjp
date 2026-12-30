import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from worker.pipeline import AudioInvalido, Cancelado, Compose, PasoFallido, Pipeline, Resultado
from worker.tests.apoyo import config

UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def escribir_wav(path: Path, segundos: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * segundos))


class ComposeFalso:
    """Registra cada paso y escribe lo que escribiría el contenedor, en la carpeta del trabajo."""

    def __init__(self, base: Path, duracion_wav: float = 10.0, codigos: dict | None = None, lineas: dict | None = None):
        self.base = base
        self.duracion_wav = duracion_wav
        self.codigos = codigos or {}
        self.lineas = lineas or {}
        self.llamadas: list[tuple] = []

    def _local(self, ruta: str) -> Path:
        return self.base / ruta.removeprefix("/data/")

    def run(self, servicio, argumentos, *, nombre, perfil=None, al_linea=None, limite_seg=None, cancelado=None):
        self.llamadas.append((servicio, list(argumentos), perfil))
        for linea in self.lineas.get(servicio, []):
            al_linea(linea)
        codigo = self.codigos.get(servicio, 0)
        if codigo == 0:
            if argumentos[0] == "./prep.sh":
                escribir_wav(self._local(argumentos[2]), self.duracion_wav)
            elif "--out" in argumentos:
                self._local(argumentos[argumentos.index("--out") + 1]).write_text("{}", encoding="utf-8")
            elif "--out-dir" in argumentos:
                salida = self._local(argumentos[argumentos.index("--out-dir") + 1]) / "transcript.json"
                salida.write_text(json.dumps({"utterances": [], "words": []}), encoding="utf-8")
        return Resultado(codigo, ["Traceback", "RuntimeError: fallo"] if codigo else [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.progreso: list[tuple] = []

    def tearDown(self):
        self.tmp.cleanup()

    def _pipeline(self, compose=None, **cambios) -> tuple[Pipeline, ComposeFalso]:
        cfg = config(self.dir, **cambios)
        compose = compose or ComposeFalso(cfg.datos_dir)
        return Pipeline(cfg, compose), compose

    def _transcribir(self, p: Pipeline, **trabajo) -> Path:
        t = {"id": 9, "uuid": UUID, "duracionAudioSeg": 10.0, "minHablantes": 4, "maxHablantes": 9, **trabajo}
        carpeta = p.directorio(UUID)
        carpeta.mkdir(parents=True, exist_ok=True)
        original = carpeta / "original.flac"
        original.write_bytes(b"flac")
        return p.transcribir(t, original, lambda paso, avance: self.progreso.append((paso, avance)), threading.Event())

    def test_corre_los_cuatro_pasos(self):
        p, c = self._pipeline()
        transcript = self._transcribir(p)
        self.assertTrue(transcript.is_file())
        rel = f"/data/worker/{UUID}"
        self.assertEqual(c.llamadas, [
            ("merge", ["./prep.sh", f"{rel}/original.flac", f"{rel}/audio.wav"], None),
            ("asr", ["python", "asr.py", "--model", "nvidia/canary-1b-v2", "--audio", f"{rel}/audio.wav",
                     "--out", f"{rel}/asr_canary-1b-v2.json"], None),
            ("diar", ["python", "diarize.py", "--audio", f"{rel}/audio.wav", "--out", f"{rel}/diar.json",
                      "--min-speakers", "4", "--max-speakers", "9", "--voiceprints", ""], None),
            ("merge", ["python", "merge.py", "--asr", f"{rel}/asr_canary-1b-v2.json", "--diar", f"{rel}/diar.json",
                       "--out-dir", rel], None),
        ])
        self.assertEqual([x[0] for x in self.progreso], ["PREP", "ASR", "DIARIZACION", "UNION"])

    def test_frases_de_refuerzo_van_al_asr_en_un_archivo_del_trabajo(self):
        p, c = self._pipeline()
        self._transcribir(p, frases=["Néstor Huaraya", "  Puno ", "Néstor Huaraya", "", "dos\nlíneas", None])
        rel = f"/data/worker/{UUID}"
        args = c.llamadas[1][1]
        self.assertEqual(args[-2:], ["--frases", f"{rel}/frases.txt"])
        self.assertEqual((p.directorio(UUID) / "frases.txt").read_text(encoding="utf-8"),
                         "Néstor Huaraya\nPuno\ndos líneas\n")

    def test_sin_frases_no_hay_refuerzo_ni_queda_un_archivo_viejo(self):
        p, c = self._pipeline()
        carpeta = p.directorio(UUID)
        carpeta.mkdir(parents=True)
        (carpeta / "frases.txt").write_text("de otro intento\n", encoding="utf-8")
        self._transcribir(p, frases=[])
        self.assertNotIn("--frases", c.llamadas[1][1])
        self.assertFalse((carpeta / "frases.txt").exists())

    def test_whisper_tambien_recibe_las_frases(self):
        p, c = self._pipeline(asr_model="Systran/faster-whisper-large-v3")
        self._transcribir(p, frases=["Puno"])
        self.assertEqual(c.llamadas[1][0], "whisper")
        self.assertEqual(c.llamadas[1][1][-2:], ["--frases", f"/data/worker/{UUID}/frases.txt"])

    def test_whisper_y_diarizen_usan_sus_contenedores(self):
        p, c = self._pipeline(asr_model="Systran/faster-whisper-large-v3", diar_backend="diarizen", usar_huellas_voz=False)
        self._transcribir(p, minHablantes=None, maxHablantes=None)
        self.assertEqual(c.llamadas[1][:2][0], "whisper")
        self.assertEqual(c.llamadas[1][1][1], "whisper_asr.py")
        self.assertEqual(c.llamadas[2][0], "diarizen")
        self.assertEqual(c.llamadas[2][2], "alternativos")
        self.assertNotIn("--voiceprints", c.llamadas[2][1])
        self.assertNotIn("--min-speakers", c.llamadas[2][1])

    def test_con_huellas_de_voz_no_se_desactivan(self):
        p, c = self._pipeline(usar_huellas_voz=True)
        self._transcribir(p)
        self.assertNotIn("--voiceprints", c.llamadas[2][1])

    def test_retoma_sin_repetir_los_pasos_terminados(self):
        p, c = self._pipeline()
        carpeta = p.directorio(UUID)
        carpeta.mkdir(parents=True)
        escribir_wav(carpeta / "audio.wav", 10.0)
        (carpeta / "asr_canary-1b-v2.json").write_text("{}", encoding="utf-8")
        (carpeta / "diar.json").write_text("{}", encoding="utf-8")
        (carpeta / "asr_canary-1b-v2.json.part").write_text("{a medias", encoding="utf-8")
        self._transcribir(p)
        self.assertEqual([x[1][1] for x in c.llamadas], ["merge.py"])

    def test_wav_de_otra_duracion_es_audio_invalido(self):
        p, _ = self._pipeline(compose=ComposeFalso(self.dir / "data", duracion_wav=6.0))
        with self.assertRaises(AudioInvalido) as e:
            self._transcribir(p)
        self.assertIn("6.0 s", str(e.exception))
        self.assertFalse((p.directorio(UUID) / "audio.wav").exists())

    def test_sin_memoria_sugiere_bajar_asr_split(self):
        p, _ = self._pipeline(compose=ComposeFalso(self.dir / "data", codigos={"asr": 137}))
        with self.assertRaises(PasoFallido) as e:
            self._transcribir(p)
        self.assertEqual(e.exception.paso, "ASR")
        self.assertIn("ASR_SPLIT_MIN", str(e.exception))

    def test_avance_del_asr_por_partes(self):
        compose = ComposeFalso(self.dir / "data", lineas={"asr": ["  parte 2/4 [  5.0- 10.0 min] 30s"]})
        p, _ = self._pipeline(compose=compose)
        self._transcribir(p)
        self.assertIn(("ASR", 30.0), self.progreso)

    def test_uuid_invalido_no_arma_rutas(self):
        p, _ = self._pipeline()
        with self.assertRaises(ValueError):
            p.directorio("../../etc")

    def test_purgar_borra_solo_trabajos_viejos_del_worker(self):
        p, _ = self._pipeline(retener_fallidos_horas=24)
        base = p.cfg.trabajos_dir
        viejo, nuevo, ajeno = base / UUID, base / "1b4e28ba-2fa1-11d2-883f-0016d3cca427", base / "audiencia_0457"
        for d in (viejo, nuevo, ajeno):
            d.mkdir(parents=True)
            (d / "audio.wav").write_bytes(b"x")
        hace_dos_dias = time.time() - 48 * 3600
        for d in (viejo, ajeno):
            os.utime(d, (hace_dos_dias, hace_dos_dias))
        self.assertEqual(p.purgar(), 1)
        self.assertFalse(viejo.exists())
        self.assertTrue(nuevo.exists())
        self.assertTrue(ajeno.exists())


FALSO_DOCKER = textwrap.dedent("""
    import os, sys, time
    args = sys.argv[1:]
    if args[:1] in (["rm"], ["ps"]):
        sys.exit(0)
    modo = os.environ.get("FALSO_MODO", "ok")
    if modo == "ok":
        print("parte 1/2", flush=True)
        print("ASR listo", flush=True)
        sys.exit(0)
    if modo == "falla":
        print("RuntimeError: falla", flush=True)
        sys.exit(3)
    print("trabajando", flush=True)
    time.sleep(60)
""")


class ComposeRealTests(unittest.TestCase):
    """El Compose de verdad contra un `docker` falso: lectura de líneas, cancelación y tiempo máximo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        script = self.dir / "docker_falso.py"
        script.write_text(FALSO_DOCKER, encoding="utf-8")
        self.compose = Compose(self.dir, docker=(sys.executable, str(script)), espera_corte=1)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, modo: str, **kwargs):
        with mock.patch.dict(os.environ, {"FALSO_MODO": modo}):
            lineas: list[str] = []
            r = self.compose.run("asr", ["python", "asr.py"], nombre="transcriptor-worker-prueba",
                                 al_linea=lineas.append, **kwargs)
            return r, lineas

    def test_entrega_las_lineas_y_el_codigo(self):
        r, lineas = self._run("ok")
        self.assertEqual((r.codigo, lineas), (0, ["parte 1/2", "ASR listo"]))
        r, _ = self._run("falla")
        self.assertEqual(r.codigo, 3)
        self.assertIn("RuntimeError: falla", r.ultimas)

    def test_cancelar_corta_el_contenedor(self):
        cancelado = threading.Event()
        threading.Timer(0.5, cancelado.set).start()
        t0 = time.monotonic()
        with self.assertRaises(Cancelado):
            self._run("lento", cancelado=cancelado)
        self.assertLess(time.monotonic() - t0, 15)

    def test_tiempo_maximo_corta_el_contenedor(self):
        t0 = time.monotonic()
        with self.assertRaises(PasoFallido) as e:
            self._run("lento", limite_seg=1)
        self.assertIn("tiempo máximo", str(e.exception))
        self.assertLess(time.monotonic() - t0, 15)


if __name__ == "__main__":
    unittest.main()
