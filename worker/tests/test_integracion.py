"""El worker completo con sus piezas reales: Api por HTTP contra un backend falso, Compose contra un
`docker` falso que escribe lo que escribirían los contenedores (y corre el merge.py de verdad) y
ServidorLlm contra un llama.cpp falso."""
import hashlib
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from worker.analisis import Analizador
from worker.api import Api
from worker.llm import ServidorLlm
from worker.pipeline import Compose, Pipeline
from worker.tests.apoyo import ServidorFalso, config, contexto, intervencion
from worker.worker import Worker

UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"
BASE = "/api/worker/trabajos"
MERGE_PY = Path(__file__).resolve().parents[2] / "merge" / "merge.py"

DOCKER_FALSO = textwrap.dedent("""
    import json, os, subprocess, sys, wave
    args = sys.argv[1:]
    if args[:1] in (["rm"], ["ps"]) or "up" in args or "stop" in args:
        sys.exit(0)
    resto = args[args.index("run") + 1:]
    j = 0
    while resto[j].startswith("-"):
        j += 2 if resto[j] in ("--name", "-e") else 1
    servicio, cmd = resto[j], resto[j + 1:]
    local = lambda r: os.path.join(os.getcwd(), "data", r[len("/data/"):])
    def arg(nombre):
        return local(cmd[cmd.index(nombre) + 1])
    if cmd[0] == "./prep.sh":
        with wave.open(local(cmd[2]), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\\0\\0" * 16000 * 10)
        print("prep listo")
    elif cmd[1] == "asr.py":
        palabras = [{"word": p, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, p in enumerate(
            "Tiene la palabra el abogado . Gracias señor presidente sostengo la apelación".split())]
        json.dump({"model": "nvidia/canary-1b-v2", "duration_s": 10.0, "words": palabras}, open(arg("--out"), "w"))
        print("  parte 1/1 [  0.0-  0.2 min] 1s")
    elif cmd[1] == "diarize.py":
        assert cmd[cmd.index("--voiceprints") + 1] == ""
        turnos = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.9}, {"speaker": "SPEAKER_01", "start": 3.0, "end": 7.0}]
        json.dump({"pipeline": "pyannote", "exclusive_turns": turnos, "talk_time_s": {}}, open(arg("--out"), "w"))
    elif cmd[1] == "merge.py":
        subprocess.run([sys.executable, os.environ["MERGE_PY"], "--asr", arg("--asr"), "--diar", arg("--diar"),
                        "--out-dir", arg("--out-dir")], check=True)
""")


class IntegracionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.docker = self.dir / "docker_falso.py"
        self.docker.write_text(DOCKER_FALSO, encoding="utf-8")
        self.srv = ServidorFalso().__enter__()
        self.llm_srv = ServidorFalso().__enter__()
        self.entorno = mock.patch.dict(os.environ, {"MERGE_PY": str(MERGE_PY)})
        self.entorno.start()

    def tearDown(self):
        self.entorno.stop()
        self.srv.__exit__()
        self.llm_srv.__exit__()
        self.tmp.cleanup()

    def _worker(self) -> Worker:
        cfg = config(self.dir, servidor_url=self.srv.url, llm_url=self.llm_srv.url, latido_seg=3600)
        compose = Compose(self.dir, docker=(sys.executable, str(self.docker)), espera_corte=1)
        llm = ServidorLlm(cfg, compose)
        return Worker(cfg, Api(cfg), Pipeline(cfg, compose), llm, Analizador(llm, cfg))

    def _recibido(self, ruta: str):
        return [json.loads(p["cuerpo"]) for p in self.srv.pedidos if p["ruta"] == ruta]

    def test_transcripcion_de_punta_a_punta(self):
        self.srv.audio = b"fLaC" + bytes(5000)
        self.srv.rutas[("POST", f"{BASE}/reclamar")] = (200, {
            "id": 5, "tipo": "TRANSCRIPCION", "uuid": UUID, "extensionAudio": "flac",
            "sha256Audio": hashlib.sha256(self.srv.audio).hexdigest(), "duracionAudioSeg": 10.0,
            "minHablantes": 3, "maxHablantes": 8})
        self.srv.rutas[("PUT", f"{BASE}/5/latido")] = (200, {"plazoHasta": "2026-12-25T10:00:00Z"})
        self.srv.rutas[("PUT", f"{BASE}/5/resultados/transcripcion")] = (204, None)

        self.assertTrue(self._worker().vuelta())

        self.assertEqual(self._recibido(f"{BASE}/5/falla"), [])
        [transcript] = self._recibido(f"{BASE}/5/resultados/transcripcion")
        self.assertEqual([u["speaker_id"] for u in transcript["utterances"]], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(transcript["utterances"][1]["text"], "Gracias señor presidente sostengo la apelación")
        self.assertEqual(transcript["meta"]["duration_s"], 10.0)
        self.assertFalse((self.dir / "data" / "worker" / UUID).exists())
        self.assertTrue(self._recibido(f"{BASE}/5/latido"))

    def test_analisis_de_punta_a_punta(self):
        (self.dir / "models" / "llm").mkdir(parents=True)
        (self.dir / "models" / "llm" / "modelo-q8.gguf").write_bytes(b"gguf")
        lista = [intervencion(70, 1, "Director de Debates", "Tiene la palabra el abogado del apelante", "OMITIR"),
                 intervencion(71, 2, "Abogado del apelante (demandado)", "Sostengo que la sentencia no valoró la prueba", "OMITIR")]
        self.srv.rutas[("POST", f"{BASE}/reclamar")] = (200, {"id": 6, "tipo": "ANALISIS_IA"})
        self.srv.rutas[("PUT", f"{BASE}/6/latido")] = (200, {})
        self.srv.rutas[("GET", f"{BASE}/6/contexto")] = (200, contexto("ANALISIS_IA", lista))
        self.srv.rutas[("PUT", f"{BASE}/6/resultados/analisis")] = (204, None)

        def completar(cuerpo: bytes):
            pedido = json.loads(cuerpo)
            if pedido["response_format"]["json_schema"]["name"] == "clasificacion":
                respuesta = {"clasificaciones": [
                    {"n": 1, "acto": "CONCEDER_PALABRA", "seccion": None, "destino": "DEMANDADO", "turno": "ARGUMENTO", "subtipo": None},
                    {"n": 2, "acto": "ARGUMENTO", "seccion": "APELACION", "destino": None, "turno": None, "subtipo": None}]}
            else:
                respuesta = {"redaccion": "Sostiene que la sentencia no valoró la prueba.", "citas": ["no valoró la prueba"]}
            return 200, {"choices": [{"message": {"content": json.dumps(respuesta)}, "finish_reason": "stop"}]}

        self.llm_srv.rutas[("GET", "/health")] = (200, {"status": "ok"})
        self.llm_srv.rutas[("POST", "/v1/chat/completions")] = completar

        self.assertTrue(self._worker().vuelta())

        self.assertEqual(self._recibido(f"{BASE}/6/falla"), [])
        [resultado] = self._recibido(f"{BASE}/6/resultados/analisis")
        self.assertEqual(resultado["modelo"], "modelo-q8")
        self.assertEqual([(c["intervencionId"], c["acto"]) for c in resultado["clasificaciones"]],
                         [(70, "CONCEDER_PALABRA"), (71, "ARGUMENTO")])
        self.assertEqual(resultado["redacciones"], [{"intervencionId": 71, "texto": "Sostiene que la sentencia no valoró la prueba.",
                                                     "citas": ["no valoró la prueba"]}])


if __name__ == "__main__":
    unittest.main()
