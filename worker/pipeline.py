"""Pasos del pipeline en contenedores, lo mismo que hace run.sh, para un trabajo del portal.

Cada audio tiene su carpeta data/worker/<uuid>/, creada por el worker. Los contenedores escriben
ahí archivos sueltos (sin subcarpetas), así el worker puede borrarlos aunque los cree root.
Los pasos escriben en un temporal y lo renombran al final: un archivo que existe está completo,
y un trabajo que se retoma tras un corte salta los pasos ya hechos.
"""
import contextlib
import logging
import re
import shutil
import subprocess
import threading
import time
import uuid as uuidlib
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)

PREFIJO_CONTENEDOR = "transcriptor-worker-"
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
EXTENSION = re.compile(r"^[a-z0-9]{1,5}$")
# Avance que ve el portal: inicio y fin de cada paso, en %
TRAMOS = {"PREP": (0, 5), "ASR": (5, 55), "DIARIZACION": (55, 90), "UNION": (90, 99)}
PARTE_ASR = re.compile(r"parte (\d+)[ab]*/(\d+)")
RESUMEN = re.compile(r"^\s*(!!|AVISO|prep listo|ASR listo|Diarizaci|Uni[oó]n lista|Ejecutando en|  SPEAKER_|Traceback)")
# servicio, script, JSON de salida y perfil de compose de cada diarizador (como en run.sh)
DIARIZADORES = {
    "pyannote": ("diar", "diarize.py", "diar.json", None),
    "diarizen": ("diarizen", "diarize_diarizen.py", "diar_diarizen.json", "alternativos"),
    "nemotron": ("nemotron", "diarize_nemotron.py", "diar_nemotron.json", "alternativos"),
}


class Cancelado(Exception):
    """Se cortó el trabajo: el servidor lo reasignó o el worker se está deteniendo."""


class AudioInvalido(Exception):
    """El audio no sirve (dañado o incompleto): reintentar daría el mismo resultado."""


class PasoFallido(Exception):
    def __init__(self, paso: str, mensaje: str):
        super().__init__(f"{paso}: {mensaje}")
        self.paso = paso


@dataclass
class Resultado:
    codigo: int
    ultimas: list[str]


class Compose:
    """`docker compose` en la carpeta del pipeline (lee su .env y COMPOSE_FILE, como run.sh)."""

    def __init__(self, directorio: Path, docker: tuple[str, ...] = ("docker",), espera_corte: float = 30):
        self.directorio = directorio
        self.docker = list(docker)
        self.espera_corte = espera_corte

    def run(self, servicio: str, argumentos: list[str], *, nombre: str, perfil: str | None = None,
            al_linea=None, limite_seg: float | None = None, cancelado: threading.Event | None = None) -> Resultado:
        """`docker compose run --rm` con nombre fijo, para poder cortarlo si vence el tiempo o se cancela."""
        cmd = [*self.docker, "compose", *(["--profile", perfil] if perfil else []),
               "run", "--rm", "-T", "--name", nombre, "-e", "PYTHONUNBUFFERED=1", servicio, *argumentos]
        motivo: list[str] = []
        fin = threading.Event()
        ultimas: deque[str] = deque(maxlen=25)
        with subprocess.Popen(cmd, cwd=self.directorio, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                              bufsize=1) as proc:

            def vigilar() -> None:
                limite = time.monotonic() + limite_seg if limite_seg else None
                while not fin.wait(0.2):
                    if cancelado is not None and cancelado.is_set():
                        motivo.append("cancelado")
                        break
                    if limite is not None and time.monotonic() > limite:
                        motivo.append("tiempo")
                        break
                else:
                    return
                self.eliminar(nombre)
                try:
                    proc.wait(self.espera_corte)
                except subprocess.TimeoutExpired:
                    proc.kill()

            vigia = threading.Thread(target=vigilar, name=f"vigia-{nombre}", daemon=True)
            vigia.start()
            try:
                for linea in proc.stdout:
                    linea = linea.rstrip()
                    if linea:
                        ultimas.append(linea)
                        if al_linea:
                            al_linea(linea)
                codigo = proc.wait()
            except BaseException:
                # Un error aquí no debe dejar el contenedor corriendo ni bloquear la salida del with
                self.eliminar(nombre)
                proc.kill()
                raise
            finally:
                fin.set()
                vigia.join(self.espera_corte + 5)
        if "cancelado" in motivo:
            raise Cancelado(f"Se cortó {servicio}")
        if "tiempo" in motivo:
            raise PasoFallido(servicio, f"superó el tiempo máximo ({limite_seg / 60:.0f} min) y se cortó.")
        return Resultado(codigo, list(ultimas))

    def levantar(self, servicio: str, perfil: str | None = None) -> None:
        self._comando(["compose", *(["--profile", perfil] if perfil else []), "up", "-d", servicio], 300)

    def detener(self, servicio: str, perfil: str | None = None) -> None:
        self._comando(["compose", *(["--profile", perfil] if perfil else []), "stop", servicio], 120)

    def eliminar(self, nombre: str) -> None:
        try:
            subprocess.run([*self.docker, "rm", "-f", nombre], cwd=self.directorio, capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("No se pudo eliminar el contenedor %s: %s", nombre, e)

    def huerfanos(self) -> list[str]:
        """Contenedores del worker que quedaron de un corte de luz o un reinicio."""
        try:
            r = subprocess.run([*self.docker, "ps", "-aq", "--filter", f"name=^{PREFIJO_CONTENEDOR}"],
                               cwd=self.directorio, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return r.stdout.split() if r.returncode == 0 else []

    def _comando(self, argumentos: list[str], tiempo: float) -> None:
        r = subprocess.run([*self.docker, *argumentos], cwd=self.directorio, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=tiempo)
        if r.returncode != 0:
            salida = (r.stderr or r.stdout).strip()[-800:]
            raise RuntimeError(f"docker {' '.join(argumentos)} terminó con código {r.returncode}: {salida}")


def escribir_frases(directorio: Path, frases) -> Path | None:
    """frases.txt para el refuerzo del ASR: una por línea, sin saltos de línea dentro ni repetidas."""
    limpias = list(dict.fromkeys(
        " ".join(str(f).split()) for f in (frases or []) if isinstance(f, str) and f.strip()))
    destino = directorio / "frases.txt"
    if not limpias:
        destino.unlink(missing_ok=True)
        return None
    destino.write_text("\n".join(limpias) + "\n", encoding="utf-8")
    return destino


def duracion_wav(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError) as e:
        raise AudioInvalido(f"El WAV convertido no se puede leer: {e}") from e


class Pipeline:
    def __init__(self, cfg: Config, compose: Compose):
        self.cfg = cfg
        self.compose = compose

    def directorio(self, uuid: str) -> Path:
        if not UUID.match(uuid or ""):
            raise ValueError(f"uuid de audio inválido: {uuid!r}")
        return self.cfg.trabajos_dir / uuid.lower()

    @contextlib.contextmanager
    def candado(self):
        """Toma el candado del pipeline sin esperar (el mismo flock de run.sh). Entrega True si lo obtuvo."""
        try:
            import fcntl
        except ImportError:  # Windows, solo para desarrollo: el worker corre en Linux (WSL)
            yield True
            return
        self.cfg.datos_dir.mkdir(parents=True, exist_ok=True)
        with open(self.cfg.candado, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    # ---------- transcripción

    def transcribir(self, trabajo: dict, original: Path, progreso, cancelado: threading.Event) -> Path:
        """prep → asr → diarización → unión. Devuelve la ruta de transcript.json."""
        d = self.directorio(trabajo["uuid"])
        rel = f"/data/worker/{d.name}"
        duracion = trabajo.get("duracionAudioSeg")
        limite = self._limite(duracion)
        ctx = _Contexto(trabajo["id"], progreso, cancelado, limite)

        wav = d / "audio.wav"
        if self._wav_completo(wav, duracion):
            log.info("PREP: ya estaba hecho")
        else:
            wav.unlink(missing_ok=True)
            self._paso(ctx, "PREP", "merge", ["./prep.sh", f"{rel}/{original.name}", f"{rel}/audio.wav"])
            self._verificar_duracion(wav, duracion)

        modelo = self.cfg.asr_model
        etiqueta = modelo.rsplit("/", 1)[-1].removesuffix(".nemo")
        asr = d / f"asr_{etiqueta}.json"
        if asr.is_file():
            log.info("ASR: ya estaba hecho")
        else:
            servicio, script = ("whisper", "whisper_asr.py") if "whisper" in modelo.lower() else ("asr", "asr.py")
            args = ["python", script, "--model", modelo, "--audio", f"{rel}/audio.wav", "--out", f"{rel}/{asr.name}"]
            frases = escribir_frases(d, trabajo.get("frases") if servicio == "asr" else None)
            if frases:
                # Nombres de la audiencia y glosario: se borran con la carpeta del trabajo al entregar
                args += ["--frases", f"{rel}/{frases.name}"]
            self._paso(ctx, "ASR", servicio, args)

        servicio, script, nombre_json, perfil = DIARIZADORES[self.cfg.diar_backend]
        diar = d / nombre_json
        if diar.is_file():
            log.info("DIARIZACION: ya estaba hecha")
        else:
            args = ["python", script, "--audio", f"{rel}/audio.wav", "--out", f"{rel}/{diar.name}"]
            if trabajo.get("minHablantes"):
                args += ["--min-speakers", str(int(trabajo["minHablantes"]))]
            if trabajo.get("maxHablantes"):
                args += ["--max-speakers", str(int(trabajo["maxHablantes"]))]
            if self.cfg.diar_backend == "pyannote" and not self.cfg.usar_huellas_voz:
                args += ["--voiceprints", ""]  # sin identificar voces registradas (datos biométricos)
            self._paso(ctx, "DIARIZACION", servicio, args, perfil=perfil)

        transcript = d / "transcript.json"
        transcript.unlink(missing_ok=True)  # la unión se rehace siempre: es instantánea
        self._paso(ctx, "UNION", "merge",
                   ["python", "merge.py", "--asr", f"{rel}/{asr.name}", "--diar", f"{rel}/{diar.name}", "--out-dir", rel])
        if not transcript.is_file():
            raise PasoFallido("UNION", "merge.py terminó sin escribir transcript.json.")
        return transcript

    def _paso(self, ctx: "_Contexto", paso: str, servicio: str, argumentos: list[str], perfil: str | None = None) -> None:
        if ctx.cancelado.is_set():
            raise Cancelado(paso)
        inicio, fin = TRAMOS[paso]
        ctx.progreso(paso, inicio)
        log.info("%s: %s", paso, servicio)

        def al_linea(linea: str) -> None:
            log.log(logging.INFO if RESUMEN.match(linea) else logging.DEBUG, "  [%s] %s", servicio, linea)
            m = PARTE_ASR.search(linea) if paso == "ASR" else None
            if m and int(m.group(2)) > 0:
                ctx.progreso(paso, inicio + (fin - inicio) * min(1.0, int(m.group(1)) / int(m.group(2))))

        t0 = time.monotonic()
        nombre = f"{PREFIJO_CONTENEDOR}{ctx.trabajo_id}-{paso.lower()}-{uuidlib.uuid4().hex[:6]}"
        r = self.compose.run(servicio, argumentos, nombre=nombre, perfil=perfil, al_linea=al_linea,
                             limite_seg=ctx.limite, cancelado=ctx.cancelado)
        if r.codigo != 0:
            raise PasoFallido(paso, _explicar(r))
        log.info("%s: listo en %.0f s", paso, time.monotonic() - t0)

    def _limite(self, duracion: float | None) -> float:
        """Tiempo máximo de un paso: unos minutos fijos más un múltiplo de la duración del audio."""
        segundos = duracion if duracion and duracion > 0 else 6 * 3600
        return self.cfg.minutos_minimos_paso * 60 + self.cfg.factor_tiempo_paso * segundos

    def _wav_completo(self, wav: Path, esperado: float | None) -> bool:
        if not wav.is_file():
            return False
        try:
            dur = duracion_wav(wav)
        except AudioInvalido:
            return False
        return esperado is None or abs(dur - esperado) <= self.cfg.tolerancia_duracion_seg

    def _verificar_duracion(self, wav: Path, esperado: float | None) -> None:
        """Segundo control contra un audio incompleto: el WAV debe durar lo mismo que el audio del portal."""
        if not wav.is_file():
            raise PasoFallido("PREP", "prep.sh terminó sin escribir audio.wav.")
        dur = duracion_wav(wav)
        if esperado is not None and abs(dur - esperado) > self.cfg.tolerancia_duracion_seg:
            wav.unlink(missing_ok=True)
            raise AudioInvalido(f"El WAV dura {dur:.1f} s y el audio del portal {esperado:.1f} s: "
                                f"el audio está incompleto o dañado.")

    # ---------- limpieza

    def borrar(self, uuid: str) -> None:
        """Borra el audio y los intermedios de ese uuid. Si root dejó algo que el worker no puede borrar,
        lo borra un contenedor."""
        d = self.directorio(uuid)
        if not d.exists():
            return
        try:
            shutil.rmtree(d)
        except PermissionError:
            log.info("Se borra %s desde un contenedor (archivos de root)", d.name)
            r = self.compose.run("merge", ["rm", "-rf", f"/data/worker/{d.name}"],
                                 nombre=f"{PREFIJO_CONTENEDOR}borrar-{uuidlib.uuid4().hex[:6]}", limite_seg=300)
            if r.codigo != 0:
                log.warning("No se pudo borrar %s: %s", d, " | ".join(r.ultimas[-3:]))

    def purgar(self) -> int:
        """Borra las carpetas de trabajos fallidos más viejas que RETENER_FALLIDOS_HORAS."""
        base = self.cfg.trabajos_dir
        if not base.is_dir():
            return 0
        limite = time.time() - self.cfg.retener_fallidos_horas * 3600
        borradas = 0
        for d in base.iterdir():
            if d.is_dir() and UUID.match(d.name) and d.stat().st_mtime < limite:
                log.info("Se borran los archivos de un trabajo fallido de hace más de %g h: %s",
                         self.cfg.retener_fallidos_horas, d.name)
                self.borrar(d.name)
                borradas += 1
        return borradas

    def limpiar_contenedores(self) -> None:
        for c in self.compose.huerfanos():
            log.info("Se elimina un contenedor que quedó de una corrida anterior: %s", c)
            self.compose.eliminar(c)


@dataclass
class _Contexto:
    trabajo_id: int
    progreso: object
    cancelado: threading.Event
    limite: float


def _explicar(r: Resultado) -> str:
    if r.codigo == 137:
        return ("el contenedor se quedó sin memoria (exit 137). Baja ASR_SPLIT_MIN en .env "
                "o da más RAM a Docker (.wslconfig).")
    detalle = " | ".join(r.ultimas[-8:])
    return f"terminó con código {r.codigo}. {detalle}"[:1800]
