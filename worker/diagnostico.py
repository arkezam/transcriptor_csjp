"""`python3 -m worker --diagnostico`: revisa la instalación sin reclamar trabajos.

Pensado para la configuración remota del PC: cada línea dice qué está bien y qué falta.
No muestra claves ni tokens.
"""
import os
import shutil
import subprocess
import sys

from .api import Api, ErrorApi
from .config import Config, leer_env
from .llm import ServidorLlm
from .pipeline import DIARIZADORES, Compose, Pipeline

OK, AVISO, FALTA = "OK   ", "AVISO", "FALTA"


class _Informe:
    def __init__(self):
        self.faltas = 0

    def linea(self, estado: str, texto: str, ayuda: str = "") -> None:
        if estado == FALTA:
            self.faltas += 1
        print(f"[{estado}] {texto}")
        if ayuda and estado != OK:
            print(f"        → {ayuda}")


def _cmd(args: list[str], cwd=None, tiempo: float = 30) -> tuple[int, str]:
    try:
        r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=tiempo, encoding="utf-8", errors="replace")
        return r.returncode, (r.stdout or r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


def diagnostico(cfg: Config) -> int:
    inf = _Informe()
    print(f"Worker {cfg.worker_id} · servidor {cfg.servidor_url} · pipeline {cfg.pipeline_dir}\n")

    v = sys.version_info
    inf.linea(OK if v >= (3, 10) else FALTA, f"Python {v.major}.{v.minor}", "Se necesita Python 3.10 o superior.")

    env = cfg.pipeline_dir / ".env"
    if env.is_file():
        # Como docker compose: una variable de entorno manda sobre el .env
        valores = {**leer_env(env), **{k: v for k, v in os.environ.items() if k in ("HF_HUB_OFFLINE", "COMPOSE_FILE")}}
        inf.linea(OK, ".env del pipeline")
        inf.linea(OK if valores.get("HF_HUB_OFFLINE") == "1" else AVISO, "HF_HUB_OFFLINE=1 (nada sale del PC)",
                  "Tras descargar los modelos por primera vez, fija HF_HUB_OFFLINE=1 en .env.")
        perfil_gpu = "docker-compose.gpu.yml" in valores.get("COMPOSE_FILE", "")
        inf.linea(OK if perfil_gpu else AVISO, "Perfil GPU en COMPOSE_FILE",
                  "Descomenta el bloque «Perfil GPU» de .env si el PC tiene la tarjeta NVIDIA.")
    else:
        inf.linea(FALTA, ".env del pipeline", "cp .env.example .env y ajústalo (README, sección 3).")

    codigo, salida = _cmd(["docker", "compose", "version", "--short"])
    inf.linea(OK if codigo == 0 else FALTA, f"docker compose {salida if codigo == 0 else ''}".strip(),
              "Instala Docker Engine y agrega tu usuario al grupo docker: sudo usermod -aG docker $USER")
    if codigo == 0:
        codigo, salida = _cmd(["docker", "info", "--format", "{{json .Runtimes}}"])
        inf.linea(OK if codigo == 0 else FALTA, "Docker responde",
                  "¿Está corriendo el servicio? sudo systemctl start docker")
        if codigo == 0:
            inf.linea(OK if "nvidia" in salida else AVISO, "Runtime de NVIDIA en Docker",
                      "sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker")
        imagenes = ["transcripcion/merge:latest",
                    "transcripcion/whisper:latest" if "whisper" in cfg.asr_model.lower() else "transcripcion/asr:latest"]
        servicio_diar = DIARIZADORES[cfg.diar_backend][0]
        imagenes.append({"diar": "transcripcion/diar:latest", "diarizen": "transcripcion/diarizen:latest",
                         "nemotron": "transcripcion/asr:latest"}[servicio_diar])
        for imagen in dict.fromkeys(imagenes):
            codigo, _ = _cmd(["docker", "image", "inspect", imagen])
            inf.linea(OK if codigo == 0 else FALTA, f"Imagen {imagen}",
                      "docker compose build asr diar merge (ver README, sección 3)")

    if shutil.which("nvidia-smi"):
        codigo, salida = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        inf.linea(OK if codigo == 0 else AVISO, f"GPU: {salida}" if codigo == 0 else "nvidia-smi no responde")
    else:
        inf.linea(AVISO, "nvidia-smi no está disponible (¿PC sin GPU o driver sin instalar?)")

    print(f"\nModelo ASR: {cfg.asr_model} · diarizador: {cfg.diar_backend} · huellas de voz: "
          f"{'sí' if cfg.usar_huellas_voz else 'no'}")
    if cfg.llm_archivo:
        archivo = cfg.pipeline_dir / "models" / "llm" / cfg.llm_archivo
        inf.linea(OK if archivo.is_file() else AVISO, f"LLM models/llm/{cfg.llm_archivo}",
                  "Descarga el archivo GGUF en models/llm/. Sin él, los trabajos de IA fallan y queda la clasificación por reglas.")
        estado = ServidorLlm(cfg, Compose(cfg.pipeline_dir)).salud()
        texto = {200: "cargado", 503: "cargando", None: "detenido (el worker lo levanta cuando lo necesita)"}.get(estado, f"HTTP {estado}")
        inf.linea(OK, f"Servidor del LLM en {cfg.llm_url}: {texto}")
    else:
        inf.linea(AVISO, "Sin LLM_ARCHIVO en .env", "Los trabajos de IA fallarán y quedará la clasificación por reglas.")

    print()
    try:
        estado = Api(cfg).salud()
        inf.linea(OK if estado == "UP" else AVISO, f"Servidor {cfg.servidor_url}: {estado}")
    except ErrorApi as e:
        inf.linea(FALTA, f"Servidor {cfg.servidor_url}: {e}",
                  "Revisa el túnel WireGuard (ping a la IP del servidor) y SERVIDOR_URL en worker/worker.env.")
    if cfg.servidor_url.startswith("http:"):
        inf.linea(AVISO, "La conexión con el servidor no usa TLS",
                  "Solo es aceptable dentro del túnel WireGuard, que cifra el tráfico.")

    try:
        cfg.trabajos_dir.mkdir(parents=True, exist_ok=True)
        prueba = cfg.trabajos_dir / ".escritura"
        prueba.write_text("ok", encoding="utf-8")
        prueba.unlink()
        inf.linea(OK, f"Escritura en {cfg.trabajos_dir}")
    except OSError as e:
        inf.linea(FALTA, f"Escritura en {cfg.trabajos_dir}: {e}", "La carpeta data/ debe ser del usuario que corre el worker.")
    with Pipeline(cfg, Compose(cfg.pipeline_dir)).candado() as tomado:
        inf.linea(OK if tomado else AVISO, "Candado del pipeline libre" if tomado else "El pipeline está en uso ahora")
    if os.name == "nt":
        inf.linea(AVISO, "Windows: el worker está pensado para Linux (WSL). Úsalo aquí solo para probar.")

    print("\nTodo listo." if inf.faltas == 0 else f"\n{inf.faltas} problema(s) por resolver.")
    return 0 if inf.faltas == 0 else 1
