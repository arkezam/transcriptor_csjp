"""python3 -m worker [--una-vez] [--diagnostico] [--debug]   (desde la carpeta del pipeline)"""
import argparse
import logging
import os
import signal
import sys

from . import VERSION
from .analisis import Analizador
from .api import Api
from .config import Config, ConfigInvalida
from .llm import ServidorLlm
from .pipeline import Compose, Pipeline
from .worker import Worker

log = logging.getLogger("worker")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m worker",
                                 description="Worker del PC con GPU para el portal de actas (ver worker/README.md).")
    ap.add_argument("--una-vez", action="store_true", help="procesa un trabajo y termina (para probar)")
    ap.add_argument("--diagnostico", action="store_true", help="revisa la instalación sin reclamar trabajos")
    ap.add_argument("--debug", action="store_true", help="muestra también la salida completa de los contenedores")
    args = ap.parse_args(argv)

    # Con systemd, journald ya pone la fecha
    formato = "%(levelname)s %(message)s" if os.getenv("INVOCATION_ID") else "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format=formato, datefmt="%H:%M:%S")

    try:
        cfg = Config.cargar()
    except ConfigInvalida as e:
        print(f"Configuración inválida: {e}", file=sys.stderr)
        return 2

    if args.diagnostico:
        from .diagnostico import diagnostico
        return diagnostico(cfg)

    compose = Compose(cfg.pipeline_dir)
    llm = ServidorLlm(cfg, compose)
    worker = Worker(cfg, Api(cfg), Pipeline(cfg, compose), llm, Analizador(llm, cfg))
    signal.signal(signal.SIGTERM, lambda *_: worker.parar())
    signal.signal(signal.SIGINT, lambda *_: worker.parar())

    log.info("Worker %s v%s → %s · ASR %s · diarizador %s · LLM %s", cfg.worker_id, VERSION, cfg.servidor_url,
             cfg.asr_model, cfg.diar_backend, cfg.llm_modelo or "sin configurar")
    if cfg.servidor_url.startswith("http:"):
        log.warning("La conexión con el servidor no usa TLS: solo es aceptable dentro del túnel WireGuard")
    worker.ejecutar(una_vez=args.una_vez)
    log.info("Worker detenido")
    return 0


if __name__ == "__main__":
    sys.exit(main())
