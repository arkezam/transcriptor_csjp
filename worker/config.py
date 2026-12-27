"""Configuración del worker.

Precedencia, la misma de docker compose: variables de entorno, luego worker/worker.env y, para lo
que el worker comparte con el pipeline (modelo ASR, diarizador, archivo del LLM), el .env del pipeline.
Así los contenedores y el worker leen siempre el mismo valor.
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

RAIZ_PIPELINE = Path(__file__).resolve().parent.parent
DIARIZADORES = ("pyannote", "diarizen", "nemotron")
_WORKER_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ConfigInvalida(Exception):
    """Falta un valor o no tiene el formato esperado."""


def leer_env(path: Path) -> dict[str, str]:
    """Archivo KEY=VALOR, como el .env de docker compose. Ignora comentarios y líneas vacías."""
    valores: dict[str, str] = {}
    if not path.is_file():
        return valores
    for linea in path.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea.startswith("export "):
            linea = linea[len("export "):].lstrip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, valor = (x.strip() for x in linea.split("=", 1))
        if len(valor) >= 2 and valor[0] == valor[-1] and valor[0] in "'\"":
            valor = valor[1:-1]
        valores[clave] = valor
    return valores


@dataclass(frozen=True)
class Config:
    servidor_url: str
    worker_id: str
    pipeline_dir: Path
    servidor_ca: str | None = None
    certificado: str | None = None
    clave_certificado: str | None = None
    sondeo_seg: float = 15.0
    latido_seg: float = 60.0
    retener_fallidos_horas: float = 24.0
    tolerancia_duracion_seg: float = 2.0
    minutos_minimos_paso: float = 15.0
    factor_tiempo_paso: float = 3.0
    usar_huellas_voz: bool = False
    asr_model: str = "nvidia/canary-1b-v2"
    diar_backend: str = "pyannote"
    llm_url: str = "http://127.0.0.1:8081"
    llm_archivo: str | None = None
    llm_contexto: int = 32768
    llm_temperatura: float = 0.1
    llm_lote: int = 30
    llm_vecinos: int = 3
    llm_pensar: bool = False
    llm_inactivo_min: float = 10.0
    llm_espera_carga_seg: float = 600.0
    llm_tiempo_respuesta_seg: float = 600.0

    @property
    def datos_dir(self) -> Path:
        return self.pipeline_dir / "data"

    @property
    def trabajos_dir(self) -> Path:
        """Una carpeta por audio (su uuid), aparte de las corridas manuales de run.sh."""
        return self.datos_dir / "worker"

    @property
    def candado(self) -> Path:
        """El mismo archivo que toma run.sh con flock."""
        return self.datos_dir / ".pipeline.lock"

    @property
    def llm_modelo(self) -> str | None:
        """Nombre que se guarda junto al resultado: el archivo GGUF sin extensión."""
        if not self.llm_archivo:
            return None
        nombre = Path(self.llm_archivo).name
        return nombre[:-5] if nombre.lower().endswith(".gguf") else nombre

    @classmethod
    def cargar(cls, entorno: dict[str, str] | None = None, pipeline_dir: Path | None = None) -> "Config":
        entorno = dict(os.environ) if entorno is None else dict(entorno)
        raiz = Path(entorno.get("PIPELINE_DIR") or pipeline_dir or RAIZ_PIPELINE).resolve()
        archivo_worker = Path(entorno.get("WORKER_ENV") or raiz / "worker" / "worker.env")
        v = {**leer_env(raiz / ".env"), **leer_env(archivo_worker), **entorno}
        lec = _Lector(v)

        url = lec.texto("SERVIDOR_URL")
        if not url:
            raise ConfigInvalida(f"Falta SERVIDOR_URL (en {archivo_worker}): la dirección del backend por el túnel.")
        partes = urlparse(url)
        if partes.scheme not in ("http", "https") or not partes.netloc:
            raise ConfigInvalida(f"SERVIDOR_URL debe ser http(s)://servidor[:puerto], no «{url}».")
        worker_id = lec.texto("WORKER_ID")
        if not worker_id or not _WORKER_ID.match(worker_id):
            raise ConfigInvalida("Falta WORKER_ID o tiene caracteres no permitidos (letras, números, . _ -; hasta 64).")
        diar = lec.texto("DIAR_BACKEND") or "pyannote"
        if diar not in DIARIZADORES:
            raise ConfigInvalida(f"DIAR_BACKEND debe ser {', '.join(DIARIZADORES)}, no «{diar}».")
        puerto = lec.entero("LLM_PUERTO", 8081, 1, 65535)

        return cls(
            servidor_url=url.rstrip("/"),
            worker_id=worker_id,
            pipeline_dir=raiz,
            servidor_ca=lec.archivo("SERVIDOR_CA"),
            certificado=lec.archivo("WORKER_CERT"),
            clave_certificado=lec.archivo("WORKER_CLAVE"),
            sondeo_seg=lec.numero("SONDEO_SEG", 15, 1, 3600),
            latido_seg=lec.numero("LATIDO_SEG", 60, 5, 300),
            retener_fallidos_horas=lec.numero("RETENER_FALLIDOS_HORAS", 24, 0, 24 * 30),
            tolerancia_duracion_seg=lec.numero("TOLERANCIA_DURACION_SEG", 2, 0, 600),
            minutos_minimos_paso=lec.numero("MINUTOS_MINIMOS_PASO", 15, 1, 24 * 60),
            factor_tiempo_paso=lec.numero("FACTOR_TIEMPO_PASO", 3, 0.1, 100),
            usar_huellas_voz=lec.booleano("USAR_HUELLAS_VOZ", False),
            asr_model=lec.texto("ASR_MODEL") or "nvidia/canary-1b-v2",
            diar_backend=diar,
            llm_url=(lec.texto("LLM_URL") or f"http://127.0.0.1:{puerto}").rstrip("/"),
            llm_archivo=lec.texto("LLM_ARCHIVO"),
            llm_contexto=lec.entero("LLM_CONTEXTO", 32768, 2048, 1 << 20),
            llm_temperatura=lec.numero("LLM_TEMPERATURA", 0.1, 0, 2),
            llm_lote=lec.entero("LLM_LOTE", 30, 1, 100),
            llm_vecinos=lec.entero("LLM_VECINOS", 3, 0, 10),
            llm_pensar=lec.booleano("LLM_PENSAR", False),
            llm_inactivo_min=lec.numero("LLM_INACTIVO_MIN", 10, 0, 24 * 60),
            llm_espera_carga_seg=lec.numero("LLM_ESPERA_CARGA_SEG", 600, 10, 3600),
            llm_tiempo_respuesta_seg=lec.numero("LLM_TIEMPO_RESPUESTA_SEG", 600, 10, 3600),
        )


class _Lector:
    def __init__(self, valores: dict[str, str]):
        self.v = valores

    def texto(self, clave: str) -> str | None:
        valor = (self.v.get(clave) or "").strip()
        return valor or None

    def numero(self, clave: str, defecto: float, minimo: float, maximo: float) -> float:
        valor = self.texto(clave)
        if valor is None:
            return float(defecto)
        try:
            n = float(valor)
        except ValueError:
            raise ConfigInvalida(f"{clave} debe ser un número, no «{valor}».") from None
        if not minimo <= n <= maximo:
            raise ConfigInvalida(f"{clave} debe estar entre {minimo:g} y {maximo:g}, no {valor}.")
        return n

    def entero(self, clave: str, defecto: int, minimo: int, maximo: int) -> int:
        n = self.numero(clave, defecto, minimo, maximo)
        if n != int(n):
            raise ConfigInvalida(f"{clave} debe ser un número entero, no {n:g}.")
        return int(n)

    def booleano(self, clave: str, defecto: bool) -> bool:
        valor = self.texto(clave)
        if valor is None:
            return defecto
        if valor.lower() in ("1", "true", "si", "sí", "yes"):
            return True
        if valor.lower() in ("0", "false", "no"):
            return False
        raise ConfigInvalida(f"{clave} debe ser 1 o 0, no «{valor}».")

    def archivo(self, clave: str) -> str | None:
        valor = self.texto(clave)
        if valor and not Path(valor).is_file():
            raise ConfigInvalida(f"{clave}: no existe el archivo {valor}.")
        return valor
