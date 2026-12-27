"""Transcripción con NeMo -> JSON con palabras y tiempos.

Por defecto usa nvidia/canary-1b-v2. Cualquier modelo ASR de NeMo con timestamps
(p. ej. nvidia/parakeet-tdt-0.6b-v3) funciona cambiando --model / ASR_MODEL.
Con --split-minutes el audio se transcribe en partes cortadas en silencios, lo que
limita la memoria (necesario en CPU con 16 GB y en GPU con audios de más de 1 h).
Con --frases (Canary) se refuerzan los nombres y términos de la audiencia.
"""
import argparse
import copy
import gc
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omegaconf import open_dict
from nemo.collections.asr.models import ASRModel, EncDecMultiTaskModel
from nemo.utils import logging as nemo_logging

# FastConformer con atención completa (Parakeet) se degrada o se queda sin memoria
# pasados ~20 min; para esos modelos se activa atención local. Canary hace su
# propio troceo dinámico cuando se transcribe un único archivo.
LONG_AUDIO_S = 20 * 60
# Si una parte agota la GPU se reintenta en dos mitades, hasta partes de este largo.
MIN_RETRY_S = 60
# Errores de memoria de GPU que se resuelven con partes más cortas. "device not ready" /
# "Failed to create GPU mapping" es como WSL2 informa que no pudo mapear más memoria.
GPU_MEM_ERRORS = ("out of memory", "device not ready", "failed to create gpu mapping")

# Algunos modelos (p. ej. stt_es_fastconformer_hybrid_large_pc) entregan "presidenta ,".
_SPACE_PUNCT = re.compile(r"\s+([,.;:!?…)\]»])")
_PUNCT_SPACE = re.compile(r"([¿¡(\[«])\s+")


def tidy(text) -> str:
    """Pega la puntuación a su palabra: "presidenta ," -> "presidenta,", "¿ qué" -> "¿qué"."""
    return _PUNCT_SPACE.sub(r"\1", _SPACE_PUNCT.sub(r"\1", str(text or ""))).strip()


def split_points(audio: np.ndarray, sr: int, every_s: float, search_s: float = 5.0,
                 win_s: float = 0.1, min_last_s: float = 30.0) -> list[int]:
    """Muestras donde cortar: cada ~every_s, en la ventana de menor energía a +-search_s.

    Cortar en el punto más silencioso evita partir palabras. La última parte nunca
    queda más corta que min_last_s (se suma a la anterior).
    """
    n, step, win = len(audio), int(every_s * sr), max(1, int(win_s * sr))
    pts = [0]
    target = step
    while target < n - int(min_last_s * sr):
        lo = max(target - int(search_s * sr), pts[-1] + sr)
        hi = min(target + int(search_s * sr), n)
        frames = (hi - lo) // win
        if frames < 1:
            break
        energy = (audio[lo:lo + frames * win].reshape(frames, win) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * win + win // 2
        pts.append(cut)
        target = cut + step
    pts.append(n)
    return pts


def keep_classic_allocator() -> None:
    """Impide que NeMo active expandable_segments, que en WSL2 falla con "CUDA driver error: device
    not ready / Failed to create GPU mapping".

    El dataloader de Lhotse que usa transcribe() llama a maybe_set_cuda_expandable_segments(True)
    cada vez que se crea, y eso pisa PYTORCH_CUDA_ALLOC_CONF (NeMo solo lo desactiva con
    cuda_expandable_segments=False en la configuración del dataloader, que transcribe() no deja pasar).
    Si alguien pide expandable_segments:True en la variable de entorno, se respeta.
    """
    conf = (os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF") or "").lower()
    if "expandable_segments:true" in conf:
        return
    try:
        from nemo.collections.common.data.lhotse import dataloader as lhotse_dataloader
        lhotse_dataloader.maybe_set_cuda_expandable_segments = lambda enabled: None
    except (ImportError, AttributeError) as e:
        print(f"(no se pudo desactivar expandable_segments en NeMo: {e})", file=sys.stderr)
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")


def gpu_report(split_min: float) -> None:
    """Una línea con la GPU y el asignador de memoria, para diagnosticar desde el registro."""
    p = torch.cuda.get_device_properties(0)
    try:  # API interna de PyTorch: cada bloque de memoria dice si es "expandable"
        expandable = any(s.get("is_expandable") for s in torch.cuda.memory._snapshot()["segments"])
        alloc = "expandable_segments ACTIVO" if expandable else "clásico"
    except Exception:
        expandable, alloc = False, "?"
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, torch {torch.__version__} (CUDA {torch.version.cuda}), "
          f"asignador {alloc}, partes de {split_min:g} min", file=sys.stderr, flush=True)
    if expandable:
        print("!! expandable_segments falla en WSL2 (\"device not ready\"). Revisar que docker-compose.gpu.yml "
              "fije PYTORCH_ALLOC_CONF=expandable_segments:False.", file=sys.stderr, flush=True)


def is_gpu_mem_error(e: Exception) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or any(m in str(e).lower() for m in GPU_MEM_ERRORS)


def free_gpu() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def load_model(name: str, device: torch.device) -> ASRModel:
    if Path(name).suffix == ".nemo":
        model = ASRModel.restore_from(name, map_location=device)
    else:
        model = ASRModel.from_pretrained(model_name=name, map_location=device)
    return model.eval()


def read_phrases(path: str) -> list[str]:
    """Una frase por línea; sin vacías ni repetidas."""
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        sys.exit(f"{path}: no existe el archivo de frases.")
    return list(dict.fromkeys(" ".join(l.split()) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()))


def enable_boosting(model: ASRModel, phrases: list[str], lang: str, alpha: float) -> None:
    """Refuerzo de frases de NeMo (boosting tree) en modo rápido: búsqueda con un solo candidato.

    Probado con una audiencia de 20 min: con haz 1 corrige los nombres y tarda lo mismo que sin
    refuerzo; con haz 4 tarda el doble y borra frases enteras del literal. use_triton=False: la
    versión con Triton necesita un compilador de C que la imagen no trae, y la otra no costó tiempo.
    """
    cfg = copy.deepcopy(model.cfg.decoding)
    with open_dict(cfg):
        cfg.strategy = "beam"
        cfg.beam.beam_size = 1
        cfg.beam.boosting_tree = {"key_phrases_list": phrases, "context_score": 1.0, "depth_scaling": 1.0,
                                  "source_lang": lang, "use_triton": False}
        cfg.beam.boosting_tree_alpha = alpha
    # NeMo imprime la configuración entera, con los nombres: que no queden en los registros
    with nemo_logging.temp_verbosity(nemo_logging.WARNING):
        model.change_decoding_strategy(cfg)


def transcribe_piece(model: ASRModel, path: str, kwargs: dict, offset: float):
    with torch.inference_mode():
        out = model.transcribe([path], **kwargs)
    if isinstance(out, tuple):  # algunos decodificadores RNNT devuelven (best, all)
        out = out[0]
    hyp = out[0]
    ts = hyp.timestamp or {}
    words = [
        {"word": tidy(w["word"]), "start": round(float(w["start"]) + offset, 3),
         "end": round(float(w["end"]) + offset, 3)}
        for w in ts.get("word", []) if tidy(w.get("word"))
    ]
    segments = [
        {"text": tidy(s["segment"]), "start": round(float(s["start"]) + offset, 3),
         "end": round(float(s["end"]) + offset, 3)}
        for s in ts.get("segment", [])
    ]
    return tidy(hyp.text), words, segments


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--model", default=os.getenv("ASR_MODEL", "nvidia/canary-1b-v2"))
    ap.add_argument("--lang", default=os.getenv("ASR_LANG", "es"))
    ap.add_argument("--split-minutes", type=float, default=float(os.getenv("ASR_SPLIT_MIN", "0") or 0),
                    help="Partes de N minutos cortadas en silencios (0 = audio completo)")
    ap.add_argument("--frases", default=os.getenv("ASR_FRASES", ""),
                    help="Archivo con una frase por línea (nombres, términos) para reforzar en Canary")
    ap.add_argument("--alfa", type=float, default=float(os.getenv("ASR_REFUERZO_ALFA", "1.0") or 0),
                    help="Peso del refuerzo de frases (0 = sin refuerzo)")
    args = ap.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        sys.exit(f"{args.audio}: se esperaba 16 kHz mono. Ejecuta prep primero.")
    duration = len(audio) / sr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = int(os.getenv("CPU_THREADS", "0") or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        print(f"Ejecutando en CPU con {torch.get_num_threads()} hilos.", file=sys.stderr)

    if device.type == "cuda":
        keep_classic_allocator()

    t0 = time.time()
    model = load_model(args.model, device)
    t_load = time.time() - t0
    if device.type == "cuda":
        gpu_report(args.split_minutes)

    if args.split_minutes > 0 and duration > args.split_minutes * 60:
        pts = split_points(audio, sr, args.split_minutes * 60)
    else:
        pts = [0, len(audio)]
    pieces = list(zip(pts[:-1], pts[1:]))

    is_aed = isinstance(model, EncDecMultiTaskModel)  # familia Canary
    kwargs = {"timestamps": True, "batch_size": 1}
    if is_aed:
        kwargs.update(source_lang=args.lang, target_lang=args.lang)
    phrases = read_phrases(args.frases)
    boosting = None
    if phrases and args.alfa > 0:
        if is_aed:
            enable_boosting(model, phrases, args.lang, args.alfa)
            boosting = {"frases": len(phrases), "alfa": args.alfa}
            print(f"Refuerzo de {len(phrases)} frases (alfa {args.alfa}).", flush=True)
        else:
            print("El refuerzo de frases solo está implementado para Canary: se transcribe sin él.", flush=True)
    elif max(b - a for a, b in pieces) / sr > LONG_AUDIO_S:
        model.change_attention_model("rel_pos_local_attn", [256, 256])
        model.change_subsampling_conv_chunking_factor(1)

    t1 = time.time()
    texts, words, segments, done = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        def run(a: int, b: int, label: str) -> None:
            """Transcribe audio[a:b]; si agota la GPU, lo parte en dos en un silencio y reintenta."""
            if (a, b) == (0, len(audio)):
                path = args.audio
            else:
                path = str(Path(tmp) / f"parte_{label}.wav")
                sf.write(path, audio[a:b], sr, subtype="PCM_16")
            tp = time.time()
            try:
                text, w, s = transcribe_piece(model, path, kwargs, a / sr)
            except RuntimeError as e:
                if device.type != "cuda" or not is_gpu_mem_error(e) or b - a < 2 * MIN_RETRY_S * sr:
                    raise
                msg = str(e).strip().splitlines()[0]
            else:
                texts.append(text)
                words.extend(w)
                segments.extend(s)
                done.append((a, b))
                if len(pieces) > 1 or label != "1":
                    print(f"  parte {label}/{len(pieces)} [{a / sr / 60:5.1f}-{b / sr / 60:5.1f} min] "
                          f"{time.time() - tp:.0f}s", flush=True)
                return
            # fuera del except: la excepción ya no retiene tensores y la memoria puede liberarse
            free_gpu()
            half = (b - a) / sr / 2
            mid = a + split_points(audio[a:b], sr, half, min_last_s=half / 2)[1]
            print(f"  !! parte {label}: {msg}. Se reintenta en dos partes de ~{half / 60:.1f} min "
                  f"(para evitarlo, bajar ASR_SPLIT_MIN).", flush=True)
            run(a, mid, label + "a")
            run(mid, b, label + "b")

        for i, (a, b) in enumerate(pieces, 1):
            run(a, b, str(i))
    t_asr = time.time() - t1
    pieces = done

    if not words:
        sys.exit("El modelo no devolvió timestamps de palabra; sin ellos no se puede unir con hablantes.")

    result = {
        "model": args.model,
        "lang": args.lang,
        "audio": args.audio,
        "duration_s": round(duration, 2),
        "device": str(device),
        "threads": torch.get_num_threads() if device.type == "cpu" else None,
        "pieces_s": [[round(a / sr, 2), round(b / sr, 2)] for a, b in pieces],
        "load_s": round(t_load, 1),
        "transcribe_s": round(t_asr, 1),
        "rtf": round(t_asr / duration, 4) if duration else None,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "refuerzo": boosting,
        "text": " ".join(t.strip() for t in texts if t),
        "segments": segments,
        "words": words,
    }
    # Temporal y renombrado: un corte a mitad no deja un JSON a medias que run.sh daría por bueno
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    print(f"ASR listo: {len(words)} palabras, {duration / 60:.1f} min de audio en {t_asr / 60:.1f} min "
          f"(RTF {result['rtf']}, {len(pieces)} parte(s)), pico GPU {result['gpu_peak_gb']} GB -> {args.out}")


if __name__ == "__main__":
    main()
