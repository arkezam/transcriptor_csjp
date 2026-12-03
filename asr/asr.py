"""Transcripción con NeMo -> JSON con palabras y tiempos.

Por defecto usa nvidia/canary-1b-v2. Cualquier modelo ASR de NeMo con timestamps
(p. ej. nvidia/parakeet-tdt-0.6b-v3) funciona cambiando --model / ASR_MODEL.
Con --split-minutes el audio se transcribe en partes cortadas en silencios, lo que
limita la memoria (necesario en CPU con 16 GB y en GPU con audios de más de 1 h).
"""
import argparse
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
from nemo.collections.asr.models import ASRModel, EncDecMultiTaskModel

# FastConformer con atención completa (Parakeet) se degrada o se queda sin memoria
# pasados ~20 min; para esos modelos se activa atención local. Canary hace su
# propio troceo dinámico cuando se transcribe un único archivo.
LONG_AUDIO_S = 20 * 60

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


def load_model(name: str, device: torch.device) -> ASRModel:
    if Path(name).suffix == ".nemo":
        model = ASRModel.restore_from(name, map_location=device)
    else:
        model = ASRModel.from_pretrained(model_name=name, map_location=device)
    return model.eval()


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

    t0 = time.time()
    model = load_model(args.model, device)
    t_load = time.time() - t0

    if args.split_minutes > 0 and duration > args.split_minutes * 60:
        pts = split_points(audio, sr, args.split_minutes * 60)
    else:
        pts = [0, len(audio)]
    pieces = list(zip(pts[:-1], pts[1:]))

    is_aed = isinstance(model, EncDecMultiTaskModel)  # familia Canary
    kwargs = {"timestamps": True, "batch_size": 1}
    if is_aed:
        kwargs.update(source_lang=args.lang, target_lang=args.lang)
    elif max(b - a for a, b in pieces) / sr > LONG_AUDIO_S:
        model.change_attention_model("rel_pos_local_attn", [256, 256])
        model.change_subsampling_conv_chunking_factor(1)

    t1 = time.time()
    texts, words, segments = [], [], []
    if len(pieces) == 1:
        text, words, segments = transcribe_piece(model, args.audio, kwargs, 0.0)
        texts.append(text)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for i, (a, b) in enumerate(pieces, 1):
                path = str(Path(tmp) / f"parte_{i:03d}.wav")
                sf.write(path, audio[a:b], sr, subtype="PCM_16")
                tp = time.time()
                text, w, s = transcribe_piece(model, path, kwargs, a / sr)
                texts.append(text)
                words += w
                segments += s
                print(f"  parte {i}/{len(pieces)} [{a / sr / 60:5.1f}-{b / sr / 60:5.1f} min] "
                      f"{time.time() - tp:.0f}s", flush=True)
    t_asr = time.time() - t1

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
        "text": " ".join(t.strip() for t in texts if t),
        "segments": segments,
        "words": words,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ASR listo: {len(words)} palabras, {duration / 60:.1f} min de audio en {t_asr / 60:.1f} min "
          f"(RTF {result['rtf']}, {len(pieces)} parte(s)), pico GPU {result['gpu_peak_gb']} GB -> {args.out}")


if __name__ == "__main__":
    main()
