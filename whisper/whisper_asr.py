"""Transcripción con Whisper (faster-whisper / CTranslate2) -> mismo JSON que asr.py.

Whisper respeta el idioma pedido (ASR_LANG) y en CPU corre cuantizado (int8).
Modelos: un repositorio de Hugging Face en formato CTranslate2, p. ej.
Systran/faster-whisper-large-v3 (por defecto). El audio se procesa en ventanas de 30 s,
así que la memoria no crece con la duración y no hace falta partirlo (ASR_SPLIT_MIN no aplica).
Con --frases recibe como pista los nombres y términos de la audiencia (ver hotwords.py).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import ctranslate2
import soundfile as sf
from faster_whisper import BatchedInferencePipeline, WhisperModel

from hotwords import read_phrases, select


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--model", default=os.getenv("ASR_MODEL", "Systran/faster-whisper-large-v3"))
    ap.add_argument("--lang", default=os.getenv("ASR_LANG", "es"))
    ap.add_argument("--compute-type", default=os.getenv("WHISPER_COMPUTE", ""),
                    help="int8 (CPU, por defecto), float32 (CPU, más lento) o float16 (GPU)")
    # beam 1 por defecto: en la audiencia de prueba, beam 5 se saltó 29 s de habla de videollamada
    # (62 palabras) y quedó más lejos de Canary (25,8 % frente a 17,0 %), además de ser más lento.
    ap.add_argument("--beam-size", type=int, default=int(os.getenv("WHISPER_BEAM", "1") or 1))
    # Modo por lotes: cada tramo de voz (VAD, hasta 30 s) se transcribe por separado. En el modo
    # secuencial (0) Whisper arrastra su posición entre ventanas y en la audiencia de prueba saltó
    # 4 tramos de 20-36 s con habla (168 palabras de Canary).
    ap.add_argument("--batch-size", type=int, default=int(os.getenv("WHISPER_BATCH", "4") or 0),
                    help="Tramos por lote (4 por defecto); 0 = modo secuencial")
    ap.add_argument("--frases", default=os.getenv("ASR_FRASES", ""),
                    help="Archivo con una frase por línea (nombres, términos) que se da como pista")
    ap.add_argument("--hotwords-tokens", type=int, default=int(os.getenv("WHISPER_HOTWORDS_TOKENS", "150") or 0),
                    help="Tope de tokens de la pista (0 = sin pista)")
    args = ap.parse_args()
    phrases = read_phrases(args.frases)

    audio, sr = sf.read(args.audio, dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        sys.exit(f"{args.audio}: se esperaba 16 kHz mono. Ejecuta prep primero.")
    duration = len(audio) / sr

    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8")
    threads = int(os.getenv("CPU_THREADS", "0") or 0)
    print(f"Ejecutando en {device.upper()}"
          + (f" con {threads or os.cpu_count()} hilos" if device == "cpu" else "")
          + f" ({compute}).", file=sys.stderr)

    t0 = time.time()
    model = WhisperModel(args.model, device=device, compute_type=compute, cpu_threads=threads,
                         local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1")
    t_load = time.time() - t0

    def count_tokens(text: str) -> int:
        return len(model.hf_tokenizer.encode(" " + text, add_special_tokens=False).ids)

    chosen = select(phrases, count_tokens, args.hotwords_tokens)
    hotwords = ", ".join(chosen) or None
    boosting = {"frases": len(chosen), "tokens": count_tokens(hotwords)} if hotwords else None
    if boosting:  # solo cifras: los nombres no deben quedar en los registros
        print(f"Pista con {len(chosen)} de {len(phrases)} frases ({boosting['tokens']} tokens).", flush=True)

    t1 = time.time()
    # vad_filter: Silero VAD salta los silencios (Whisper tiende a inventar texto en ellos); por eso
    # no hace falta además descartar ventanas "sin voz" (no_speech_threshold=None), que con voz de
    # videollamada descarta habla real.
    # condition_on_previous_text=False: evita que un error o una repetición se arrastre a
    # las ventanas siguientes, frecuente en audios largos.
    common = dict(language=args.lang, task="transcribe", beam_size=args.beam_size,
                  word_timestamps=True, condition_on_previous_text=False, hotwords=hotwords)
    if args.batch_size > 0:
        segments, _ = BatchedInferencePipeline(model=model).transcribe(
            audio, batch_size=args.batch_size, **common)
    else:
        segments, _ = model.transcribe(
            audio, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
            no_speech_threshold=None, **common)
    words, segs, texts, report = [], [], [], 300.0
    for s in segments:
        text = s.text.strip()
        if text:
            segs.append({"text": text, "start": round(s.start, 3), "end": round(s.end, 3)})
            texts.append(text)
        for w in s.words or []:
            raw, txt = w.word, w.word.strip()
            if not txt:
                continue
            # Whisper parte los números: "1" ".624" ".50" -> "1.624.50" (continuación sin espacio)
            if words and not raw.startswith(" ") and words[-1]["word"][-1:].isdigit() and re.match(r"[.,\-]\d", txt):
                words[-1]["word"] += txt
                words[-1]["end"] = round(w.end, 3)
                continue
            words.append({"word": txt, "start": round(w.start, 3), "end": round(w.end, 3),
                          "prob": round(w.probability, 3)})
        if s.end >= report:
            print(f"  {s.end / 60:5.1f} de {duration / 60:.1f} min  ({time.time() - t1:.0f}s)", flush=True)
            report += 300.0
    t_asr = time.time() - t1

    if not words:
        sys.exit("El modelo no devolvió timestamps de palabra; sin ellos no se puede unir con hablantes.")

    result = {
        "model": args.model,
        "lang": args.lang,
        "audio": args.audio,
        "duration_s": round(duration, 2),
        "device": device,
        "threads": (threads or os.cpu_count()) if device == "cpu" else None,
        "compute_type": compute,
        "beam_size": args.beam_size,
        "batch_size": args.batch_size,
        "refuerzo": boosting,
        "pieces_s": [[0.0, round(duration, 2)]],
        "load_s": round(t_load, 1),
        "transcribe_s": round(t_asr, 1),
        "rtf": round(t_asr / duration, 4) if duration else None,
        "gpu_peak_gb": None,
        "text": " ".join(texts),
        "segments": segs,
        "words": words,
    }
    # Temporal y renombrado: un corte a mitad no deja un JSON a medias que run.sh daría por bueno
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    print(f"ASR listo: {len(words)} palabras, {duration / 60:.1f} min de audio en {t_asr / 60:.1f} min "
          f"(RTF {result['rtf']}, {compute}, beam {args.beam_size}, lotes {args.batch_size}) -> {args.out}")


if __name__ == "__main__":
    main()
