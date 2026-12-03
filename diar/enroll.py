"""Registro de huellas de voz (jueces, relator) para reconocerlos en cada audiencia.

Dos formas de registrar:

1) Desde muestras de audio (30-90 s de voz limpia de UNA persona por archivo):
     python enroll.py audio --name relator --file /voices/samples/relator_01.wav
   Puedes repetirlo con varias muestras: se promedian.

2) Desde una audiencia ya procesada, cuando ya sabes quién era SPEAKER_XX:
     python enroll.py from-diar --name juez_ponente --diar /data/work/aud01/diar.npz --speaker SPEAKER_02
   No requiere GPU ni volver a procesar audio.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from voices import save_voiceprint

DOMINANCE_WARN = 0.8  # si el hablante principal tiene menos del 80 % del habla, la muestra no es limpia


def enroll_from_audio(name: str, file: str, out: str) -> None:
    import soundfile as sf
    from diarize import DEFAULT_PIPELINE, load_pipeline, run_pipeline

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sample.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", file,
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
        if sf.info(str(wav)).duration < 10:
            sys.exit("La muestra dura menos de 10 s; usa 30-90 s de voz.")
        pipeline, _ = load_pipeline(os.getenv("DIAR_PIPELINE", DEFAULT_PIPELINE))
        output = run_pipeline(pipeline, str(wav))

    labels = list(output.speaker_diarization.labels())
    if not labels or output.speaker_embeddings is None:
        sys.exit("No se detectó voz en la muestra.")
    talk = {lab: 0.0 for lab in labels}
    for seg, _, lab in output.exclusive_speaker_diarization.itertracks(yield_label=True):
        talk[lab] += seg.duration
    main = max(talk, key=talk.get)
    share = talk[main] / max(sum(talk.values()), 1e-6)
    if share < DOMINANCE_WARN:
        print(f"AVISO: la voz principal es solo el {share:.0%} del habla; la muestra tiene otras voces.",
              file=sys.stderr)
    save_voiceprint(out, name, output.speaker_embeddings[labels.index(main)], source=file)
    print(f"Registrado '{name}' desde {file} ({talk[main]:.0f}s de voz, {share:.0%} del total) -> {out}")


def enroll_from_diar(name: str, diar_npz: str, speaker: str, out: str) -> None:
    data = np.load(diar_npz)
    labels = [str(x) for x in data["labels"]]
    if speaker not in labels:
        sys.exit(f"{speaker} no está en {diar_npz}. Disponibles: {', '.join(labels)}")
    emb = data["centroids"][labels.index(speaker)]
    if not np.any(emb):
        sys.exit(f"{speaker} no tiene embedding válido en {diar_npz} (habló muy poco).")
    save_voiceprint(out, name, emb, source=f"{diar_npz}#{speaker}")
    print(f"Registrado '{name}' desde {diar_npz} ({speaker}) -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.getenv("VOICEPRINTS", "/voices/voiceprints.json"))
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("audio")
    a.add_argument("--name", required=True)
    a.add_argument("--file", required=True)
    d = sub.add_parser("from-diar")
    d.add_argument("--name", required=True)
    d.add_argument("--diar", required=True, help="diar.npz generado por diarize.py")
    d.add_argument("--speaker", required=True)
    args = ap.parse_args()

    if args.mode == "audio":
        enroll_from_audio(args.name, args.file, args.out)
    else:
        enroll_from_diar(args.name, args.diar, args.speaker, args.out)


if __name__ == "__main__":
    main()
