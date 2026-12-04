"""Diarización con DiariZen (BUT, WavLM + Conformer sobre pyannote 3.x) -> mismo JSON que diarize.py.

Modelo por defecto: BUT-FIT/diarizen-wavlm-large-s80-md-v2. Pesos con licencia CC BY-NC 4.0
(uso no comercial); el código es MIT. Corre en su propia imagen (Dockerfile.diarizen) porque trae
un fork de pyannote 3.x que choca con pyannote 4 de la imagen diar.
Sin identificación de voces registradas: devuelve SPEAKER_XX (ver turns.build_result).

Ajustes para audiencias largas (por defecto, los de config.toml del modelo):
  DIARIZEN_STEP   paso de la ventana de 16 s, como fracción (0.1 = cada 1,6 s). El agrupamiento
                  crece con el cuadrado del número de ventanas y corre en un solo núcleo: con 0.2
                  hay la mitad de ventanas y agrupa ~4 veces más rápido, con algo menos de detalle.
  DIARIZEN_BATCH  ventanas por lote en la GPU (32). Bajarlo si se agota la memoria de la GPU.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from turns import build_result, write_result

DEFAULT_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--model", default=os.getenv("DIARIZEN_MODEL", DEFAULT_MODEL))
    ap.add_argument("--num-speakers", type=int, help="Número exacto (solo si es seguro)")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--step", type=float, default=float(os.getenv("DIARIZEN_STEP", "0") or 0),
                    help="Paso de la ventana como fracción de 16 s (0 = el del modelo)")
    ap.add_argument("--batch", type=int, default=int(os.getenv("DIARIZEN_BATCH", "0") or 0),
                    help="Ventanas por lote (0 = el del modelo)")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        threads = int(os.getenv("CPU_THREADS", "0") or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        print(f"Ejecutando en CPU con {torch.get_num_threads()} hilos.", file=sys.stderr)

    import toml
    from diarizen.pipelines.inference import DiariZenPipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    # Lo mismo que DiariZenPipeline.from_pretrained, pero pasando config_parse para cambiar
    # parámetros de config.toml. Descarga a HF_HOME (/models/hf); con HF_HUB_OFFLINE=1 usa
    # solo lo ya descargado.
    hub = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(repo_id=args.model))
    embedding = hf_hub_download(repo_id="pyannote/wespeaker-voxceleb-resnet34-LM", filename="pytorch_model.bin")
    config = toml.load(hub / "config.toml")
    inference, clustering = config["inference"]["args"], config["clustering"]["args"]
    # DiariZen no recibe el número de hablantes en la llamada: lo toma de config.toml (min 1, max 20).
    lo = args.num_speakers or args.min_speakers
    hi = args.num_speakers or args.max_speakers
    if lo:
        clustering["min_speakers"] = lo
    if hi:
        clustering["max_speakers"] = hi
    if args.step > 0:
        inference["segmentation_step"] = args.step
    if args.batch > 0:
        inference["batch_size"] = args.batch
    pipeline = DiariZenPipeline(diarizen_hub=hub.absolute(), embedding_model=embedding, config_parse=config)
    t_load = time.time() - t0
    params = {"min_speakers": pipeline.min_speakers, "max_speakers": pipeline.max_speakers,
              "segmentation_step": inference["segmentation_step"], "batch_size": inference["batch_size"]}

    t1 = time.time()
    with torch.inference_mode():
        annotation = pipeline(args.audio, sess_name="audio")
    t_diar = time.time() - t1

    raw = [{"start": seg.start, "end": seg.end, "speaker": str(label)}
           for seg, _, label in annotation.itertracks(yield_label=True)]
    result = build_result(
        raw, pipeline=args.model, audio=args.audio, duration_s=sf.info(args.audio).duration,
        device=device, params=params, load_s=t_load, diarize_s=t_diar,
        gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
