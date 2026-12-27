"""Formato común de diarización para los diarizadores alternativos (DiariZen, Nemotron).

Convierte una lista de tramos {"start", "end", "speaker"} al mismo JSON que escribe diarize.py
(pyannote), para que merge.py y el visor los usen sin cambios. Solo usa la biblioteca estándar:
se importa en imágenes distintas (DiariZen con Python 3.10, NeMo con 3.12).
"""
import json
import os
import re
from pathlib import Path

EPS = 1e-6


def parse_segment(seg) -> dict:
    """Segmento de Sortformer/Nemotron (NeMo): "inicio, fin, speaker_N" como texto, o una
    secuencia con esos tres valores. El hablante puede venir como "speaker_N" o como número."""
    tokens = [t for t in re.split(r"[,\s]+", seg.strip()) if t] if isinstance(seg, str) else [str(x) for x in seg]
    nums, label = [], None
    for tok in tokens:
        try:
            nums.append(float(tok))
        except ValueError:
            label = tok
    if len(nums) < 2 or (label is None and len(nums) < 3):
        raise ValueError(f"Segmento no reconocido: {seg!r}")
    if label is None:
        label = f"speaker_{int(nums[2])}"
    return {"start": nums[0], "end": nums[1], "speaker": label}


def relabel(turns: list[dict]) -> list[dict]:
    """Etiquetas SPEAKER_00, SPEAKER_01… por orden de aparición; tiempos a 3 decimales.

    Descarta tramos de duración nula o negativa.
    """
    order: dict = {}
    out = []
    for t in sorted(turns, key=lambda t: (float(t["start"]), float(t["end"]))):
        start, end = round(float(t["start"]), 3), round(float(t["end"]), 3)
        if end - start <= 0:
            continue
        label = order.setdefault(t["speaker"], f"SPEAKER_{len(order):02d}")
        out.append({"start": start, "end": end, "speaker": label})
    return out


def exclusive(turns: list[dict]) -> list[dict]:
    """Un hablante a la vez, como la diarización exclusiva de pyannote.

    Donde dos tramos se solapan gana el más corto: suele ser la interjección ("Sí.",
    "Conforme.") encima del turno largo de quien tenía la palabra, y es la que más
    importa conservar al asignar palabras.
    """
    if not turns:
        return []
    points = sorted({t["start"] for t in turns} | {t["end"] for t in turns})
    by_start = sorted(turns, key=lambda t: t["start"])
    active: list[dict] = []
    out: list[dict] = []
    i = 0
    for a, b in zip(points, points[1:]):
        while i < len(by_start) and by_start[i]["start"] <= a + EPS:
            active.append(by_start[i])
            i += 1
        # entre dos puntos consecutivos no empieza ni termina ningún tramo: todo tramo activo cubre [a, b)
        active = [t for t in active if t["end"] > a + EPS]
        if not active:
            continue
        win = min(active, key=lambda t: (t["end"] - t["start"], t["start"], t["speaker"]))
        if out and out[-1]["speaker"] == win["speaker"] and abs(out[-1]["end"] - a) < EPS:
            out[-1]["end"] = b
        else:
            out.append({"start": a, "end": b, "speaker": win["speaker"]})
    return out


def build_result(raw_turns: list[dict], *, pipeline: str, audio: str, duration_s: float, device: str,
                 params: dict, load_s: float, diarize_s: float, gpu_peak_gb, extra: dict | None = None) -> dict:
    """Mismo esquema que diar.json de diarize.py. Sin identificación de voces registradas:
    las huellas de voiceprints.json se calcularon con los embeddings de pyannote y no sirven
    para otro modelo."""
    turns = relabel(raw_turns)
    excl = exclusive(turns)
    speakers = list(dict.fromkeys(t["speaker"] for t in turns))
    talk = {s: 0.0 for s in speakers}
    for t in excl:
        talk[t["speaker"]] += t["end"] - t["start"]
    result = {
        "pipeline": pipeline,
        "audio": audio,
        "duration_s": round(duration_s, 2),
        "device": device,
        "params": params,
        "load_s": round(load_s, 1),
        "diarize_s": round(diarize_s, 1),
        "gpu_peak_gb": gpu_peak_gb,
        "speakers": speakers,
        "talk_time_s": {k: round(v, 1) for k, v in talk.items()},
        "identified": {},
        "voice_threshold": None,
        "similarity": {},
        "turns": turns,
        "exclusive_turns": [{**t, "start": round(t["start"], 3), "end": round(t["end"], 3)} for t in excl],
    }
    if extra:
        result.update(extra)
    return result


def write_result(result: dict, out: str) -> None:
    # Temporal y renombrado: un corte a mitad no deja un JSON a medias que run.sh daría por bueno
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    print(f"Diarización lista ({result['pipeline']}): {len(result['speakers'])} hablantes, "
          f"{len(result['exclusive_turns'])} tramos en {result['diarize_s']:.0f}s, "
          f"pico GPU {result['gpu_peak_gb']} GB -> {out}")
    for s in result["speakers"]:
        print(f"  {s}: {result['talk_time_s'][s] / 60:5.1f} min")
