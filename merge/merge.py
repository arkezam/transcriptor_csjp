"""Une transcripción (palabras con tiempo) y diarización (tramos por hablante).

Regla: cada palabra va al hablante con el que más se solapa en la diarización
EXCLUSIVA. Si cae en un hueco, va al tramo más cercano dentro de --max-gap.
Las que siguen sin hablante heredan del vecino más próximo y quedan marcadas.
Luego se suavizan "islas" cortas sin evidencia de diarización entre dos bloques del
mismo hablante y se agrupan palabras consecutivas en intervenciones.
Solo usa la biblioteca estándar.
"""
import argparse
import json
import os
from bisect import bisect_right
from pathlib import Path

OVERLAP, NEAREST, NEIGHBOR, SMOOTHED = "solape", "cercano", "vecino", "suavizado"


def assign_words(words: list[dict], turns: list[dict], max_gap: float) -> list[dict]:
    """Asigna hablante a cada palabra. `turns` debe ser la diarización exclusiva (sin solapes)."""
    turns = sorted(turns, key=lambda t: t["start"])
    starts = [t["start"] for t in turns]
    out = []
    for w in words:
        ws, we = w["start"], max(w["end"], w["start"] + 0.01)
        k = bisect_right(starts, we) - 1  # último tramo que empieza antes de que termine la palabra
        overlap: dict[str, float] = {}
        j = k
        while j >= 0 and turns[j]["end"] > ws:
            ov = min(we, turns[j]["end"]) - max(ws, turns[j]["start"])
            if ov > 0:
                overlap[turns[j]["speaker"]] = overlap.get(turns[j]["speaker"], 0.0) + ov
            j -= 1
        speaker, how = None, None
        if overlap:
            speaker, how = max(overlap, key=overlap.get), OVERLAP
        else:
            best = None
            if k >= 0:
                best = (ws - turns[k]["end"], turns[k]["speaker"])
            if k + 1 < len(turns):
                d = turns[k + 1]["start"] - we
                if best is None or d < best[0]:
                    best = (d, turns[k + 1]["speaker"])
            if best and best[0] <= max_gap:
                speaker, how = best[1], NEAREST
        out.append({**w, "speaker": speaker, "how": how})
    return out


def fill_unassigned(words: list[dict]) -> None:
    """Palabras sin tramo cercano: heredan del vecino asignado más próximo en tiempo."""
    n = len(words)
    prev = [None] * n
    last = None
    for i in range(n):
        if words[i]["speaker"] is not None and words[i]["how"] != NEIGHBOR:
            last = i
        prev[i] = last
    nxt = [None] * n
    last = None
    for i in range(n - 1, -1, -1):
        if words[i]["speaker"] is not None and words[i]["how"] != NEIGHBOR:
            last = i
        nxt[i] = last
    for i, w in enumerate(words):
        if w["speaker"] is not None:
            continue
        p, q = prev[i], nxt[i]
        cands = []
        if p is not None:
            cands.append((w["start"] - words[p]["end"], words[p]["speaker"]))
        if q is not None:
            cands.append((words[q]["start"] - w["end"], words[q]["speaker"]))
        if cands:
            w["speaker"], w["how"] = min(cands)[1], NEIGHBOR


def runs(words: list[dict]) -> list[tuple[int, int]]:
    """Índices [ini, fin) de bloques consecutivos con el mismo hablante."""
    res, i = [], 0
    while i < len(words):
        j = i
        while j < len(words) and words[j]["speaker"] == words[i]["speaker"]:
            j += 1
        res.append((i, j))
        i = j
    return res


def smooth_islands(words: list[dict], max_words: int, max_dur: float) -> None:
    """Reasigna bloques cortos (<= max_words, < max_dur s) rodeados por el mismo hablante,
    solo si ninguna de sus palabras tiene solape real con la diarización. Así no se borran
    interjecciones legítimas ("Sí.", "Conforme.") que pyannote sí detectó como otra voz."""
    if max_words <= 0:
        return
    r = runs(words)
    for idx in range(1, len(r) - 1):
        a, b = r[idx]
        before, after = words[r[idx - 1][0]]["speaker"], words[r[idx + 1][0]]["speaker"]
        dur = words[b - 1]["end"] - words[a]["start"]
        no_evidence = all(w["how"] != OVERLAP for w in words[a:b])
        if before == after and no_evidence and (b - a) <= max_words and dur < max_dur:
            for w in words[a:b]:
                w["speaker"], w["how"] = before, SMOOTHED


def group_utterances(words: list[dict], max_pause: float) -> list[dict]:
    utts: list[dict] = []
    for w in words:
        cur = utts[-1] if utts else None
        if cur and cur["speaker_id"] == w["speaker"] and w["start"] - cur["end"] <= max_pause:
            cur["end"] = w["end"]
            cur["_words"].append(w["word"])
        else:
            utts.append({"start": w["start"], "end": w["end"], "speaker_id": w["speaker"], "_words": [w["word"]]})
    for u in utts:
        u["text"] = " ".join(u.pop("_words")).strip()
    return utts


def speaker_names(order: list[str], identified: dict) -> dict[str, str]:
    """SPEAKER_XX -> nombre registrado o HABLANTE_N (numerado por orden de aparición)."""
    names, n = {}, 0
    for sid in order:
        if sid in identified:
            names[sid] = identified[sid]["name"].upper()
        else:
            n += 1
            names[sid] = f"HABLANTE_{n:02d}"
    return names


def hhmmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def merge(asr: dict, diar: dict, max_gap: float = 1.0, max_pause: float = 5.0,
          smooth_words: int = 2, smooth_dur: float = 1.0) -> dict:
    words = assign_words(asr["words"], diar["exclusive_turns"], max_gap)
    fill_unassigned(words)
    smooth_islands(words, smooth_words, smooth_dur)
    utts = group_utterances(words, max_pause)

    order = list(dict.fromkeys(u["speaker_id"] for u in utts if u["speaker_id"] is not None))
    names = speaker_names(order, diar.get("identified", {}))
    for u in utts:
        u["speaker"] = names.get(u["speaker_id"], "DESCONOCIDO")

    stats = {SMOOTHED: 0, OVERLAP: 0, NEAREST: 0, NEIGHBOR: 0, None: 0}
    for w in words:
        stats[w["how"]] += 1
    total = len(words) or 1
    qa = {
        "palabras": len(words),
        "por_solape_pct": round(100 * stats[OVERLAP] / total, 1),
        "por_cercania_pct": round(100 * stats[NEAREST] / total, 1),
        "por_vecino_pct": round(100 * stats[NEIGHBOR] / total, 1),
        "suavizadas_pct": round(100 * stats[SMOOTHED] / total, 1),
        "sin_hablante": stats[None],
    }
    speakers = {
        sid: {
            "label": names[sid],
            "identified": diar.get("identified", {}).get(sid),
            "talk_time_s": diar.get("talk_time_s", {}).get(sid),
            "intervenciones": sum(1 for u in utts if u["speaker_id"] == sid),
        }
        for sid in order
    }
    return {
        "meta": {
            "asr_model": asr.get("model"),
            "asr_refuerzo": asr.get("refuerzo"),
            "diar_pipeline": diar.get("pipeline"),
            "duration_s": asr.get("duration_s"),
            "params": {"max_gap": max_gap, "max_pause": max_pause,
                       "smooth_words": smooth_words, "smooth_dur": smooth_dur},
        },
        "qa": qa,
        "speakers": speakers,
        "utterances": utts,
        # prob: confianza de Whisper por palabra (NeMo no la entrega); el editor subraya las dudosas
        "words": [{k: w[k] for k in ("word", "start", "end", "speaker", "how", "prob") if k in w} for w in words],
    }


def to_text(result: dict) -> str:
    return "\n".join(f"[{hhmmss(u['start'])}] {u['speaker']}: {u['text']}" for u in result["utterances"]) + "\n"


def escribir(path: Path, texto: str) -> None:
    """Temporal y renombrado: un corte a mitad no deja un archivo a medias que pase por bueno."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--diar", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-gap", type=float, default=1.0, help="s máx. para asignar por cercanía")
    ap.add_argument("--max-pause", type=float, default=5.0, help="pausa que parte una intervención")
    ap.add_argument("--smooth-words", type=int, default=2, help="0 desactiva el suavizado")
    ap.add_argument("--smooth-dur", type=float, default=1.0)
    args = ap.parse_args()

    asr = json.loads(Path(args.asr).read_text(encoding="utf-8"))
    diar = json.loads(Path(args.diar).read_text(encoding="utf-8"))
    result = merge(asr, diar, args.max_gap, args.max_pause, args.smooth_words, args.smooth_dur)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # El .txt primero: si existe transcript.json (lo que lee el worker), los dos están completos
    escribir(out / "transcript.txt", to_text(result))
    escribir(out / "transcript.json", json.dumps(result, ensure_ascii=False, indent=1))

    qa = result["qa"]
    print(f"Unión lista: {len(result['utterances'])} intervenciones, {len(result['speakers'])} hablantes -> {out}")
    print(f"  palabras {qa['palabras']}: solape {qa['por_solape_pct']}% | cercanía {qa['por_cercania_pct']}% | "
          f"vecino {qa['por_vecino_pct']}% | suavizadas {qa['suavizadas_pct']}%")
    if qa["por_vecino_pct"] > 5:
        print("  AVISO: >5 % de palabras sin tramo de voz cercano. Revisa alucinaciones del ASR en silencios "
              "o voz no detectada por la diarización.")


if __name__ == "__main__":
    main()
