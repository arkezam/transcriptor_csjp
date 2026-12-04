"""Compara la asignación de hablantes de varias corridas contra una referencia corregida a mano.

Referencia: copia de un transcript.txt con el hablante de cada línea corregido, y partida en dos
donde hablaba otra persona. Cada línea: "[hh:mm:ss] NOMBRE: texto". La hora puede ser aproximada o
quedar vacía ("[] NOMBRE: texto"); una línea sin ese prefijo continúa a la anterior.

Métrica: % de palabras con el hablante equivocado.
- Las palabras de la referencia y de cada corrida se alinean por texto, así que sirve aunque la
  corrida use otro modelo ASR o se haya corregido el texto: solo cuentan las palabras que
  coinciden (la "cobertura" dice cuántas).
- Los nombres de la referencia (JUEZ, FISCAL…) se emparejan con los SPEAKER_XX de cada corrida de
  la forma que más palabras acierta (algoritmo húngaro), uno a uno. Si la corrida parte a una
  persona en dos hablantes, las palabras de la parte no emparejada cuentan como error, igual que
  si junta a dos personas en uno.

Uso:
  python evaluar.py --ref /data/output/<id>/referencia.txt            # todas las corridas de <id>
  python evaluar.py --ref ... /data/output/<id>/canary-1b-v2/transcript.json ...
Resultado en pantalla y una fila por corrida en evaluacion.csv, junto a la referencia.
Solo usa la biblioteca estándar.
"""
import argparse
import csv
import json
import re
import sys
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

LINE = re.compile(r"^\s*\[[^\]]*\]\s*([^:]+?)\s*:\s?(.*)$")
NON_WORD = re.compile(r"[^\w]+")


def norm(word: str) -> str:
    """Minúsculas y sin puntuación: "Señoría," -> "señoría"."""
    return NON_WORD.sub("", word.lower())


def parse_reference(text: str) -> list[tuple[str, str]]:
    """(palabra normalizada, hablante) por cada palabra de la referencia."""
    out, speaker = [], None
    for n, line in enumerate(text.splitlines(), 1):
        m = LINE.match(line)
        if m:
            speaker, line = m.group(1).strip(), m.group(2)
        elif not line.strip():
            continue
        elif speaker is None:
            raise ValueError(f"línea {n}: falta el prefijo \"[hh:mm:ss] NOMBRE:\" -> {line[:60]!r}")
        out += [(w, speaker) for w in (norm(t) for t in line.split()) if w]
    return out


def load_run(path: Path) -> tuple[list[tuple[str, str | None]], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    words = [(w, x.get("speaker")) for x in data["words"] if (w := norm(str(x["word"])))]
    labels = {sid: s.get("label", sid) for sid, s in data.get("speakers", {}).items()}
    return words, {"meta": data.get("meta", {}), "labels": labels}


def align(ref: list[str], hyp: list[str]) -> list[tuple[int, int]]:
    """Pares (i_ref, i_hyp) de palabras iguales, en orden."""
    if ref == hyp:
        return [(i, i) for i in range(len(ref))]
    sm = SequenceMatcher(None, ref, hyp, autojunk=False)
    return [(a + k, b + k) for a, b, size in sm.get_matching_blocks() for k in range(size)]


def hungarian(cost: list[list[float]]) -> list[int]:
    """Asignación de costo mínimo en una matriz cuadrada: fila i -> columna resultado[i]."""
    n = len(cost)
    inf = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [inf] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    result = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            result[p[j] - 1] = j - 1
    return result


def best_mapping(conf: dict[str, dict[str, int]]) -> dict[str, str]:
    """Referencia -> hablante de la corrida, uno a uno, maximizando palabras acertadas."""
    refs = sorted(conf)
    hyps = sorted({h for row in conf.values() for h in row if h is not None})
    if not refs or not hyps:
        return {}
    n = max(len(refs), len(hyps))
    top = max((c for row in conf.values() for c in row.values()), default=0)
    cost = [[top - (conf[refs[i]].get(hyps[j], 0) if i < len(refs) and j < len(hyps) else 0)
             for j in range(n)] for i in range(n)]
    assign = hungarian(cost)
    return {refs[i]: hyps[assign[i]] for i in range(len(refs))
            if assign[i] < len(hyps) and conf[refs[i]].get(hyps[assign[i]], 0) > 0}


def evaluate(ref: list[tuple[str, str]], hyp: list[tuple[str, str | None]]) -> dict:
    pairs = align([w for w, _ in ref], [w for w, _ in hyp])
    conf: dict[str, dict[str, int]] = {}
    for i, j in pairs:
        row = conf.setdefault(ref[i][1], {})
        row[hyp[j][1]] = row.get(hyp[j][1], 0) + 1
    mapping = best_mapping(conf)
    per_speaker = {}
    for r, row in conf.items():
        total = sum(row.values())
        ok = row.get(mapping.get(r), 0) if r in mapping else 0
        wrong = {h: c for h, c in row.items() if h != mapping.get(r)}
        per_speaker[r] = {"palabras": total, "errores": total - ok, "emparejado": mapping.get(r),
                          "confusion": max(wrong, key=wrong.get) if wrong else None}
    compared = len(pairs)
    errors = sum(s["errores"] for s in per_speaker.values())
    return {
        "palabras_ref": len(ref),
        "comparadas": compared,
        "cobertura_pct": round(100 * compared / len(ref), 1) if ref else 0.0,
        "hablantes_ref": len({s for _, s in ref}),
        "hablantes_corrida": len({s for _, s in hyp if s is not None}),
        "error_pct": round(100 * errors / compared, 2) if compared else None,
        "por_hablante": per_speaker,
    }


def dec(x) -> str:
    return "-" if x is None else str(x).replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="transcript.txt corregido a mano")
    ap.add_argument("runs", nargs="*", help="transcript.json a evaluar (por defecto, todos los de la carpeta de la referencia)")
    ap.add_argument("--detalle", action="store_true", help="desglose por hablante de la referencia")
    args = ap.parse_args()

    ref_path = Path(args.ref)
    ref = parse_reference(ref_path.read_text(encoding="utf-8-sig"))
    if not ref:
        sys.exit(f"{ref_path}: la referencia no tiene palabras.")
    runs = [Path(r) for r in args.runs] or sorted(ref_path.parent.glob("*/transcript.json"))
    if not runs:
        sys.exit(f"No hay corridas (*/transcript.json) en {ref_path.parent}")

    rows = []
    print(f"Referencia: {ref_path} ({len(ref)} palabras, {len({s for _, s in ref})} hablantes)\n")
    print(f"{'corrida':<44} {'comparadas':>10} {'cobertura':>9} {'hablantes':>9} {'error hablante':>14}")
    for path in runs:
        hyp, info = load_run(path)
        res = evaluate(ref, hyp)
        name = path.parent.name
        print(f"{name:<44} {res['comparadas']:>10} {dec(res['cobertura_pct']) + ' %':>9} "
              f"{str(res['hablantes_corrida']) + '/' + str(res['hablantes_ref']):>9} "
              f"{dec(res['error_pct']) + ' %':>14}")
        if args.detalle:
            labels = info["labels"]
            for spk, s in sorted(res["por_hablante"].items(), key=lambda kv: -kv[1]["palabras"]):
                pct = 100 * s["errores"] / s["palabras"] if s["palabras"] else 0
                emp = labels.get(s["emparejado"], s["emparejado"]) or "(ninguno)"
                conf = f"; se confunde sobre todo con {labels.get(s['confusion'], s['confusion'])}" if s["errores"] else ""
                print(f"    {spk:<20} {s['palabras']:>6} palabras  {dec(round(pct, 1)):>5} % error  -> {emp}{conf}")
        rows.append([datetime.now().strftime("%Y-%m-%d %H:%M"), ref_path.name, name,
                     info["meta"].get("asr_model", ""), info["meta"].get("diar_pipeline", ""),
                     res["palabras_ref"], res["comparadas"], dec(res["cobertura_pct"]),
                     res["hablantes_ref"], res["hablantes_corrida"], dec(res["error_pct"])])

    out = ref_path.parent / "evaluacion.csv"
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(["fecha", "referencia", "corrida", "asr", "diarizacion", "palabras_ref", "comparadas",
                        "cobertura_pct", "hablantes_ref", "hablantes_corrida", "error_hablante_pct"])
        w.writerows(rows)
    print(f"\nMenor «error hablante» = mejor diarización. Cobertura baja (< 90 %) = la corrida usa otro texto"
          f" (otro ASR o texto corregido): el error se mide solo sobre las palabras que coinciden.")
    print(f"Filas agregadas a {out}")


if __name__ == "__main__":
    main()
