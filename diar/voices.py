"""Huellas de voz (enrolamiento) sobre los embeddings de pyannote. Solo depende de numpy.

La identificación por huella integrada de pyannoteAI es exclusiva de Precision-2 (nube).
Con Community-1 se hace aquí: se comparan los centroides que devuelve el pipeline
(output.speaker_embeddings) contra centroides de voces registradas, calculados con el
MISMO pipeline, de modo que ambos viven en el mismo espacio.
"""
import json
import os
from pathlib import Path

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def load_voiceprints(path: str | Path) -> dict[str, np.ndarray]:
    """Huellas registradas, o {} si no hay archivo. Ruta vacía: no identificar (así lo pide el worker)."""
    if not str(path).strip():
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {name: np.asarray(v["embedding"], dtype=np.float32) for name, v in data.items()}


def save_voiceprint(path: str | Path, name: str, embedding: np.ndarray, source: str) -> None:
    """Agrega una muestra a la huella `name` (promedio de embeddings normalizados)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    emb = _normalize(np.asarray(embedding, dtype=np.float64))
    entry = data.get(name)
    if entry:
        n = entry["n"]
        prev = np.asarray(entry["embedding"], dtype=np.float64)
        emb = _normalize((prev * n + emb) / (n + 1))
        entry.update(embedding=emb.tolist(), n=n + 1, sources=entry["sources"] + [source])
    else:
        data[name] = {"embedding": emb.tolist(), "n": 1, "sources": [source]}
    # Temporal y renombrado: un corte a mitad no corrompe las huellas ya registradas
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def match_speakers(labels: list[str], centroids: np.ndarray, voiceprints: dict[str, np.ndarray],
                   threshold: float) -> tuple[dict, dict]:
    """Asignación 1 a 1 voraz por similitud coseno descendente.

    Devuelve (identificados, matriz_de_similitud). Un centroide nulo (pyannote rellena con
    ceros cuando hay más etiquetas que clústeres) nunca se identifica.
    """
    if not voiceprints or centroids is None or len(labels) == 0:
        return {}, {}
    names = list(voiceprints)
    sim = _normalize(np.asarray(centroids, dtype=np.float64)) @ _normalize(
        np.stack([voiceprints[n] for n in names]).astype(np.float64)).T

    pairs = sorted(((sim[i, j], i, j) for i in range(len(labels)) for j in range(len(names))),
                   reverse=True)
    used_i, used_j, identified = set(), set(), {}
    for s, i, j in pairs:
        if s < threshold:
            break
        if i in used_i or j in used_j:
            continue
        identified[labels[i]] = {"name": names[j], "score": round(float(s), 3)}
        used_i.add(i)
        used_j.add(j)

    matrix = {labels[i]: {names[j]: round(float(sim[i, j]), 3) for j in range(len(names))}
              for i in range(len(labels))}
    return identified, matrix
