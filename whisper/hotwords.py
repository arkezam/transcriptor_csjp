"""Elige qué nombres y términos de la audiencia se le dan a Whisper como pista (hotwords).

Whisper recibe la pista dentro del mismo espacio donde escribe: 448 tokens por tramo de audio. Una
lista larga le quita sitio a la transcripción, y faster-whisper corta lo que sobra a mitad de un
nombre. Por eso solo van frases enteras, sin repetir palabras y hasta un tope de tokens.
"""
import re
import sys
from collections.abc import Callable
from pathlib import Path


def read_phrases(path: str) -> list[str]:
    """Una frase por línea; sin vacías ni repetidas."""
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        sys.exit(f"{path}: no existe el archivo de frases.")
    return list(dict.fromkeys(" ".join(l.split()) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()))


def select(phrases: list[str], count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    """Frases que caben en max_tokens, en el orden recibido.

    El portal manda cada nombre completo y después sus tramos y rotaciones, que Canary necesita. A
    Whisper le basta el nombre completo: se salta la frase cuyas palabras ya están todas en la pista.
    """
    chosen: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        words = set(re.findall(r"\w+", phrase.lower()))
        if not words or words <= seen:
            continue
        if count_tokens(", ".join([*chosen, phrase])) > max_tokens:
            continue  # puede caber otra más corta
        chosen.append(phrase)
        seen |= words
    return chosen
