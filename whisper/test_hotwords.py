import tempfile
import unittest
from pathlib import Path

from hotwords import read_phrases, select


def tokens(text: str) -> int:
    return len(text.split())


class Hotwords(unittest.TestCase):
    def test_un_nombre_va_una_vez_sin_tramos_ni_rotaciones(self):
        frases = ["Quispe Mamani Rosa", "Quispe Mamani", "Rosa Quispe Mamani", "Rosa", "Puno"]
        self.assertEqual(select(frases, tokens, 100), ["Quispe Mamani Rosa", "Puno"])

    def test_no_se_repite_por_mayusculas(self):
        self.assertEqual(select(["demandada", "Demandada"], tokens, 100), ["demandada"])

    def test_respeta_el_tope_y_nunca_corta_una_frase(self):
        frases = ["uno dos tres", "cuatro cinco seis", "siete"]
        self.assertEqual(select(frases, tokens, 4), ["uno dos tres", "siete"])

    def test_tope_cero_la_apaga(self):
        self.assertEqual(select(["Puno"], tokens, 0), [])

    def test_lee_una_frase_por_linea(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "frases.txt"
            p.write_text("Puno\n\n  Rosa   Quispe \nPuno\n", encoding="utf-8")
            self.assertEqual(read_phrases(str(p)), ["Puno", "Rosa Quispe"])
        self.assertEqual(read_phrases(""), [])


if __name__ == "__main__":
    unittest.main()
