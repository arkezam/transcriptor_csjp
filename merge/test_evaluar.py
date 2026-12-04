import itertools
import random
import unittest

from evaluar import best_mapping, evaluate, hungarian, norm, parse_reference


def H(*pairs):
    """Palabras de una corrida: H(("hola", "SPEAKER_00"), ...) ya normalizadas."""
    return list(pairs)


class ParseTests(unittest.TestCase):
    def test_lines_continuation_and_empty_time(self):
        ref = parse_reference("[00:00:01] JUEZ: Buenos días.\ncontinúa aquí\n\n[] FISCAL: Sí, señoría.\n")
        self.assertEqual(ref, [("buenos", "JUEZ"), ("días", "JUEZ"), ("continúa", "JUEZ"), ("aquí", "JUEZ"),
                               ("sí", "FISCAL"), ("señoría", "FISCAL")])

    def test_missing_prefix_on_first_line(self):
        with self.assertRaises(ValueError):
            parse_reference("sin hablante\n")

    def test_norm(self):
        self.assertEqual(norm("¿Señoría,"), "señoría")
        self.assertEqual(norm("1.624.50"), "162450")
        self.assertEqual(norm("..."), "")


class EvaluateTests(unittest.TestCase):
    REF = [("buenos", "JUEZ"), ("días", "JUEZ"), ("sí", "FISCAL"), ("señoría", "FISCAL")]

    def test_labels_do_not_matter(self):
        hyp = H(("buenos", "SPEAKER_01"), ("días", "SPEAKER_01"), ("sí", "SPEAKER_00"), ("señoría", "SPEAKER_00"))
        r = evaluate(self.REF, hyp)
        self.assertEqual((r["error_pct"], r["cobertura_pct"]), (0.0, 100.0))
        self.assertEqual(r["por_hablante"]["JUEZ"]["emparejado"], "SPEAKER_01")

    def test_one_wrong_word(self):
        hyp = H(("buenos", "A"), ("días", "A"), ("sí", "A"), ("señoría", "B"))
        self.assertEqual(evaluate(self.REF, hyp)["error_pct"], 25.0)

    def test_two_people_merged_into_one(self):
        ref = [("a", "JUEZ")] * 3 + [("b", "FISCAL")]
        hyp = H(("a", "S0"), ("a", "S0"), ("a", "S0"), ("b", "S0"))
        r = evaluate(ref, hyp)
        self.assertEqual(r["error_pct"], 25.0)          # S0 solo puede emparejarse con uno: el juez
        self.assertIsNone(r["por_hablante"]["FISCAL"]["emparejado"])

    def test_one_person_split_in_two(self):
        ref = [("a", "JUEZ")] * 3 + [("b", "FISCAL")]
        hyp = H(("a", "S0"), ("a", "S0"), ("a", "S2"), ("b", "S1"))
        self.assertEqual(evaluate(ref, hyp)["error_pct"], 25.0)

    def test_unassigned_word_is_error(self):
        hyp = H(("buenos", "A"), ("días", None), ("sí", "B"), ("señoría", "B"))
        self.assertEqual(evaluate(self.REF, hyp)["error_pct"], 25.0)

    def test_different_text_only_matched_words_count(self):
        # otro ASR: "días" -> "dias", palabra extra "eh"
        hyp = H(("buenos", "A"), ("dias", "A"), ("eh", "A"), ("sí", "B"), ("señoría", "B"))
        r = evaluate(self.REF, hyp)
        self.assertEqual((r["comparadas"], r["cobertura_pct"], r["error_pct"]), (3, 75.0, 0.0))


class HungarianTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rnd = random.Random(7)
        for n in range(1, 6):
            for _ in range(30):
                cost = [[rnd.randint(0, 20) for _ in range(n)] for _ in range(n)]
                got = hungarian(cost)
                self.assertEqual(sorted(got), list(range(n)))
                best = min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
                self.assertEqual(sum(cost[i][got[i]] for i in range(n)), best)

    def test_rectangular_mapping(self):
        conf = {"JUEZ": {"S0": 90, "S1": 10}, "FISCAL": {"S0": 40, "S2": 5}}
        self.assertEqual(best_mapping(conf), {"JUEZ": "S0", "FISCAL": "S2"})


if __name__ == "__main__":
    unittest.main()
