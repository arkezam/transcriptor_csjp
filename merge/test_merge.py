import unittest

from merge import NEAREST, NEIGHBOR, OVERLAP, SMOOTHED, assign_words, hhmmss, merge


def W(word, s, e):
    return {"word": word, "start": s, "end": e}


def T(spk, s, e):
    return {"speaker": spk, "start": s, "end": e}


class AssignTests(unittest.TestCase):
    def test_overlap_majority(self):
        turns = [T("A", 0, 2.0), T("B", 2.0, 4.0)]
        # palabra 1.8-2.4: 0.2 s con A, 0.4 s con B -> B
        out = assign_words([W("x", 1.8, 2.4)], turns, max_gap=1.0)
        self.assertEqual((out[0]["speaker"], out[0]["how"]), ("B", OVERLAP))

    def test_gap_goes_to_nearest(self):
        turns = [T("A", 0, 2.0), T("B", 3.0, 4.0)]
        out = assign_words([W("x", 2.1, 2.3), W("y", 2.8, 2.9)], turns, max_gap=1.0)
        self.assertEqual([(w["speaker"], w["how"]) for w in out], [("A", NEAREST), ("B", NEAREST)])

    def test_far_word_unassigned(self):
        out = assign_words([W("x", 10, 10.5)], [T("A", 0, 2.0)], max_gap=1.0)
        self.assertIsNone(out[0]["speaker"])

    def test_zero_length_word(self):
        out = assign_words([W("x", 1.0, 1.0)], [T("A", 0, 2.0)], max_gap=1.0)
        self.assertEqual(out[0]["speaker"], "A")

    def test_before_first_and_after_last_turn(self):
        turns = [T("A", 5.0, 6.0), T("B", 6.0, 7.0)]
        out = assign_words([W("x", 4.5, 4.8), W("y", 7.2, 7.5)], turns, max_gap=1.0)
        self.assertEqual([w["speaker"] for w in out], ["A", "B"])

    def test_unsorted_turns(self):
        turns = [T("B", 2.0, 4.0), T("A", 0, 2.0)]
        out = assign_words([W("x", 0.5, 0.9), W("y", 3.0, 3.2)], turns, max_gap=1.0)
        self.assertEqual([w["speaker"] for w in out], ["A", "B"])


class MergeTests(unittest.TestCase):
    def diar(self, turns, identified=None):
        return {"exclusive_turns": turns, "identified": identified or {}, "talk_time_s": {}}

    def test_utterances_and_names(self):
        asr = {"words": [W("Buenos", 0.1, 0.4), W("días.", 0.4, 0.8),
                         W("Se", 1.5, 1.6), W("está", 1.6, 1.8), W("grabando.", 1.8, 2.3)]}
        diar = self.diar([T("SPEAKER_01", 0, 1.0), T("SPEAKER_00", 1.4, 2.5)],
                         identified={"SPEAKER_00": {"name": "relator", "score": 0.8}})
        res = merge(asr, diar)
        self.assertEqual([(u["speaker"], u["text"]) for u in res["utterances"]],
                         [("HABLANTE_01", "Buenos días."), ("RELATOR", "Se está grabando.")])
        self.assertEqual(res["qa"]["por_solape_pct"], 100.0)

    def test_neighbor_fill_marked(self):
        # "eh" cae lejos de todo tramo: hereda del vecino más cercano en tiempo
        asr = {"words": [W("uno", 0.0, 0.5), W("eh", 3.0, 3.2), W("dos", 6.0, 6.5)]}
        res = merge(asr, self.diar([T("A", 0, 1.0), T("B", 5.9, 7.0)]), max_gap=1.0, max_pause=10)
        hows = {w["word"]: (w["speaker"], w["how"]) for w in res["words"]}
        self.assertEqual(hows["eh"], ("A", NEIGHBOR))

    def test_smoothing_only_without_evidence(self):
        words = [W("a1", 0, 0.3), W("a2", 0.3, 0.6), W("isla", 1.25, 1.4), W("a3", 2.6, 2.9)]
        # "isla" cae en un hueco a 0.05 s de un tramo de B -> NEAREST; rodeada de A -> suavizada
        turns = [T("A", 0, 1.0), T("B", 1.45, 1.6), T("A", 2.5, 3.0)]
        res = merge({"words": words}, self.diar(turns), max_gap=1.0)
        isla = next(w for w in res["words"] if w["word"] == "isla")
        self.assertEqual((isla["speaker"], isla["how"]), ("A", SMOOTHED))

    def test_real_interjection_kept(self):
        # "Sí." solapa con un tramo real de B: no se suaviza
        words = [W("¿Conforme?", 0, 0.6), W("Sí.", 0.8, 1.0), W("Bien.", 1.3, 1.6)]
        turns = [T("A", 0, 0.7), T("B", 0.75, 1.05), T("A", 1.2, 2.0)]
        res = merge({"words": words}, self.diar(turns))
        self.assertEqual([u["text"] for u in res["utterances"]], ["¿Conforme?", "Sí.", "Bien."])

    def test_long_pause_splits_same_speaker(self):
        words = [W("antes", 0, 0.5), W("después", 20, 20.5)]
        res = merge({"words": words}, self.diar([T("A", 0, 21)]), max_pause=5.0)
        self.assertEqual(len(res["utterances"]), 2)

    def test_no_diarization(self):
        res = merge({"words": [W("hola", 0, 0.5)]}, self.diar([]))
        self.assertEqual(res["utterances"][0]["speaker"], "DESCONOCIDO")

    def test_word_confidence_kept_when_present(self):
        words = [dict(W("hola", 0, 0.5), prob=0.42), W("mundo", 0.5, 1.0)]
        res = merge({"words": words}, self.diar([T("A", 0, 1)]))
        self.assertEqual(res["words"][0]["prob"], 0.42)
        self.assertNotIn("prob", res["words"][1])

    def test_hhmmss(self):
        self.assertEqual(hhmmss(3725.4), "01:02:05")


if __name__ == "__main__":
    unittest.main()
