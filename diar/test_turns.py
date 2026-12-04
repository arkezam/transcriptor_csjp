import unittest

from turns import build_result, exclusive, parse_segment, relabel


def T(spk, s, e):
    return {"speaker": spk, "start": s, "end": e}


class ParseSegmentTests(unittest.TestCase):
    def test_text_with_label(self):
        self.assertEqual(parse_segment("12.34, 15.6, speaker_2"), T("speaker_2", 12.34, 15.6))
        self.assertEqual(parse_segment("12.34 15.6 speaker_2"), T("speaker_2", 12.34, 15.6))

    def test_numeric_speaker(self):
        self.assertEqual(parse_segment("0.5, 1.5, 3"), T("speaker_3", 0.5, 1.5))
        self.assertEqual(parse_segment([0.5, 1.5, 3]), T("speaker_3", 0.5, 1.5))

    def test_garbage_rejected(self):
        with self.assertRaises(ValueError):
            parse_segment("speaker_0")


class RelabelTests(unittest.TestCase):
    def test_order_of_appearance_and_rounding(self):
        out = relabel([T("speaker_1", 5.0, 6.0), T("speaker_0", 0.12345, 1.0), T("speaker_1", 2.0, 3.0)])
        self.assertEqual([(t["speaker"], t["start"]) for t in out],
                         [("SPEAKER_00", 0.123), ("SPEAKER_01", 2.0), ("SPEAKER_01", 5.0)])

    def test_drops_empty_turns(self):
        self.assertEqual(relabel([T("a", 1.0, 1.0), T("a", 2.0, 1.5)]), [])


class ExclusiveTests(unittest.TestCase):
    def test_no_overlap_unchanged(self):
        turns = [T("A", 0, 2), T("B", 2, 4)]
        self.assertEqual(exclusive(turns), turns)

    def test_short_interjection_wins_overlap(self):
        # A habla 0-10; B dice "Sí" en 4-5 encima de A
        out = exclusive([T("A", 0, 10), T("B", 4, 5)])
        self.assertEqual([(t["speaker"], t["start"], t["end"]) for t in out],
                         [("A", 0, 4), ("B", 4, 5), ("A", 5, 10)])

    def test_partial_overlap_goes_to_shorter_turn(self):
        out = exclusive([T("A", 0, 6), T("B", 5, 7)])
        self.assertEqual([(t["speaker"], t["start"], t["end"]) for t in out],
                         [("A", 0, 5), ("B", 5, 7)])

    def test_gap_kept(self):
        out = exclusive([T("A", 0, 1), T("A", 3, 4)])
        self.assertEqual([(t["start"], t["end"]) for t in out], [(0, 1), (3, 4)])

    def test_contiguous_same_speaker_merged(self):
        out = exclusive([T("A", 0, 2), T("A", 2, 3)])
        self.assertEqual([(t["start"], t["end"]) for t in out], [(0, 3)])

    def test_empty(self):
        self.assertEqual(exclusive([]), [])


class ResultTests(unittest.TestCase):
    def test_schema_matches_merge(self):
        r = build_result([T("x", 0, 10), T("y", 4, 5)], pipeline="p", audio="a.wav", duration_s=10,
                         device="cpu", params={}, load_s=1, diarize_s=2, gpu_peak_gb=None)
        self.assertEqual(r["speakers"], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(r["talk_time_s"], {"SPEAKER_00": 9.0, "SPEAKER_01": 1.0})
        self.assertEqual(r["identified"], {})
        self.assertEqual(len(r["exclusive_turns"]), 3)


if __name__ == "__main__":
    unittest.main()
