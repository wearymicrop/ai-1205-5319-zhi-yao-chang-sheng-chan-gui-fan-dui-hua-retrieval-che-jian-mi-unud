"""Unit tests for qa_turn_resolver subpackage (including  span alignment)."""

from __future__ import annotations

import unittest

from pharma_gmp_rag.qa_turn_resolver import QaTurnResolverService, TurnMemoryEntry


class TestQaTurnResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = QaTurnResolverService()

    def test_single_turn_entity_extraction(self) -> None:
        res = self.svc.resolve(
            session_id="S1",
            turn_idx=1,
            utterance="批次 LOT-20260615A 在设备 EQP-AC-04 触发偏差 DEV-9921，参考 SOP-STER-201。",
        )
        slots = {a.slot_name: a.value for a in res.anchors}
        self.assertEqual(slots["lot_id"], "LOT-20260615A")
        self.assertEqual(slots["equipment_id"], "EQP-AC-04")
        self.assertEqual(slots["deviation_id"], "DEV-9921")
        self.assertEqual(slots["sop_family"], "SOP-STER-201")

    def test_multiturn_anaphora_resolution(self) -> None:
        h1 = TurnMemoryEntry(
            turn_idx=1,
            utterance="批次 LOT-20260615A 在 EQP-AC-04 发生 DEV-9921 压差异常。",
        )
        res = self.svc.resolve(
            session_id="S1",
            turn_idx=2,
            utterance="该批次在同前设备处理上述偏差时，是否允许重启？",
            history=[h1],
        )
        self.assertIn("LOT-20260615A", res.rewritten_query)
        self.assertIn("EQP-AC-04", res.rewritten_query)
        self.assertIn("DEV-9921", res.rewritten_query)
        self.assertGreaterEqual(len(res.anaphora_replacements), 3)

    def test_unicode_fullwidth_and_combining_span_alignment(self) -> None:
        # NFKC normalization shrinks/changes codepoint length; raw slice must stay exact.
        raw = "🧪Ｆ０值１５．０分钟与cafe\u0301残留比对"
        spans = self.svc.inspect_spans(raw)
        self.assertTrue(spans)
        for sp in spans:
            self.assertTrue(sp["slice_matches_raw"])
            self.assertEqual(raw[sp["raw_start"] : sp["raw_end"]], sp["raw_text"])
        folded_tokens = [sp["folded_text"] for sp in spans]
        self.assertTrue(any("15.0" in tok or "f0" in tok for tok in folded_tokens))
        self.assertTrue(any("café" in unicodedata_norm(tok) for tok in folded_tokens))

    def test_tokenization_includes_tech_and_cjk_ngrams(self) -> None:
        tokens = self.svc.tokenize("湿热灭菌釜F0低于15.0分钟严禁重灭菌")
        self.assertIn("f0", tokens)
        self.assertIn("15.0", tokens)
        self.assertIn("灭菌", tokens)

    def test_empty_utterance_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.resolve(session_id="S1", turn_idx=1, utterance="   ")

    def test_to_dict_serialization_complete(self) -> None:
        res = self.svc.resolve("S2", 1, "LOT-20260101X 压差低于15Pa")
        payload = res.to_dict()
        self.assertEqual(payload["session_id"], "S2")
        self.assertEqual(payload["turn_idx"], 1)
        self.assertIsInstance(payload["spans"], list)
        self.assertIsInstance(payload["query_terms"], list)


def unicodedata_norm(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFC", text)


if __name__ == "__main__":
    unittest.main()
