import unittest

from trading_engine.opportunity import _select_best_trade_candidate


class OpportunitySelectionTest(unittest.TestCase):
    def test_prefers_more_tradeable_candidate_over_raw_score_leader(self):
        candidates = [
            (0.90, "LONG", 10, {"structure_long": 0.15, "long_penalty": 0.40, "rejection_long": 0.20, "short_penalty": 1.0, "struct_label": "WEAK_STRUCTURE"}),
            (0.72, "SHORT", 12, {"structure_short": 0.70, "short_penalty": 0.90, "rejection_short": 0.80, "long_penalty": 0.85, "struct_label": "UPTREND_HH_HL"}),
        ]

        best = _select_best_trade_candidate(candidates, 0.50)

        self.assertEqual(best[2], 12)
        self.assertEqual(best[1], "SHORT")


if __name__ == "__main__":
    unittest.main()
