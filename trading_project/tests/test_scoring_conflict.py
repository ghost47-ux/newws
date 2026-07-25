import unittest
import pandas as pd

from trading_engine.scoring import DynamicOpportunityScorer


class ScoringConflictTest(unittest.TestCase):
    def test_strong_htf_conflict_flips_to_counter_direction_when_structure_is_weak(self):
        df = pd.DataFrame({"close": [100.0], "atr": [1.0]})
        scorer = DynamicOpportunityScorer(
            df,
            sub_classifier="BALANCED_ROTATION",
            htf_slope_pct=0.20,
            main_regime="RANGING",
        )

        scorer.behavior.score = lambda df, i: {
            "rejection_long": 0.72,
            "rejection_short": 0.18,
            "acceptance_long": 0.72,
            "acceptance_short": 0.18,
            "momentum_long": 0.68,
            "momentum_short": 0.28,
            "exhaustion_long": 0.25,
            "exhaustion_short": 0.55,
            "compression_long": 0.30,
            "compression_short": 0.70,
            "expansion_long": 0.30,
            "expansion_short": 0.60,
            "timing_score": 0.55,
            "rejection_label": "",
            "acceptance_label": "",
            "momentum_label": "",
            "exhaustion_label": "",
            "compression_label": "",
            "expansion_label": "",
        }
        scorer.liquidity.score_bar = lambda df, i: {
            "liq_long": 0.35,
            "liq_short": 0.35,
            "sweep_reclaim": False,
            "sweep_type": "NONE",
        }
        scorer.structure.score_bar = lambda df, i: {
            "struct_long": 0.20,
            "struct_short": 0.18,
            "loc_resist": 0.20,
            "loc_support": 0.18,
            "fvg_long": 0.22,
            "fvg_short": 0.22,
            "struct_label": "WEAK_STRUCTURE",
        }

        long_score, short_score, detail = scorer._score_bar(0)

        self.assertGreater(short_score, long_score)

    def test_strong_rejection_with_poor_acceptance_and_weak_structure_fades_current_side(self):
        df = pd.DataFrame({
            "close": [100.0],
            "atr": [1.0],
            "price_pos_50": [0.78],
            "price_pos_20": [0.84],
        })
        scorer = DynamicOpportunityScorer(
            df,
            sub_classifier="BALANCED_ROTATION",
            htf_slope_pct=0.80,
            main_regime="RANGING",
        )

        scorer.behavior.score = lambda df, i: {
            "rejection_long": 0.78,
            "rejection_short": 0.20,
            "acceptance_long": 0.30,
            "acceptance_short": 0.18,
            "momentum_long": 0.62,
            "momentum_short": 0.28,
            "exhaustion_long": 0.25,
            "exhaustion_short": 0.55,
            "compression_long": 0.30,
            "compression_short": 0.70,
            "expansion_long": 0.30,
            "expansion_short": 0.60,
            "timing_score": 0.55,
            "rejection_label": "STRONG_BULLISH_REJECTION",
            "acceptance_label": "",
            "momentum_label": "",
            "exhaustion_label": "",
            "compression_label": "",
            "expansion_label": "",
        }
        scorer.liquidity.score_bar = lambda df, i: {
            "liq_long": 0.35,
            "liq_short": 0.35,
            "sweep_reclaim": False,
            "sweep_type": "NONE",
        }
        scorer.structure.score_bar = lambda df, i: {
            "struct_long": 0.24,
            "struct_short": 0.22,
            "loc_resist": 0.20,
            "loc_support": 0.20,
            "fvg_long": 0.22,
            "fvg_short": 0.22,
            "struct_label": "WEAK_STRUCTURE",
        }

        long_score, short_score, detail = scorer._score_bar(0)

        self.assertGreater(short_score, long_score)

    def test_range_extreme_rejection_fades_current_side_even_without_weak_structure(self):
        df = pd.DataFrame({
            "close": [100.0],
            "atr": [1.0],
            "price_pos_50": [0.82],
            "price_pos_20": [0.90],
        })
        scorer = DynamicOpportunityScorer(
            df,
            sub_classifier="BALANCED_ROTATION",
            htf_slope_pct=0.20,
            main_regime="RANGING",
        )

        scorer.behavior.score = lambda df, i: {
            "rejection_long": 0.80,
            "rejection_short": 0.20,
            "acceptance_long": 0.72,
            "acceptance_short": 0.18,
            "momentum_long": 0.70,
            "momentum_short": 0.30,
            "exhaustion_long": 0.25,
            "exhaustion_short": 0.55,
            "compression_long": 0.30,
            "compression_short": 0.70,
            "expansion_long": 0.30,
            "expansion_short": 0.60,
            "timing_score": 0.55,
            "rejection_label": "STRONG_BULLISH_REJECTION",
            "acceptance_label": "",
            "momentum_label": "",
            "exhaustion_label": "",
            "compression_label": "",
            "expansion_label": "",
        }
        scorer.liquidity.score_bar = lambda df, i: {
            "liq_long": 0.35,
            "liq_short": 0.35,
            "sweep_reclaim": False,
            "sweep_type": "NONE",
        }
        scorer.structure.score_bar = lambda df, i: {
            "struct_long": 0.55,
            "struct_short": 0.50,
            "loc_resist": 0.44,
            "loc_support": 0.44,
            "fvg_long": 0.22,
            "fvg_short": 0.22,
            "struct_label": "BALANCED_STRUCTURE",
        }

        long_score, short_score, detail = scorer._score_bar(0)

        self.assertGreater(short_score, long_score)


if __name__ == "__main__":
    unittest.main()
