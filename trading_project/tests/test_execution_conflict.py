import unittest
import pandas as pd

from trading_engine.execution import ExecutionPlanner


class ExecutionConflictTest(unittest.TestCase):
    def setUp(self):
        self.planner = ExecutionPlanner()
        self.df = pd.DataFrame({"close": [100.0], "atr": [1.0]}, index=[0])

    def test_contradictory_context_reduces_aggressive_execution(self):
        neutral_trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.5,
            "location_score": 80.0,
            "rejection_label": "",
            "acceptance_long": 0.70,
            "sweep_reclaim": False,
            "struct_label": "",
        }
        conflict_trade = dict(neutral_trade)
        conflict_trade.update({
            "htf_slope": 0.20,
            "location_score": 25.0,
            "rejection_label": "STRONG_BEARISH_REJECTION",
            "acceptance_long": 0.20,
        })

        neutral_market = self.planner._score_market(neutral_trade, self.df, 0, 1.0, 0.60, 0.55)
        conflict_market = self.planner._score_market(conflict_trade, self.df, 0, 1.0, 0.60, 0.55)

        self.assertLess(conflict_market, neutral_market)

    def test_contradictory_context_favors_patient_limit_entry(self):
        neutral_trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.5,
            "location_score": 80.0,
            "rejection_label": "",
            "acceptance_long": 0.70,
            "sweep_reclaim": False,
            "struct_label": "",
        }
        conflict_trade = dict(neutral_trade)
        conflict_trade.update({
            "htf_slope": 0.20,
            "location_score": 25.0,
            "rejection_label": "STRONG_BEARISH_REJECTION",
            "acceptance_long": 0.20,
        })

        neutral_limit = self.planner._score_limit(neutral_trade, self.df, 0, 1.0, 0.60, 0.50)
        conflict_limit = self.planner._score_limit(conflict_trade, self.df, 0, 1.0, 0.60, 0.50)

        self.assertGreater(conflict_limit, neutral_limit)

    def test_contradictory_context_reduces_aggressive_entry_on_weaker_location(self):
        trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "BALANCED_ROTATION",
            "setup_tier": "A",
            "htf_slope": 0.20,
            "location_score": 25.0,
            "rejection_label": "STRONG_BEARISH_REJECTION",
            "acceptance_long": 0.20,
            "sweep_reclaim": False,
            "struct_label": "WEAK_STRUCTURE",
        }

        limit_score = self.planner._score_limit(trade, self.df, 0, 1.0, 0.60, 0.55)
        market_score = self.planner._score_market(trade, self.df, 0, 1.0, 0.60, 0.55)

        self.assertGreater(limit_score, market_score)

    def test_contradictory_context_prefers_patient_limit_even_with_modest_retracement_prob(self):
        trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "BALANCED_ROTATION",
            "setup_tier": "A",
            "htf_slope": 0.20,
            "location_score": 20.0,
            "rejection_label": "STRONG_BEARISH_REJECTION",
            "acceptance_long": 0.20,
            "sweep_reclaim": False,
            "struct_label": "WEAK_STRUCTURE",
        }

        limit_score = self.planner._score_limit(trade, self.df, 0, 1.0, 0.45, 0.65)
        market_score = self.planner._score_market(trade, self.df, 0, 1.0, 0.45, 0.65)
        stop_score = self.planner._score_stop(trade, self.df, 0, 1.0, 0.45, 0.65)

        self.assertGreater(limit_score, market_score)
        self.assertGreater(limit_score, stop_score)


if __name__ == "__main__":
    unittest.main()
