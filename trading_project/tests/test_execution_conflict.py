import unittest
import pandas as pd

from trading_engine import opportunity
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

    def test_supportive_rejection_label_is_not_treated_as_conflict(self):
        trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.20,
            "location_score": 20.0,
            "rejection_label": "STRONG_BULLISH_REJECTION",
            "acceptance_long": 0.20,
            "sweep_reclaim": False,
            "struct_label": "WEAK_STRUCTURE",
        }
        conflicting_trade = dict(trade)
        conflicting_trade["rejection_label"] = "STRONG_BEARISH_REJECTION"

        support_pressure = self.planner._context_conflict_pressure(
            trade, self.df, 0, "LONG", 0.60, 0.55
        )
        conflict_pressure = self.planner._context_conflict_pressure(
            conflicting_trade, self.df, 0, "LONG", 0.60, 0.55
        )

        self.assertLess(support_pressure, conflict_pressure)

    def test_strong_rejection_and_acceptance_favors_stop_entry(self):
        trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.60,
            "location_score": 70.0,
            "rejection_label": "STRONG_BULLISH_REJECTION",
            "acceptance_long": 0.70,
            "sweep_reclaim": False,
            "struct_label": "UPTREND_HH_HL",
        }

        limit_score = self.planner._score_limit(trade, self.df, 0, 1.0, 0.45, 0.70)
        stop_score = self.planner._score_stop(trade, self.df, 0, 1.0, 0.45, 0.70)

        self.assertGreater(stop_score, limit_score)

    def test_supportive_confirmation_reduces_limit_bias_when_market_has_clear_acceptance(self):
        trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.70,
            "location_score": 75.0,
            "rejection_label": "STRONG_BULLISH_REJECTION",
            "acceptance_long": 0.70,
            "acceptance_short": 0.20,
            "sweep_reclaim": False,
            "struct_label": "UPTREND_HH_HL",
        }

        # Clear acceptance only warrants a market entry when immediate
        # continuation also beats the expected pullback.
        limit_score = self.planner._score_limit(trade, self.df, 0, 1.0, 0.50, 0.74)
        market_score = self.planner._score_market(trade, self.df, 0, 1.0, 0.50, 0.74)

        self.assertGreater(market_score, limit_score)

    def test_conflicting_context_uses_deeper_limit_pullback(self):
        neutral_trade = {
            "direction": "LONG",
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
            "sub_classifier": "COMPRESSION_SQUEEZE",
            "setup_tier": "B",
            "htf_slope": 0.50,
            "location_score": 80.0,
            "rejection_label": "",
            "acceptance_long": 0.70,
            "sweep_reclaim": False,
            "struct_label": "",
        }
        conflict_trade = dict(neutral_trade)
        conflict_trade.update({
            "htf_slope": 0.20,
            "location_score": 20.0,
            "rejection_label": "STRONG_BEARISH_REJECTION",
            "acceptance_long": 0.20,
            "struct_label": "WEAK_STRUCTURE",
        })

        neutral_plan = self.planner._compute_entry_spec(
            neutral_trade, "LONG", 100.0, 95.0, 110.0, 1.0, "LIMIT",
            self.df, 0, 0.60, 0.50
        )
        conflict_plan = self.planner._compute_entry_spec(
            conflict_trade, "LONG", 100.0, 95.0, 110.0, 1.0, "LIMIT",
            self.df, 0, 0.60, 0.50
        )

        self.assertLess(conflict_plan["primary_price"], neutral_plan["primary_price"])

    def test_tradeability_score_prefers_strong_structure(self):
        strong_detail = {
            "structure_long": 0.72,
            "structure_short": 0.14,
            "long_penalty": 0.96,
            "short_penalty": 0.36,
            "rejection_long": 0.78,
            "rejection_short": 0.12,
            "struct_label": "UPTREND_HH_HL",
        }
        weak_detail = {
            "structure_long": 0.18,
            "structure_short": 0.16,
            "long_penalty": 0.42,
            "short_penalty": 1.0,
            "rejection_long": 0.68,
            "rejection_short": 0.12,
            "struct_label": "WEAK_STRUCTURE",
        }

        strong_score = opportunity._tradeability_score(0.74, strong_detail, "LONG", 0.82)
        weak_score = opportunity._tradeability_score(0.74, weak_detail, "LONG", 0.82)

        self.assertGreater(strong_score, weak_score)


if __name__ == "__main__":
    unittest.main()
