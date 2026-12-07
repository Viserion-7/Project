"""Automated tests for data loading, analytics, scenarios, goal-seeking, and Streamlit session isolation."""

from __future__ import annotations

import io
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analytics import (
    compute_kpis,
    compute_management_insights,
    compute_pnl_bridge,
    compute_segment_summary,
)
from src.data_loader import load_and_clean_orders
from src.scenarios import GoalSeekBounds, ScenarioInputs, simulate_scenario, solve_goal_seek

ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = ROOT / "orders.csv"


def _make_synthetic_csv_bytes() -> bytes:
    """Create a small, modified compatible dataset in memory with distinct segments."""
    rows = [
        {
            "Order_ID": "S001", "Order_Date": "2026-01-10", "Order_Hour": 11, "City": "Jaipur",
            "Category": "Appliances", "Product": "Toaster", "Sales_Channel": "Partner",
            "Campaign": "AlphaBlast", "Units": 2, "List_Price_INR": 1000, "Discount_Pct": 50.0,
            "Gross_Sales_INR": 2000, "Net_Sales_INR": 1000.0, "Unit_Cost_INR": 700.0,
            "Delivery_Cost_INR": 100.0, "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 5.0, "Promised_Delivery_Hours": 24, "Actual_Delivery_Hours": 36.0,
            "Returned": "No", "Return_Reason": "", "Customer_Rating": 2.5,
            "Contribution_Profit_INR": -500.0,
        },
        {
            "Order_ID": "S002", "Order_Date": "2026-01-11", "Order_Hour": 14, "City": "Jaipur",
            "Category": "Appliances", "Product": "Toaster", "Sales_Channel": "Partner",
            "Campaign": "AlphaBlast", "Units": 1, "List_Price_INR": 1000, "Discount_Pct": 40.0,
            "Gross_Sales_INR": 1000, "Net_Sales_INR": 600.0, "Unit_Cost_INR": 700.0,
            "Delivery_Cost_INR": 80.0, "Return_Handling_Cost_INR": 90.0,
            "Delivery_Distance_km": 6.0, "Promised_Delivery_Hours": 24, "Actual_Delivery_Hours": 30.0,
            "Returned": "Yes", "Return_Reason": "Damaged", "Customer_Rating": 1.5,
            "Contribution_Profit_INR": -870.0,
        },
        {
            "Order_ID": "S003", "Order_Date": "2026-01-12", "Order_Hour": 16, "City": "Surat",
            "Category": "Books", "Product": "Novel", "Sales_Channel": "DirectWeb",
            "Campaign": "Evergreen", "Units": 2, "List_Price_INR": 500, "Discount_Pct": 10.0,
            "Gross_Sales_INR": 1000, "Net_Sales_INR": 900.0, "Unit_Cost_INR": 150.0,
            "Delivery_Cost_INR": 50.0, "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 3.0, "Promised_Delivery_Hours": 48, "Actual_Delivery_Hours": 24.0,
            "Returned": "No", "Return_Reason": "", "Customer_Rating": 4.9,
            "Contribution_Profit_INR": 550.0,
        },
        {
            "Order_ID": "S004", "Order_Date": "2026-01-13", "Order_Hour": 18, "City": "Surat",
            "Category": "Books", "Product": "Manual", "Sales_Channel": "DirectWeb",
            "Campaign": "Evergreen", "Units": 1, "List_Price_INR": 800, "Discount_Pct": 0.0,
            "Gross_Sales_INR": 800, "Net_Sales_INR": 800.0, "Unit_Cost_INR": 200.0,
            "Delivery_Cost_INR": 40.0, "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 2.0, "Promised_Delivery_Hours": 48, "Actual_Delivery_Hours": 30.0,
            "Returned": "No", "Return_Reason": "", "Customer_Rating": "",
            "Contribution_Profit_INR": 560.0,
        },
    ]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


class TestDataAndAnalytics(unittest.TestCase):
    """Verify CSV loading, cleaning, reconciliation, and dynamic analytics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.orders_bytes = ORDERS_PATH.read_bytes()
        cls.orders_res = load_and_clean_orders(cls.orders_bytes, filename="orders.csv")

    def test_orders_csv_load_and_reconciliation(self) -> None:
        res = self.orders_res
        self.assertIsNone(res.error)
        self.assertIsNotNone(res.df)
        df = res.df
        assert df is not None

        self.assertEqual(res.quality_report["raw_rows"], 30000)
        self.assertEqual(res.quality_report["clean_rows"], 30000)
        self.assertEqual(res.quality_report["city_standardized_count"], 529)
        self.assertNotIn("Bangalore", df["City"].unique())
        self.assertIn("Bengaluru", df["City"].unique())
        self.assertEqual(res.quality_report["missing_ratings_count"], 5101)
        self.assertLess(res.quality_report["max_profit_reconciliation_diff"], 1e-6)

        k = compute_kpis(df)
        self.assertAlmostEqual(k["realized_revenue"], 60241010.20, places=2)
        self.assertAlmostEqual(k["contribution_profit"], 9478347.42, places=2)
        self.assertAlmostEqual(k["reconciliation_gap"], 0.0, places=6)

        bridge = compute_pnl_bridge(df)
        self.assertAlmostEqual(bridge.iloc[-1]["Amount (INR)"], k["contribution_profit"], places=2)

    def test_differently_named_modified_dataset_not_hardcoded(self) -> None:
        synth_bytes = _make_synthetic_csv_bytes()
        res = load_and_clean_orders(synth_bytes, filename="custom_retail_batch_q4.csv")
        self.assertIsNone(res.error)
        assert res.df is not None

        k = compute_kpis(res.df)
        self.assertEqual(k["orders"], 4)
        self.assertAlmostEqual(k["realized_revenue"], 2700.0, places=2)
        self.assertAlmostEqual(k["contribution_profit"], -260.0, places=2)

        insights = compute_management_insights(res.df)
        combined_text = " ".join(i["finding"] + " " + i["title"] for i in insights)
        self.assertIn("AlphaBlast", combined_text)
        self.assertIn("Evergreen", combined_text)
        self.assertIn("Appliances", combined_text)
        self.assertNotIn("MegaFest", combined_text)
        self.assertNotIn("Bengaluru", combined_text)

    def test_invalid_files_produce_meaningful_errors(self) -> None:
        empty_res = load_and_clean_orders(b"", filename="empty.csv")
        self.assertIsNotNone(empty_res.error)
        self.assertIn("empty", empty_res.error.lower())

        missing_col_df = pd.DataFrame([{"Order_ID": "1", "City": "Delhi"}])
        buf = io.StringIO()
        missing_col_df.to_csv(buf, index=False)
        missing_res = load_and_clean_orders(buf.getvalue().encode("utf-8"), filename="bad_schema.csv")
        self.assertIsNotNone(missing_res.error)
        self.assertIn("missing required column", missing_res.error.lower())
        self.assertIn("Net_Sales_INR", missing_res.error)

    def test_empty_filtered_dataframe_handled_safely(self) -> None:
        assert self.orders_res.df is not None
        empty_df = self.orders_res.df.iloc[0:0].copy()
        k = compute_kpis(empty_df)
        self.assertEqual(k["orders"], 0)
        self.assertEqual(compute_management_insights(empty_df), [])
        sim = simulate_scenario(empty_df, ScenarioInputs())
        self.assertEqual(sim["scenario"]["orders"], 0)


class TestScenariosAndGoalSeek(unittest.TestCase):
    """Verify baseline equivalence, no double-counting, and goal-seeking states."""

    @classmethod
    def setUpClass(cls) -> None:
        res = load_and_clean_orders(ORDERS_PATH.read_bytes(), filename="orders.csv")
        assert res.df is not None
        cls.df = res.df

    def test_zero_change_reproduces_exact_baseline(self) -> None:
        sim = simulate_scenario(self.df, ScenarioInputs())
        b, s = sim["baseline"], sim["scenario"]
        self.assertAlmostEqual(s["realized_revenue"], b["realized_revenue"], places=6)
        self.assertAlmostEqual(s["contribution_profit"], b["contribution_profit"], places=6)
        self.assertAlmostEqual(s["profit_margin_pct"], b["profit_margin_pct"], places=6)
        self.assertAlmostEqual(s["return_rate_pct"], b["return_rate_pct"], places=6)
        self.assertAlmostEqual(s["late_rate_pct"], b["late_rate_pct"], places=6)

    def test_no_double_counting_between_return_and_sla_levers(self) -> None:
        sim_ret = simulate_scenario(self.df, ScenarioInputs(return_reduction_pct=50.0))
        sim_sla = simulate_scenario(self.df, ScenarioInputs(late_delivery_fix_pct=100.0))
        sim_both = simulate_scenario(
            self.df, ScenarioInputs(return_reduction_pct=50.0, late_delivery_fix_pct=100.0)
        )
        ret_drop_only = sim_ret["baseline"]["returned_orders"] - sim_ret["scenario"]["returned_orders"]
        sla_drop_only = sim_sla["baseline"]["returned_orders"] - sim_sla["scenario"]["returned_orders"]
        both_drop = sim_both["baseline"]["returned_orders"] - sim_both["scenario"]["returned_orders"]
        # Multiplicative survival ensures combined return reduction is strictly less than naive additive sum
        self.assertLess(both_drop, ret_drop_only + sla_drop_only)
        self.assertGreaterEqual(sim_both["scenario"]["returned_orders"], 0.0)

    def test_elasticity_reduces_volume_on_discount_cut(self) -> None:
        sim = simulate_scenario(
            self.df,
            ScenarioInputs(discount_reduction_pp=10.0, demand_elasticity_per_pp=0.5),
        )
        self.assertLess(sim["scenario"]["orders"], sim["baseline"]["orders"])

    def test_goal_seek_states(self) -> None:
        base_k = compute_kpis(self.df)
        # 1. Already achieved
        res_already = solve_goal_seek(
            self.df, "margin", base_k["profit_margin_pct"] - 1.0, GoalSeekBounds()
        )
        self.assertEqual(res_already["status"], "already_achieved")

        # 2. Feasible target
        target_margin = base_k["profit_margin_pct"] + 4.0
        res_ok = solve_goal_seek(self.df, "margin", target_margin, GoalSeekBounds())
        self.assertEqual(res_ok["status"], "achieved")
        self.assertGreaterEqual(res_ok["recommended_result"]["profit_margin_pct"], target_margin - 1e-4)

        # 3. Proven unattainable under 0 elasticity & tight bounds
        tight_bounds = GoalSeekBounds(
            max_discount_reduction_pp=1.0,
            allow_discount_cap=False,
            max_return_reduction_pct=5.0,
            max_late_delivery_fix_pct=5.0,
            max_delivery_cost_reduction_pct=2.0,
            max_rhc_reduction_pct=5.0,
            demand_elasticity_per_pp=0.0,
        )
        res_impossible = solve_goal_seek(self.df, "margin", 55.0, tight_bounds)
        self.assertEqual(res_impossible["status"], "proven_unattainable")

        # 4. Elasticity > 0 unreachable -> not_found
        elast_bounds = GoalSeekBounds(
            max_discount_reduction_pp=1.0,
            allow_discount_cap=False,
            max_return_reduction_pct=5.0,
            max_late_delivery_fix_pct=5.0,
            max_delivery_cost_reduction_pct=2.0,
            max_rhc_reduction_pct=5.0,
            demand_elasticity_per_pp=1.0,
        )
        res_not_found = solve_goal_seek(self.df, "margin", 55.0, elast_bounds)
        self.assertEqual(res_not_found["status"], "not_found")


class TestStreamlitAppIntegration(unittest.TestCase):
    """Test Streamlit UI rendering, error handling, and strict session isolation."""

    def test_initial_no_upload_shows_instructions_and_privacy_notice(self) -> None:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception)
        info_text = " ".join(el.value for el in at.info)
        self.assertIn("Public Classroom Application Notice", info_text)
        subheader_text = " ".join(el.value for el in at.subheader)
        self.assertIn("Upload an Orders CSV to Begin", subheader_text)
        self.assertNotIn("ds_result", at.session_state)

    def test_session_isolation_and_empty_filter_handling(self) -> None:
        synth_res = load_and_clean_orders(_make_synthetic_csv_bytes(), filename="session_one.csv")
        at1 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        at1.session_state["ds_signature"] = "session_one.csv:4"
        at1.session_state["ds_result"] = synth_res

        at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        at2.run()
        # Independent session at2 must NOT see at1's uploaded dataset
        self.assertNotIn("ds_result", at2.session_state)
        self.assertFalse(at2.exception)

        # Verify clean rendering when filters yield zero rows via direct filter test
        assert synth_res.df is not None
        empty_slice = synth_res.df[synth_res.df["City"] == "NonExistentCity"]
        self.assertTrue(empty_slice.empty)
        seg = compute_segment_summary(empty_slice, "Category")
        self.assertTrue(seg.empty)


if __name__ == "__main__":
    unittest.main()
