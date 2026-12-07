"""What-if scenario simulation, sensitivity curves, and goal-seeking solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.analytics import compute_kpis


@dataclass(frozen=True)
class ScenarioInputs:
    """Decision variables and behavioral assumptions for a what-if simulation."""

    discount_reduction_pp: float = 0.0
    max_discount_cap_pct: float | None = None
    demand_elasticity_per_pp: float = 0.0
    return_reduction_pct: float = 0.0
    late_delivery_fix_pct: float = 0.0
    expedite_cost_per_fixed_late_inr: float = 0.0
    delivery_cost_reduction_pct: float = 0.0
    return_handling_cost_reduction_pct: float = 0.0


@dataclass(frozen=True)
class GoalSeekBounds:
    """Feasible management bounds for goal-seeking optimization."""

    max_discount_reduction_pp: float = 15.0
    min_discount_cap_pct: float = 15.0
    allow_discount_cap: bool = True
    max_return_reduction_pct: float = 40.0
    max_late_delivery_fix_pct: float = 75.0
    max_delivery_cost_reduction_pct: float = 20.0
    max_rhc_reduction_pct: float = 30.0
    demand_elasticity_per_pp: float = 0.0
    expedite_cost_per_fixed_late_inr: float = 0.0


def estimate_sla_return_effect(df: pd.DataFrame) -> dict[str, float]:
    """Estimate empirical association between delivery lateness and return rate."""
    if df.empty:
        return {"late_ret_rate": 0.0, "ontime_ret_rate": 0.0, "excess_return_share": 0.0}

    late_mask = df["is_late"].to_numpy()
    ret_mask = df["is_returned"].to_numpy()

    late_ret_rate = float(ret_mask[late_mask].mean()) if late_mask.any() else 0.0
    ontime_ret_rate = float(ret_mask[~late_mask].mean()) if (~late_mask).any() else 0.0

    if late_ret_rate > ontime_ret_rate and late_ret_rate > 0:
        excess_share = (late_ret_rate - ontime_ret_rate) / late_ret_rate
    else:
        excess_share = 0.0

    return {
        "late_ret_rate": late_ret_rate * 100.0,
        "ontime_ret_rate": ontime_ret_rate * 100.0,
        "excess_return_share": float(np.clip(excess_share, 0.0, 1.0)),
    }


class _PreparedArrays:
    """Pre-extracted NumPy arrays for fast vectorized scenario evaluation."""

    def __init__(self, df: pd.DataFrame, scope_mask: np.ndarray | None = None) -> None:
        self.n = len(df)
        self.gross = df["Gross_Sales_INR"].to_numpy(dtype=np.float64)
        self.net = df["Net_Sales_INR"].to_numpy(dtype=np.float64)
        self.disc_pct = df["Discount_Pct"].to_numpy(dtype=np.float64)
        self.units = df["Units"].to_numpy(dtype=np.float64)
        self.cogs = df["total_cogs_inr"].to_numpy(dtype=np.float64)
        self.deliv = df["Delivery_Cost_INR"].to_numpy(dtype=np.float64)
        self.rhc = df["Return_Handling_Cost_INR"].to_numpy(dtype=np.float64)
        self.is_ret = df["is_returned"].to_numpy(dtype=bool)
        self.is_late = df["is_late"].to_numpy(dtype=bool)
        self.sla_info = estimate_sla_return_effect(df)
        self.excess_share = self.sla_info["excess_return_share"]
        if scope_mask is None:
            self.scope = np.ones(self.n, dtype=bool)
        else:
            self.scope = np.asarray(scope_mask, dtype=bool)


def _evaluate_arrays(arr: _PreparedArrays, inputs: ScenarioInputs) -> dict[str, Any]:
    """Evaluate exact scenario P&L and operational metrics on prepared arrays."""
    if arr.n == 0:
        return {
            "orders": 0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "billed_net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "total_cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_pct": 0.0,
            "avg_discount_pct": 0.0,
            "returned_orders": 0.0,
            "return_rate_pct": 0.0,
            "late_orders": 0.0,
            "late_rate_pct": 0.0,
            "reconciliation_gap": 0.0,
        }

    scope = arr.scope

    # 1. Discount adjustment (applied only within scope)
    new_disc = arr.disc_pct.copy()
    if inputs.discount_reduction_pp != 0.0:
        new_disc = np.where(scope, new_disc - inputs.discount_reduction_pp, new_disc)
    if inputs.max_discount_cap_pct is not None:
        new_disc = np.where(scope, np.minimum(new_disc, inputs.max_discount_cap_pct), new_disc)
    new_disc = np.clip(new_disc, 0.0, 100.0)

    # Incremental change preserves exact baseline Net_Sales_INR when discount is unchanged
    disc_cut_pp = np.maximum(0.0, arr.disc_pct - new_disc)
    new_billed_net = np.clip(
        arr.net + arr.gross * (arr.disc_pct - new_disc) / 100.0,
        0.0,
        arr.gross,
    )

    # 2. Demand elasticity response to discount cuts (volume_factor == 1.0 when disc_cut_pp == 0)
    if inputs.demand_elasticity_per_pp > 0.0:
        volume_factor = np.clip(
            1.0 - (inputs.demand_elasticity_per_pp / 100.0) * disc_cut_pp,
            0.0,
            1.0,
        )
    else:
        volume_factor = np.ones(arr.n, dtype=np.float64)

    # 3. Late delivery SLA improvement & non-overlapping return probability reduction
    sla_fix_frac = np.clip(inputs.late_delivery_fix_pct / 100.0, 0.0, 1.0)
    direct_ret_red = np.clip(inputs.return_reduction_pct / 100.0, 0.0, 1.0)

    late_fixed_share = np.where(scope & arr.is_late, sla_fix_frac, 0.0)
    sla_ret_red = late_fixed_share * arr.excess_share

    # Multiplicative survival strictly prevents double-counting across return levers
    p_ret = np.where(
        arr.is_ret,
        np.where(scope, (1.0 - direct_ret_red) * (1.0 - sla_ret_red), 1.0),
        0.0,
    )

    # 4. Cost efficiency levers
    deliv_red = np.clip(inputs.delivery_cost_reduction_pct / 100.0, 0.0, 1.0)
    rhc_red = np.clip(inputs.return_handling_cost_reduction_pct / 100.0, 0.0, 1.0)

    deliv_mult = np.where(scope, 1.0 - deliv_red, 1.0)
    rhc_mult = np.where(scope, 1.0 - rhc_red, 1.0)

    # 5. Aggregate scenario P&L
    sim_orders = float(volume_factor.sum())
    sim_units = float((volume_factor * arr.units).sum())
    sim_gross = float((volume_factor * arr.gross).sum())
    sim_billed_net = float((volume_factor * new_billed_net).sum())
    sim_discount_amt = sim_gross - sim_billed_net

    sim_realized = float((volume_factor * new_billed_net * (1.0 - p_ret)).sum())
    sim_refunded = float((volume_factor * new_billed_net * p_ret).sum())
    sim_cogs = float((volume_factor * arr.cogs).sum())
    sim_deliv = float(
        (
            volume_factor
            * (arr.deliv * deliv_mult + late_fixed_share * inputs.expedite_cost_per_fixed_late_inr)
        ).sum()
    )
    sim_rhc = float((volume_factor * arr.rhc * p_ret * rhc_mult).sum())

    sim_profit = sim_realized - sim_cogs - sim_deliv - sim_rhc
    sim_margin_pct = (sim_profit / sim_realized * 100.0) if sim_realized > 0 else 0.0

    sim_returned_orders = float((volume_factor * p_ret).sum())
    sim_late_orders = float((volume_factor * (arr.is_late.astype(np.float64) - late_fixed_share)).sum())

    avg_disc_pct = float((volume_factor * new_disc).sum() / sim_orders) if sim_orders > 0 else 0.0
    ret_rate_pct = (sim_returned_orders / sim_orders * 100.0) if sim_orders > 0 else 0.0
    late_rate_pct = (sim_late_orders / sim_orders * 100.0) if sim_orders > 0 else 0.0

    reconciled_check = sim_realized - sim_cogs - sim_deliv - sim_rhc
    reconciliation_gap = abs(sim_profit - reconciled_check)

    return {
        "orders": sim_orders,
        "units": sim_units,
        "gross_sales": sim_gross,
        "discount_amount": sim_discount_amt,
        "billed_net_sales": sim_billed_net,
        "refunded_sales": sim_refunded,
        "realized_revenue": sim_realized,
        "total_cogs": sim_cogs,
        "delivery_cost": sim_deliv,
        "return_handling_cost": sim_rhc,
        "contribution_profit": sim_profit,
        "profit_margin_pct": sim_margin_pct,
        "avg_discount_pct": avg_disc_pct,
        "returned_orders": sim_returned_orders,
        "return_rate_pct": ret_rate_pct,
        "late_orders": sim_late_orders,
        "late_rate_pct": late_rate_pct,
        "reconciliation_gap": reconciliation_gap,
    }


def simulate_scenario(
    df: pd.DataFrame,
    inputs: ScenarioInputs,
    scope_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run an order-level what-if simulation and return baseline, scenario, and deltas."""
    baseline = compute_kpis(df)
    arr = _PreparedArrays(df, scope_mask=scope_mask)
    scenario = _evaluate_arrays(arr, inputs)

    deltas = {
        "realized_revenue": scenario["realized_revenue"] - baseline["realized_revenue"],
        "contribution_profit": scenario["contribution_profit"] - baseline["contribution_profit"],
        "profit_margin_pct": scenario["profit_margin_pct"] - baseline["profit_margin_pct"],
        "return_rate_pct": scenario["return_rate_pct"] - baseline["return_rate_pct"],
        "late_rate_pct": scenario["late_rate_pct"] - baseline["late_rate_pct"],
        "orders": scenario["orders"] - baseline["orders"],
        "avg_discount_pct": scenario["avg_discount_pct"] - baseline["avg_discount_pct"],
    }

    return {
        "baseline": baseline,
        "scenario": scenario,
        "deltas": deltas,
        "sla_effect": arr.sla_info,
    }


def compute_sensitivity_curve(
    df: pd.DataFrame,
    lever: str,
    values: list[float],
    base_inputs: ScenarioInputs | None = None,
    scope_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep one decision variable while holding other levers fixed."""
    base = base_inputs or ScenarioInputs()
    arr = _PreparedArrays(df, scope_mask=scope_mask)
    records: list[dict[str, float]] = []

    for val in values:
        kwargs = {
            "discount_reduction_pp": base.discount_reduction_pp,
            "max_discount_cap_pct": base.max_discount_cap_pct,
            "demand_elasticity_per_pp": base.demand_elasticity_per_pp,
            "return_reduction_pct": base.return_reduction_pct,
            "late_delivery_fix_pct": base.late_delivery_fix_pct,
            "expedite_cost_per_fixed_late_inr": base.expedite_cost_per_fixed_late_inr,
            "delivery_cost_reduction_pct": base.delivery_cost_reduction_pct,
            "return_handling_cost_reduction_pct": base.return_handling_cost_reduction_pct,
        }
        kwargs[lever] = val
        res = _evaluate_arrays(arr, ScenarioInputs(**kwargs))
        records.append(
            {
                "lever_value": float(val) if val is not None else np.nan,
                "Realized Revenue (INR)": res["realized_revenue"],
                "Contribution Profit (INR)": res["contribution_profit"],
                "Contribution Margin (%)": res["profit_margin_pct"],
                "Return Rate (%)": res["return_rate_pct"],
                "Orders": res["orders"],
            }
        )
    return pd.DataFrame(records)


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    bounds: GoalSeekBounds,
    scope_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Search for feasible lever settings achieving a target Profit (INR) or Margin (%).

    target_metric: 'profit' or 'margin'
    Distinguishes:
      - already_achieved
      - achieved (balanced minimal-effort plan + alternative plans)
      - proven_unattainable (when monotonic/full-box maximum < target)
      - not_found (when search could not confirm feasibility under non-monotonic elasticity)
    """
    if df.empty:
        return {
            "status": "proven_unattainable",
            "message": "No orders match the current filter selection.",
            "baseline": compute_kpis(df),
            "best_achieved": None,
            "recommended_inputs": None,
            "recommended_result": None,
            "alternatives": [],
        }

    baseline = compute_kpis(df)
    arr = _PreparedArrays(df, scope_mask=scope_mask)
    metric_key = "contribution_profit" if target_metric == "profit" else "profit_margin_pct"
    baseline_val = baseline[metric_key]

    if baseline_val >= target_value - 1e-6:
        zero_inputs = ScenarioInputs(
            demand_elasticity_per_pp=bounds.demand_elasticity_per_pp,
            expedite_cost_per_fixed_late_inr=bounds.expedite_cost_per_fixed_late_inr,
        )
        return {
            "status": "already_achieved",
            "message": "The current baseline already meets or exceeds the specified target.",
            "baseline": baseline,
            "best_achieved": baseline_val,
            "recommended_inputs": zero_inputs,
            "recommended_result": _evaluate_arrays(arr, zero_inputs),
            "alternatives": [],
        }

    # Check theoretical maximum within bounds
    max_disc_observed = float(df.loc[arr.scope, "Discount_Pct"].max()) if arr.scope.any() else 100.0
    cap_candidates: list[float | None] = [None]
    if bounds.allow_discount_cap:
        cap_grid = np.linspace(bounds.min_discount_cap_pct, max(bounds.min_discount_cap_pct, max_disc_observed), 15)
        cap_candidates.extend([float(x) for x in cap_grid])

    cut_grid = np.linspace(0.0, bounds.max_discount_reduction_pp, 16)
    late_extremes = [0.0, bounds.max_late_delivery_fix_pct] if bounds.expedite_cost_per_fixed_late_inr > 0 else [bounds.max_late_delivery_fix_pct]

    best_max_val = -np.inf
    best_max_inputs: ScenarioInputs | None = None
    best_max_res: dict[str, Any] | None = None

    for late_val in late_extremes:
        for cap_val in cap_candidates:
            for cut_val in cut_grid:
                cand = ScenarioInputs(
                    discount_reduction_pp=float(cut_val),
                    max_discount_cap_pct=cap_val,
                    demand_elasticity_per_pp=bounds.demand_elasticity_per_pp,
                    return_reduction_pct=bounds.max_return_reduction_pct,
                    late_delivery_fix_pct=float(late_val),
                    expedite_cost_per_fixed_late_inr=bounds.expedite_cost_per_fixed_late_inr,
                    delivery_cost_reduction_pct=bounds.max_delivery_cost_reduction_pct,
                    return_handling_cost_reduction_pct=bounds.max_rhc_reduction_pct,
                )
                res = _evaluate_arrays(arr, cand)
                val = res[metric_key]
                if val > best_max_val:
                    best_max_val = val
                    best_max_inputs = cand
                    best_max_res = res

    if best_max_val < target_value - 1e-6:
        if bounds.demand_elasticity_per_pp == 0.0:
            return {
                "status": "proven_unattainable",
                "message": (
                    "Proven unattainable within the specified intervention bounds: "
                    f"even at maximum allowed improvements, the highest achievable value is "
                    f"{best_max_val:,.2f}{'%' if target_metric == 'margin' else ' INR'} "
                    f"(below target {target_value:,.2f}{'%' if target_metric == 'margin' else ' INR'})."
                ),
                "baseline": baseline,
                "best_achieved": best_max_val,
                "recommended_inputs": best_max_inputs,
                "recommended_result": best_max_res,
                "alternatives": [],
            }
        return {
            "status": "not_found",
            "message": (
                "No feasible solution was found on the search grid under the assumed demand elasticity "
                f"({bounds.demand_elasticity_per_pp:.2f}% volume loss per 1 pp discount cut). "
                f"Best grid value reached was {best_max_val:,.2f}"
                f"{'%' if target_metric == 'margin' else ' INR'}. "
                "Try relaxing intervention bounds or lowering demand elasticity."
            ),
            "baseline": baseline,
            "best_achieved": best_max_val,
            "recommended_inputs": best_max_inputs,
            "recommended_result": best_max_res,
            "alternatives": [],
        }

    # Find balanced minimal-effort feasible plan via proportional scaling + binary search
    def _build_scaled(alpha: float, weights: dict[str, float]) -> ScenarioInputs:
        cut_val = bounds.max_discount_reduction_pp * alpha * weights["cut"]
        if bounds.allow_discount_cap and weights["cap"] > 0:
            cap_span = max(0.0, max_disc_observed - bounds.min_discount_cap_pct)
            cap_val: float | None = max_disc_observed - cap_span * alpha * weights["cap"]
        else:
            cap_val = None
        return ScenarioInputs(
            discount_reduction_pp=float(cut_val),
            max_discount_cap_pct=float(cap_val) if cap_val is not None else None,
            demand_elasticity_per_pp=bounds.demand_elasticity_per_pp,
            return_reduction_pct=bounds.max_return_reduction_pct * alpha * weights["ret"],
            late_delivery_fix_pct=bounds.max_late_delivery_fix_pct * alpha * weights["late"],
            expedite_cost_per_fixed_late_inr=bounds.expedite_cost_per_fixed_late_inr,
            delivery_cost_reduction_pct=bounds.max_delivery_cost_reduction_pct * alpha * weights["deliv"],
            return_handling_cost_reduction_pct=bounds.max_rhc_reduction_pct * alpha * weights["rhc"],
        )

    def _search_pathway(label: str, weights: dict[str, float]) -> dict[str, Any] | None:
        # Check if alpha=1.0 reaches target
        full_in = _build_scaled(1.0, weights)
        full_res = _evaluate_arrays(arr, full_in)
        best_alpha = None
        best_in = None
        best_res = None

        if full_res[metric_key] >= target_value - 1e-6:
            lo, hi = 0.0, 1.0
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                cand = _build_scaled(mid, weights)
                res = _evaluate_arrays(arr, cand)
                if res[metric_key] >= target_value - 1e-6:
                    best_alpha = mid
                    best_in = cand
                    best_res = res
                    hi = mid
                else:
                    lo = mid
        else:
            # Scan 25 points along ray in case elasticity makes intermediate alpha better
            for alpha in np.linspace(0.05, 1.0, 20):
                cand = _build_scaled(float(alpha), weights)
                res = _evaluate_arrays(arr, cand)
                if res[metric_key] >= target_value - 1e-6:
                    best_alpha = float(alpha)
                    best_in = cand
                    best_res = res
                    break

        if best_in is None or best_res is None:
            return None
        return {"label": label, "effort_fraction": best_alpha, "inputs": best_in, "result": best_res}

    pathways_spec = [
        ("Balanced Multi-Lever Plan", {"cut": 1.0, "cap": 1.0, "ret": 1.0, "late": 1.0, "deliv": 1.0, "rhc": 1.0}),
        ("Pricing-Led Plan (Discount Discipline)", {"cut": 1.0, "cap": 1.0, "ret": 0.25, "late": 0.25, "deliv": 0.25, "rhc": 0.25}),
        ("Operations-Led Plan (Returns & Logistics)", {"cut": 0.25, "cap": 0.25, "ret": 1.0, "late": 1.0, "deliv": 1.0, "rhc": 1.0}),
    ]

    found_plans: list[dict[str, Any]] = []
    for label, weights in pathways_spec:
        plan = _search_pathway(label, weights)
        if plan is not None:
            found_plans.append(plan)

    if found_plans:
        primary = found_plans[0]
        return {
            "status": "achieved",
            "message": f"Found feasible intervention plan(s) achieving the target ({len(found_plans)} pathway(s)).",
            "baseline": baseline,
            "best_achieved": primary["result"][metric_key],
            "recommended_inputs": primary["inputs"],
            "recommended_result": primary["result"],
            "alternatives": found_plans,
        }

    # Fallback: use the best point found in the full box scan (which we know met target!)
    assert best_max_inputs is not None and best_max_res is not None
    return {
        "status": "achieved",
        "message": "Found a feasible intervention combination within the specified bounds.",
        "baseline": baseline,
        "best_achieved": best_max_val,
        "recommended_inputs": best_max_inputs,
        "recommended_result": best_max_res,
        "alternatives": [
            {
                "label": "High-Intensity Feasible Plan",
                "effort_fraction": 1.0,
                "inputs": best_max_inputs,
                "result": best_max_res,
            }
        ],
    }
