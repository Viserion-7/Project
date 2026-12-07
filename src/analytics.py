"""Descriptive and diagnostic analytics computed dynamically from cleaned orders."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core financial and operational KPIs with exact P&L reconciliation."""
    if df.empty:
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
            "billed_margin_pct": 0.0,
            "gross_margin_pct": 0.0,
            "avg_discount_pct": 0.0,
            "weighted_discount_pct": 0.0,
            "returned_orders": 0,
            "return_rate_pct": 0.0,
            "late_orders": 0,
            "late_rate_pct": 0.0,
            "avg_delay_when_late_hrs": 0.0,
            "avg_rating": np.nan,
            "rating_coverage_pct": 0.0,
            "loss_orders": 0,
            "loss_order_pct": 0.0,
            "reconciliation_gap": 0.0,
        }

    orders = int(len(df))
    units = float(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    billed_net_sales = float(df["Net_Sales_INR"].sum())
    discount_amount = float(df["discount_amount_inr"].sum())
    refunded_sales = float(df["refunded_sales_inr"].sum())
    realized_revenue = float(df["realized_revenue_inr"].sum())
    total_cogs = float(df["total_cogs_inr"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["reconciled_profit_inr"].sum())

    profit_margin_pct = (contribution_profit / realized_revenue * 100.0) if realized_revenue > 0 else 0.0
    billed_margin_pct = (contribution_profit / billed_net_sales * 100.0) if billed_net_sales > 0 else 0.0
    gross_margin_pct = (contribution_profit / gross_sales * 100.0) if gross_sales > 0 else 0.0
    avg_discount_pct = float(df["Discount_Pct"].mean())
    weighted_discount_pct = (discount_amount / gross_sales * 100.0) if gross_sales > 0 else 0.0

    returned_orders = int(df["is_returned"].sum())
    return_rate_pct = returned_orders / orders * 100.0

    late_orders = int(df["is_late"].sum())
    late_rate_pct = late_orders / orders * 100.0
    avg_delay_when_late_hrs = (
        float(df.loc[df["is_late"], "delivery_delay_hours"].mean()) if late_orders > 0 else 0.0
    )

    valid_ratings = df["Customer_Rating"].dropna()
    avg_rating = float(valid_ratings.mean()) if not valid_ratings.empty else np.nan
    rating_coverage_pct = len(valid_ratings) / orders * 100.0

    loss_orders = int(df["is_loss_order"].sum())
    loss_order_pct = loss_orders / orders * 100.0

    reconciled_check = (
        realized_revenue - total_cogs - delivery_cost - return_handling_cost
    )
    reconciliation_gap = abs(contribution_profit - reconciled_check)

    return {
        "orders": orders,
        "units": units,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "billed_net_sales": billed_net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "total_cogs": total_cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "profit_margin_pct": profit_margin_pct,
        "billed_margin_pct": billed_margin_pct,
        "gross_margin_pct": gross_margin_pct,
        "avg_discount_pct": avg_discount_pct,
        "weighted_discount_pct": weighted_discount_pct,
        "returned_orders": returned_orders,
        "return_rate_pct": return_rate_pct,
        "late_orders": late_orders,
        "late_rate_pct": late_rate_pct,
        "avg_delay_when_late_hrs": avg_delay_when_late_hrs,
        "avg_rating": avg_rating,
        "rating_coverage_pct": rating_coverage_pct,
        "loss_orders": loss_orders,
        "loss_order_pct": loss_order_pct,
        "reconciliation_gap": reconciliation_gap,
    }


def compute_pnl_bridge(df: pd.DataFrame) -> pd.DataFrame:
    """Build a step-by-step P&L bridge table reconciling Gross Sales to Contribution Profit."""
    k = compute_kpis(df)
    rows = [
        {"Line Item": "Gross Sales (List Price × Units)", "Amount (INR)": k["gross_sales"], "Measure": "absolute"},
        {"Line Item": "Less: Promotional Discounts", "Amount (INR)": -k["discount_amount"], "Measure": "relative"},
        {"Line Item": "Billed Net Sales (Pre-Return)", "Amount (INR)": k["billed_net_sales"], "Measure": "total"},
        {"Line Item": "Less: Returned Order Refunds", "Amount (INR)": -k["refunded_sales"], "Measure": "relative"},
        {"Line Item": "Realized Revenue (Net of Returns)", "Amount (INR)": k["realized_revenue"], "Measure": "total"},
        {"Line Item": "Less: Product Cost (COGS)", "Amount (INR)": -k["total_cogs"], "Measure": "relative"},
        {"Line Item": "Less: Outbound Delivery Cost", "Amount (INR)": -k["delivery_cost"], "Measure": "relative"},
        {"Line Item": "Less: Return Handling Cost", "Amount (INR)": -k["return_handling_cost"], "Measure": "relative"},
        {"Line Item": "Contribution Profit", "Amount (INR)": k["contribution_profit"], "Measure": "total"},
    ]
    bridge = pd.DataFrame(rows)
    realized = k["realized_revenue"]
    bridge["% of Realized Revenue"] = np.where(
        realized > 0, bridge["Amount (INR)"] / realized * 100.0, 0.0
    )
    return bridge


def compute_segment_summary(df: pd.DataFrame, group_cols: str | list[str]) -> pd.DataFrame:
    """Aggregate financial and operational metrics across any grouping column(s)."""
    if isinstance(group_cols, str):
        group_cols = [group_cols]

    if df.empty:
        return pd.DataFrame(columns=group_cols + ["Orders", "Realized Revenue", "Contribution Profit", "Margin (%)"])

    grouped = (
        df.groupby(group_cols, dropna=False, observed=True)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales=("Gross_Sales_INR", "sum"),
            Discounts=("discount_amount_inr", "sum"),
            Billed_Net_Sales=("Net_Sales_INR", "sum"),
            Refunded_Sales=("refunded_sales_inr", "sum"),
            Realized_Revenue=("realized_revenue_inr", "sum"),
            COGS=("total_cogs_inr", "sum"),
            Delivery_Cost=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit=("reconciled_profit_inr", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Returned_Orders=("is_returned", "sum"),
            Late_Orders=("is_late", "sum"),
            Loss_Orders=("is_loss_order", "sum"),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Margin (%)"] = np.where(
        grouped["Realized_Revenue"] > 0,
        grouped["Contribution_Profit"] / grouped["Realized_Revenue"] * 100.0,
        0.0,
    )
    grouped["Billed Margin (%)"] = np.where(
        grouped["Billed_Net_Sales"] > 0,
        grouped["Contribution_Profit"] / grouped["Billed_Net_Sales"] * 100.0,
        0.0,
    )
    grouped["Return Rate (%)"] = grouped["Returned_Orders"] / grouped["Orders"] * 100.0
    grouped["Late Delivery (%)"] = grouped["Late_Orders"] / grouped["Orders"] * 100.0
    grouped["Loss Order (%)"] = grouped["Loss_Orders"] / grouped["Orders"] * 100.0

    grouped = grouped.rename(
        columns={
            "Gross_Sales": "Gross Sales",
            "Discounts": "Discounts",
            "Billed_Net_Sales": "Billed Net Sales",
            "Refunded_Sales": "Refunded Sales",
            "Realized_Revenue": "Realized Revenue",
            "Delivery_Cost": "Delivery Cost",
            "Return_Handling_Cost": "Return Handling Cost",
            "Contribution_Profit": "Contribution Profit",
            "Avg_Discount_Pct": "Avg Discount (%)",
            "Avg_Rating": "Avg Rating",
        }
    )
    return grouped.sort_values("Contribution Profit", ascending=True).reset_index(drop=True)


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily revenue, contribution profit, margin, return rate, and late rate."""
    if df.empty:
        return pd.DataFrame()

    daily = (
        df.groupby("Order_Date_Only", observed=True)
        .agg(
            Orders=("Order_ID", "count"),
            Realized_Revenue=("realized_revenue_inr", "sum"),
            Contribution_Profit=("reconciled_profit_inr", "sum"),
            Returned_Orders=("is_returned", "sum"),
            Late_Orders=("is_late", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
        )
        .reset_index()
        .sort_values("Order_Date_Only")
    )
    daily["Margin (%)"] = np.where(
        daily["Realized_Revenue"] > 0,
        daily["Contribution_Profit"] / daily["Realized_Revenue"] * 100.0,
        0.0,
    )
    daily["Return Rate (%)"] = daily["Returned_Orders"] / daily["Orders"] * 100.0
    daily["Late Rate (%)"] = daily["Late_Orders"] / daily["Orders"] * 100.0
    return daily


def compute_management_insights(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate dynamic, data-driven managerial insights without hard-coded findings."""
    if df.empty:
        return []

    insights: list[dict[str, Any]] = []
    k = compute_kpis(df)

    # 1. Overall profit vs sales tension & loss-making order footprint
    insights.append(
        {
            "title": "Overall Profitability & Loss-Making Order Footprint",
            "priority": "High" if k["profit_margin_pct"] < 18 or k["loss_order_pct"] > 15 else "Medium",
            "finding": (
                f"Across {k['orders']:,} orders, Gross Sales of ₹{k['gross_sales']:,.0f} shrink to "
                f"₹{k['realized_revenue']:,.0f} in Realized Revenue after ₹{k['discount_amount']:,.0f} in discounts "
                f"({k['weighted_discount_pct']:.1f}% weighted) and ₹{k['refunded_sales']:,.0f} in returned-order refunds. "
                f"Contribution Profit is ₹{k['contribution_profit']:,.0f} ({k['profit_margin_pct']:.2f}% of Realized Revenue), "
                f"with {k['loss_orders']:,} orders ({k['loss_order_pct']:.1f}%) losing money."
            ),
            "action": "Focus interventions on eliminating loss-making order pockets rather than cutting overall volume.",
        }
    )

    # 2. Campaign & Campaign x Category hotspot
    camp_df = compute_segment_summary(df, "Campaign")
    if len(camp_df) > 1:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        combo_df = compute_segment_summary(df, ["Campaign", "Category"])
        worst_combo = combo_df.iloc[0] if not combo_df.empty else None
        hotspot_text = ""
        if worst_combo is not None and worst_combo["Contribution Profit"] < 0:
            hotspot_text = (
                f" The sharpest loss pocket is {worst_combo['Campaign']} × {worst_combo['Category']} "
                f"(₹{worst_combo['Contribution Profit']:,.0f} profit, {worst_combo['Margin (%)']:.2f}% margin, "
                f"{worst_combo['Avg Discount (%)']:.1f}% avg discount, {worst_combo['Return Rate (%)']:.1f}% return rate)."
            )
        insights.append(
            {
                "title": f"Campaign Profitability Gap: {worst_camp['Campaign']} vs {best_camp['Campaign']}",
                "priority": "Critical" if worst_camp["Contribution Profit"] < 0 else "High",
                "finding": (
                    f"{worst_camp['Campaign']} generates ₹{worst_camp['Realized Revenue']:,.0f} in Realized Revenue "
                    f"({worst_camp['Orders']:,} orders) but delivers only ₹{worst_camp['Contribution Profit']:,.0f} "
                    f"in Contribution Profit ({worst_camp['Margin (%)']:.2f}% margin, {worst_camp['Avg Discount (%)']:.1f}% avg discount, "
                    f"{worst_camp['Return Rate (%)']:.1f}% returns, {worst_camp['Late Delivery (%)']:.1f}% late). "
                    f"By contrast, {best_camp['Campaign']} achieves a {best_camp['Margin (%)']:.2f}% margin "
                    f"(₹{best_camp['Contribution Profit']:,.0f}).{hotspot_text}"
                ),
                "action": f"Re-price or cap deep discounts in {worst_camp['Campaign']} and align fulfillment capacity before launch.",
            }
        )

    # 3. Discount erosion analysis
    disc_df = compute_segment_summary(df, "discount_band")
    if len(disc_df) > 1:
        neg_bands = disc_df[disc_df["Contribution Profit"] < 0]
        low_margin_bands = disc_df[disc_df["Margin (%)"] < 5.0]
        target_bands = neg_bands if not neg_bands.empty else low_margin_bands
        if not target_bands.empty:
            band_labels = ", ".join(target_bands["discount_band"].tolist())
            band_orders = int(target_bands["Orders"].sum())
            band_profit = float(target_bands["Contribution Profit"].sum())
            band_loss_pct = float(target_bands["Loss_Orders"].sum()) / band_orders * 100.0 if band_orders else 0.0
            insights.append(
                {
                    "title": "Margin Erosion at High Discount Tiers",
                    "priority": "Critical" if not neg_bands.empty else "High",
                    "finding": (
                        f"Orders in discount tier(s) [{band_labels}] account for {band_orders:,} orders "
                        f"with combined Contribution Profit of ₹{band_profit:,.0f} and {band_loss_pct:.1f}% loss-making orders."
                    ),
                    "action": "Introduce category-aware discount caps and minimum contribution-margin guardrails on promotional pricing.",
                }
            )

    # 4. Returns impact & category/reason concentration
    if k["returned_orders"] > 0:
        ret_df = df[df["is_returned"]]
        ret_profit_loss = float(ret_df["reconciled_profit_inr"].sum())
        cat_ret = compute_segment_summary(df, "Category").sort_values("Return Rate (%)", ascending=False)
        top_ret_cat = cat_ret.iloc[0]
        reason_counts = ret_df["Return_Reason"].value_counts()
        top_reason = reason_counts.index[0]
        top_reason_pct = reason_counts.iloc[0] / len(ret_df) * 100.0
        insights.append(
            {
                "title": f"Return Losses Concentrated in {top_ret_cat['Category']}",
                "priority": "High",
                "finding": (
                    f"{k['returned_orders']:,} returned orders ({k['return_rate_pct']:.2f}% of orders) "
                    f"result in ₹{k['refunded_sales']:,.0f} refunded revenue and ₹{ret_profit_loss:,.0f} direct contribution loss "
                    f"(including ₹{k['return_handling_cost']:,.0f} in return handling). "
                    f"{top_ret_cat['Category']} has the highest return rate at {top_ret_cat['Return Rate (%)']:.1f}%, "
                    f"and '{top_reason}' is the #1 return reason overall ({top_reason_pct:.1f}% of returns)."
                ),
                "action": f"Target '{top_reason}' root causes and tighten quality/sizing controls in {top_ret_cat['Category']}.",
            }
        )

    # 5. Delivery SLA & Customer Satisfaction association
    late_df = df[df["is_late"]]
    ontime_df = df[~df["is_late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret_rate = float(late_df["is_returned"].mean() * 100.0)
        ontime_ret_rate = float(ontime_df["is_returned"].mean() * 100.0)
        late_rating = float(late_df["Customer_Rating"].mean()) if late_df["Customer_Rating"].notna().any() else np.nan
        ontime_rating = float(ontime_df["Customer_Rating"].mean()) if ontime_df["Customer_Rating"].notna().any() else np.nan
        rating_text = (
            f" Average rating is {late_rating:.2f} for late orders vs {ontime_rating:.2f} for on-time orders."
            if not np.isnan(late_rating) and not np.isnan(ontime_rating)
            else ""
        )
        insights.append(
            {
                "title": "Delivery SLA Bottleneck Hurts Returns and Ratings",
                "priority": "High" if k["late_rate_pct"] > 30 else "Medium",
                "finding": (
                    f"{k['late_orders']:,} orders ({k['late_rate_pct']:.1f}%) missed their promised delivery window "
                    f"by an average of {k['avg_delay_when_late_hrs']:.1f} hours. Late orders show a {late_ret_rate:.1f}% return rate "
                    f"vs {ontime_ret_rate:.1f}% for on-time orders (observed association, not proven causality).{rating_text}"
                ),
                "action": "Expand courier capacity during peak campaign periods and set realistic delivery SLAs.",
            }
        )

    # 6. Product & Channel spread
    prod_df = compute_segment_summary(df, "Product").sort_values("Margin (%)", ascending=True)
    chan_df = compute_segment_summary(df, "Sales_Channel").sort_values("Margin (%)", ascending=True)
    if len(prod_df) > 1 and len(chan_df) > 1:
        low_prod = prod_df.iloc[0]
        high_prod = prod_df.iloc[-1]
        low_chan = chan_df.iloc[0]
        high_chan = chan_df.iloc[-1]
        insights.append(
            {
                "title": "Product & Channel Margin Dispersion",
                "priority": "Medium",
                "finding": (
                    f"Across products, {low_prod['Product']} records the lowest margin at {low_prod['Margin (%)']:.2f}% "
                    f"(₹{low_prod['Realized Revenue']:,.0f} revenue), whereas {high_prod['Product']} achieves {high_prod['Margin (%)']:.2f}%. "
                    f"Across channels, {low_chan['Sales_Channel']} trails at {low_chan['Margin (%)']:.2f}% margin "
                    f"vs {high_chan['Sales_Channel']} at {high_chan['Margin (%)']:.2f}%."
                ),
                "action": f"Review unit economics and promo eligibility on {low_prod['Product']} and {low_chan['Sales_Channel']} channel.",
            }
        )

    return insights
