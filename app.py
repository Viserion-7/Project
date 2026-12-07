"""Interactive Management Decision-Support Web Application for E-Commerce Profitability."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    compute_daily_trends,
    compute_kpis,
    compute_management_insights,
    compute_pnl_bridge,
    compute_segment_summary,
)
from src.data_loader import REQUIRED_COLUMNS, load_and_clean_orders
from src.scenarios import (
    GoalSeekBounds,
    ScenarioInputs,
    compute_sensitivity_curve,
    estimate_sla_return_effect,
    simulate_scenario,
    solve_goal_seek,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_session_data() -> None:
    """Clear all uploaded dataset state and scenario/goal-seek artifacts from session."""
    keys_to_remove = [
        k
        for k in list(st.session_state.keys())
        if k.startswith("ds_") or k.startswith("flt_") or k.startswith("scn_") or k.startswith("gs_")
    ]
    for k in keys_to_remove:
        del st.session_state[k]


def _fmt_inr(value: float) -> str:
    """Format INR currency cleanly for executive readability."""
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:,.2f} L"
    return f"₹{value:,.0f}"


def _build_scope_mask(
    df: pd.DataFrame,
    scope_mode: str,
    campaigns: list[str],
    categories: list[str],
) -> np.ndarray:
    """Build boolean mask for targeted scenario/goal-seek interventions."""
    if scope_mode == "All Filtered Orders":
        return np.ones(len(df), dtype=bool)
    mask = np.ones(len(df), dtype=bool)
    if campaigns:
        mask &= df["Campaign"].isin(campaigns).to_numpy()
    if categories:
        mask &= df["Category"].isin(categories).to_numpy()
    return mask


def _render_privacy_and_header() -> None:
    """Display title and mandatory public-classroom privacy notice."""
    st.title("E-Commerce Profitability & Decision-Support Studio")
    st.info(
        "**Public Classroom Application Notice:** Do **not** upload confidential, proprietary, "
        "or personally identifiable data. Uploaded CSV files are processed strictly in server memory "
        "for your active session only and are never written to disk, logged, cached across sessions, "
        "or shared externally."
    )


def _render_upload_instructions() -> None:
    """Render clear onboarding instructions when no CSV is uploaded."""
    st.subheader("Upload an Orders CSV to Begin")
    st.markdown(
        "Use the **Upload CSV Dataset** control in the left sidebar to load any compatible "
        "e-commerce orders CSV file (any filename is accepted)."
    )
    with st.expander("Required CSV Columns & Schema", expanded=True):
        cols_df = pd.DataFrame(
            {
                "Column": REQUIRED_COLUMNS,
                "Role": [
                    "Unique order identifier",
                    "Order date (YYYY-MM-DD)",
                    "Hour of day (0–23)",
                    "Customer city",
                    "Product category",
                    "Product name",
                    "Order channel (e.g., App, Website, Marketplace)",
                    "Promotional campaign name",
                    "Quantity of units ordered",
                    "List price per unit (INR)",
                    "Discount percentage (0–100)",
                    "Gross sales = Units × List Price (INR)",
                    "Billed net sales after discount (INR)",
                    "Unit product cost (INR)",
                    "Outbound delivery cost (INR)",
                    "Reverse-logistics / return handling cost (INR)",
                    "Delivery distance (km)",
                    "Promised SLA (hours)",
                    "Actual delivery time (hours)",
                    "Return flag (Yes / No)",
                    "Reason for return (if returned)",
                    "Customer rating (1–5, optional/nullable)",
                    "Recorded contribution profit (INR)",
                ],
            }
        )
        st.dataframe(cols_df, hide_index=True, width="stretch")


def _handle_sidebar_upload_and_filters() -> pd.DataFrame | None:
    """Handle in-memory CSV upload, state cleanup, and interactive segment filters."""
    with st.sidebar:
        st.header("1. Data Input")
        uploaded_file = st.file_uploader(
            "Upload CSV Dataset",
            type=["csv"],
            help="Upload any compatible CSV file. Removing or replacing the file clears your session state.",
        )

        if uploaded_file is None:
            if "ds_signature" in st.session_state:
                _clear_session_data()
            st.caption("No dataset loaded in this session.")
            return None

        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        signature = f"{uploaded_file.name}:{uploaded_file.size}:{file_hash}"

        if st.session_state.get("ds_signature") != signature:
            _clear_session_data()
            result = load_and_clean_orders(file_bytes, filename=uploaded_file.name)
            st.session_state["ds_signature"] = signature
            st.session_state["ds_result"] = result

        result = st.session_state["ds_result"]
        if result.error is not None or result.df is None:
            st.error(result.error or "Failed to load the uploaded CSV.")
            return None

        df = result.df
        report = result.quality_report
        st.success(f"Loaded `{report['filename']}` ({report['clean_rows']:,} valid orders)")

        st.divider()
        st.header("2. Business Segment Filters")

        min_date = df["Order_Date_Only"].min()
        max_date = df["Order_Date_Only"].max()

        if st.button("Reset All Filters", width="stretch"):
            for key in [k for k in list(st.session_state.keys()) if k.startswith("flt_")]:
                del st.session_state[key]
            st.rerun()

        if min_date < max_date:
            date_range = st.date_input(
                "Order Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="flt_dates",
            )
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                start_d, end_d = date_range[0], date_range[1]
            else:
                start_d, end_d = min_date, max_date
        else:
            start_d, end_d = min_date, max_date
            st.caption(f"Order Date: {min_date}")

        cities = sorted(df["City"].unique().tolist())
        sel_cities = st.multiselect("City", options=cities, default=[], key="flt_cities", placeholder="All cities")

        categories = sorted(df["Category"].unique().tolist())
        sel_cats = st.multiselect("Category", options=categories, default=[], key="flt_cats", placeholder="All categories")

        avail_products_df = df[df["Category"].isin(sel_cats)] if sel_cats else df
        products = sorted(avail_products_df["Product"].unique().tolist())
        sel_prods = st.multiselect("Product", options=products, default=[], key="flt_prods", placeholder="All products")

        channels = sorted(df["Sales_Channel"].unique().tolist())
        sel_channels = st.multiselect("Sales Channel", options=channels, default=[], key="flt_channels", placeholder="All channels")

        campaigns = sorted(df["Campaign"].unique().tolist())
        sel_campaigns = st.multiselect("Campaign", options=campaigns, default=[], key="flt_campaigns", placeholder="All campaigns")

        ret_filter = st.selectbox("Return Status", options=["All", "Not Returned Only", "Returned Only"], key="flt_ret")
        sla_filter = st.selectbox("Delivery SLA", options=["All", "On-Time Only", "Late Only"], key="flt_sla")

    mask = (df["Order_Date_Only"] >= start_d) & (df["Order_Date_Only"] <= end_d)
    if sel_cities:
        mask &= df["City"].isin(sel_cities)
    if sel_cats:
        mask &= df["Category"].isin(sel_cats)
    if sel_prods:
        mask &= df["Product"].isin(sel_prods)
    if sel_channels:
        mask &= df["Sales_Channel"].isin(sel_channels)
    if sel_campaigns:
        mask &= df["Campaign"].isin(sel_campaigns)
    if ret_filter == "Not Returned Only":
        mask &= ~df["is_returned"]
    elif ret_filter == "Returned Only":
        mask &= df["is_returned"]
    if sla_filter == "On-Time Only":
        mask &= ~df["is_late"]
    elif sla_filter == "Late Only":
        mask &= df["is_late"]

    return df.loc[mask].copy()


def _render_overview_tab(df: pd.DataFrame) -> None:
    """Render Executive Overview, P&L Reconciliation Bridge, and Management Insights."""
    k = compute_kpis(df)

    st.subheader("Executive Performance Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Realized Revenue",
        _fmt_inr(k["realized_revenue"]),
        help=f"Exact: ₹{k['realized_revenue']:,.2f} (Billed Net Sales minus Returned Order Refunds)",
    )
    c2.metric(
        "Contribution Profit",
        _fmt_inr(k["contribution_profit"]),
        help=f"Exact: ₹{k['contribution_profit']:,.2f}",
    )
    c3.metric(
        "Contribution Margin",
        f"{k['profit_margin_pct']:.2f}%",
        help=f"Contribution Profit / Realized Revenue. (On Billed Net Sales: {k['billed_margin_pct']:.2f}%)",
    )
    c4.metric(
        "Loss-Making Orders",
        f"{k['loss_order_pct']:.1f}%",
        delta=f"{k['loss_orders']:,} of {k['orders']:,} orders",
        delta_color="off",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric(
        "Gross Sales / Avg Discount",
        _fmt_inr(k["gross_sales"]),
        delta=f"{k['avg_discount_pct']:.1f}% avg discount",
        delta_color="off",
    )
    c6.metric(
        "Return Rate",
        f"{k['return_rate_pct']:.2f}%",
        delta=f"{k['returned_orders']:,} returned orders",
        delta_color="off",
    )
    c7.metric(
        "Late Delivery Rate",
        f"{k['late_rate_pct']:.1f}%",
        delta=f"Avg +{k['avg_delay_when_late_hrs']:.1f}h when late",
        delta_color="off",
    )
    rating_str = f"{k['avg_rating']:.2f} / 5.0" if not np.isnan(k["avg_rating"]) else "N/A"
    c8.metric(
        "Avg Customer Rating",
        rating_str,
        delta=f"{k['rating_coverage_pct']:.1f}% rated",
        delta_color="off",
    )

    st.divider()
    st.subheader("Profit & Loss Reconciliation Bridge")
    col_wf, col_tbl = st.columns([1.3, 1.0])
    bridge = compute_pnl_bridge(df)

    with col_wf:
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=bridge["Measure"].tolist(),
                x=bridge["Line Item"].tolist(),
                y=bridge["Amount (INR)"].tolist(),
                text=[_fmt_inr(v) for v in bridge["Amount (INR)"]],
                textposition="outside",
                connector={"line": {"color": "#94a3b8"}},
                increasing={"marker": {"color": "#16a34a"}},
                decreasing={"marker": {"color": "#dc2626"}},
                totals={"marker": {"color": "#1d4ed8"}},
            )
        )
        fig_wf.update_layout(
            height=430,
            margin=dict(t=30, b=30, l=20, r=20),
            yaxis_title="Amount (INR)",
            xaxis_tickangle=-25,
        )
        st.plotly_chart(fig_wf, width="stretch")

    with col_tbl:
        disp_bridge = bridge[["Line Item", "Amount (INR)", "% of Realized Revenue"]].copy()
        disp_bridge["Amount (INR)"] = disp_bridge["Amount (INR)"].map(lambda x: f"₹{x:,.2f}")
        disp_bridge["% of Realized Revenue"] = disp_bridge["% of Realized Revenue"].map(lambda x: f"{x:.2f}%")
        st.dataframe(disp_bridge, hide_index=True, width="stretch")
        st.caption(
            f"**Margin Definition:** Contribution Margin = Contribution Profit ÷ **Realized Revenue** "
            f"(net sales on non-returned orders, excluding ₹{k['refunded_sales']:,.0f} refunded on returns). "
            f"On returned orders, revenue is ₹0 while product COGS, outbound delivery, and return handling remain expensed. "
            f"Reconciliation discrepancy: **₹{k['reconciliation_gap']:,.2f}**."
        )

    st.divider()
    st.subheader("Management Insights")
    insights = compute_management_insights(df)
    badge_map = {"Critical": "🔴", "High": "🟠", "Medium": "🔵"}
    for item in insights:
        badge = badge_map.get(item["priority"], "🔵")
        with st.container(border=True):
            st.markdown(f"**{badge} [{item['priority']}] {item['title']}**")
            st.write(item["finding"])
            st.caption(f"**Recommended Focus:** {item['action']}")

    st.divider()
    st.subheader("Daily Performance Trend")
    daily = compute_daily_trends(df)
    if not daily.empty:
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Bar(
                x=daily["Order_Date_Only"],
                y=daily["Realized_Revenue"],
                name="Realized Revenue (INR)",
                marker_color="#93c5fd",
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Order_Date_Only"],
                y=daily["Contribution_Profit"],
                name="Contribution Profit (INR)",
                mode="lines+markers",
                line=dict(color="#1d4ed8", width=2.5),
            )
        )
        fig_daily.update_layout(
            height=340,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis_title="INR",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_daily, width="stretch")


def _render_diagnostics_tab(df: pd.DataFrame) -> None:
    """Render deep diagnostic breakdowns across campaigns, categories, discounts, returns, and SLA."""
    st.subheader("Campaign × Category Profitability Matrix")
    combo = compute_segment_summary(df, ["Campaign", "Category"])
    if not combo.empty:
        pivot_margin = combo.pivot(index="Campaign", columns="Category", values="Margin (%)")
        pivot_profit = combo.pivot(index="Campaign", columns="Category", values="Contribution Profit")
        text_labels = pivot_profit.copy().astype(object)
        for r in pivot_profit.index:
            for c in pivot_profit.columns:
                p_val = pivot_profit.loc[r, c]
                m_val = pivot_margin.loc[r, c]
                if pd.isna(p_val):
                    text_labels.loc[r, c] = ""
                else:
                    text_labels.loc[r, c] = f"{m_val:.1f}%<br>({_fmt_inr(p_val)})"

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=pivot_margin.values,
                x=pivot_margin.columns.tolist(),
                y=pivot_margin.index.tolist(),
                text=text_labels.values,
                texttemplate="%{text}",
                colorscale="RdYlGn",
                zmid=0,
                colorbar=dict(title="Margin (%)"),
            )
        )
        fig_hm.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_hm, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Profitability by Campaign")
        camp_df = compute_segment_summary(df, "Campaign")
        fig_camp = px.bar(
            camp_df,
            x="Campaign",
            y="Contribution Profit",
            color="Margin (%)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            text=camp_df["Margin (%)"].map(lambda x: f"{x:.1f}%"),
        )
        fig_camp.update_layout(height=340, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_camp, width="stretch")

    with col_b:
        st.subheader("Profitability by Discount Band")
        disc_order = ["0–10%", "10–20%", "20–30%", "30–40%", "40%+"]
        disc_df = compute_segment_summary(df, "discount_band")
        disc_df["discount_band"] = pd.Categorical(disc_df["discount_band"], categories=disc_order, ordered=True)
        disc_df = disc_df.sort_values("discount_band")
        fig_disc = px.bar(
            disc_df,
            x="discount_band",
            y="Contribution Profit",
            color="Margin (%)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            text=disc_df["Margin (%)"].map(lambda x: f"{x:.1f}%"),
            labels={"discount_band": "Discount Band"},
        )
        fig_disc.update_layout(height=340, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_disc, width="stretch")

    st.divider()
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Category & Product Margin vs. Revenue")
        prod_df = compute_segment_summary(df, ["Category", "Product"])
        fig_prod = px.scatter(
            prod_df,
            x="Realized Revenue",
            y="Margin (%)",
            size="Orders",
            color="Category",
            hover_name="Product",
            hover_data={"Contribution Profit": ":,.0f", "Return Rate (%)": ":.1f", "Avg Discount (%)": ":.1f"},
        )
        fig_prod.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_prod.update_layout(height=370, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_prod, width="stretch")

    with col_d:
        st.subheader("Channel & City Profitability")
        dim_choice = st.radio("Dimension", ["Sales_Channel", "City", "Category", "Product"], horizontal=True)
        dim_df = compute_segment_summary(df, dim_choice).sort_values("Contribution Profit", ascending=False)
        fig_dim = px.bar(
            dim_df,
            x=dim_choice,
            y="Contribution Profit",
            color="Margin (%)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            text=dim_df["Margin (%)"].map(lambda x: f"{x:.1f}%"),
        )
        fig_dim.update_layout(height=320, margin=dict(t=10, b=20, l=20, r=20))
        st.plotly_chart(fig_dim, width="stretch")

    st.divider()
    col_e, col_f = st.columns(2)
    with col_e:
        st.subheader("Return Reasons Breakdown")
        ret_only = df[df["is_returned"]]
        if ret_only.empty:
            st.info("No returned orders in the current filter selection.")
        else:
            reason_df = (
                ret_only.groupby("Return_Reason", observed=True)
                .agg(
                    Returned_Orders=("Order_ID", "count"),
                    Refunded_Sales=("refunded_sales_inr", "sum"),
                    Direct_Loss=("reconciled_profit_inr", "sum"),
                )
                .reset_index()
                .sort_values("Returned_Orders", ascending=False)
            )
            fig_ret = px.bar(
                reason_df,
                x="Return_Reason",
                y="Returned_Orders",
                color="Direct_Loss",
                color_continuous_scale="Reds_r",
                hover_data={"Refunded_Sales": ":,.0f", "Direct_Loss": ":,.0f"},
            )
            fig_ret.update_layout(height=340, margin=dict(t=20, b=20, l=20, r=20), xaxis_title="Return Reason")
            st.plotly_chart(fig_ret, width="stretch")

    with col_f:
        st.subheader("Delivery Delay vs. Return Rate & Rating")
        delay_order = ["On-Time (≤0h)", "Slightly Late (0–6h)", "Late (6–12h)", "Very Late (>12h)"]
        delay_df = compute_segment_summary(df, "delay_band")
        delay_df["delay_band"] = pd.Categorical(delay_df["delay_band"], categories=delay_order, ordered=True)
        delay_df = delay_df.sort_values("delay_band")
        fig_sla = go.Figure()
        fig_sla.add_trace(
            go.Bar(
                x=delay_df["delay_band"],
                y=delay_df["Return Rate (%)"],
                name="Return Rate (%)",
                marker_color="#f97316",
                yaxis="y",
            )
        )
        fig_sla.add_trace(
            go.Scatter(
                x=delay_df["delay_band"],
                y=delay_df["Avg Rating"],
                name="Avg Rating (1–5)",
                mode="lines+markers",
                line=dict(color="#0f766e", width=3),
                yaxis="y2",
            )
        )
        fig_sla.update_layout(
            height=340,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis=dict(title="Return Rate (%)"),
            yaxis2=dict(title="Avg Rating", overlaying="y", side="right", range=[1, 5.2]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_sla, width="stretch")

    st.subheader("Detailed Segment Table")
    table_dim = st.selectbox(
        "Group Table By",
        options=["Campaign", "Category", "Product", "Sales_Channel", "City", "discount_band", "delay_band"],
        key="diag_table_dim",
    )
    seg_tbl = compute_segment_summary(df, table_dim).sort_values("Contribution Profit", ascending=False)
    show_cols = [
        table_dim,
        "Orders",
        "Realized Revenue",
        "Contribution Profit",
        "Margin (%)",
        "Avg Discount (%)",
        "Return Rate (%)",
        "Late Delivery (%)",
        "Loss Order (%)",
        "Avg Rating",
    ]
    st.dataframe(
        seg_tbl[show_cols].style.format(
            {
                "Orders": "{:,}",
                "Realized Revenue": "₹{:,.0f}",
                "Contribution Profit": "₹{:,.0f}",
                "Margin (%)": "{:.2f}%",
                "Avg Discount (%)": "{:.1f}%",
                "Return Rate (%)": "{:.2f}%",
                "Late Delivery (%)": "{:.1f}%",
                "Loss Order (%)": "{:.1f}%",
                "Avg Rating": "{:.2f}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )


def _render_whatif_tab(df: pd.DataFrame) -> None:
    """Render What-If & Sensitivity Simulator with non-overlapping interaction logic."""
    st.subheader("What-If & Sensitivity Analysis")
    st.caption(
        "Test pricing, return-reduction, delivery SLA, and logistics cost interventions. "
        "Setting all levers to 0 reproduces the exact historical baseline."
    )

    with st.container(border=True):
        col_top1, col_top2 = st.columns([1.2, 1.0])
        with col_top1:
            scope_mode = st.radio(
                "Intervention Scope",
                ["All Filtered Orders", "Targeted Segment (Campaign / Category)"],
                horizontal=True,
                key="scn_scope_mode",
            )
        with col_top2:
            if st.button("Reset Scenario to Baseline", width="stretch"):
                for k in [k for k in list(st.session_state.keys()) if k.startswith("scn_")]:
                    del st.session_state[k]
                st.rerun()

        scn_campaigns: list[str] = []
        scn_categories: list[str] = []
        if scope_mode != "All Filtered Orders":
            c_sc1, c_sc2 = st.columns(2)
            scn_campaigns = c_sc1.multiselect(
                "Target Campaigns (empty = all)",
                sorted(df["Campaign"].unique().tolist()),
                key="scn_camps",
            )
            scn_categories = c_sc2.multiselect(
                "Target Categories (empty = all)",
                sorted(df["Category"].unique().tolist()),
                key="scn_cats",
            )

        scope_mask = _build_scope_mask(df, scope_mode, scn_campaigns, scn_categories)
        st.caption(f"Orders in intervention scope: **{int(scope_mask.sum()):,}** of **{len(df):,}**")

        c1, c2, c3 = st.columns(3)
        with c1:
            disc_cut = st.slider(
                "Discount Reduction (percentage points)",
                0.0,
                25.0,
                0.0,
                0.5,
                key="scn_disc_cut",
            )
            use_cap = st.checkbox("Apply Maximum Discount Cap (%)", value=False, key="scn_use_cap")
            disc_cap = (
                st.slider("Max Discount Cap (%)", 5.0, 60.0, 25.0, 1.0, key="scn_disc_cap")
                if use_cap
                else None
            )
        with c2:
            ret_red = st.slider(
                "Return Rate Reduction (% relative)",
                0.0,
                60.0,
                0.0,
                1.0,
                key="scn_ret_red",
            )
            late_fix = st.slider(
                "Late Deliveries Converted to On-Time (%)",
                0.0,
                100.0,
                0.0,
                5.0,
                key="scn_late_fix",
            )
        with c3:
            deliv_red = st.slider(
                "Outbound Delivery Cost Reduction (%)",
                0.0,
                40.0,
                0.0,
                1.0,
                key="scn_deliv_red",
            )
            rhc_red = st.slider(
                "Return Handling Cost Reduction (%)",
                0.0,
                50.0,
                0.0,
                1.0,
                key="scn_rhc_red",
            )

        with st.expander("Behavioral & Operational Cost Assumptions", expanded=False):
            ca1, ca2 = st.columns(2)
            elasticity = ca1.slider(
                "Demand Elasticity (% volume lost per 1 pp discount cut)",
                0.0,
                2.0,
                0.0,
                0.05,
                key="scn_elasticity",
                help="Models potential order volume drop when discounts are reduced. 0.0 assumes unchanged order volume.",
            )
            expedite_cost = ca2.slider(
                "Extra Logistics Cost per Fixed Late Order (INR)",
                0.0,
                100.0,
                0.0,
                5.0,
                key="scn_expedite",
                help="Optional added courier cost per late order converted to on-time delivery.",
            )

    inputs = ScenarioInputs(
        discount_reduction_pp=disc_cut,
        max_discount_cap_pct=disc_cap,
        demand_elasticity_per_pp=elasticity,
        return_reduction_pct=ret_red,
        late_delivery_fix_pct=late_fix,
        expedite_cost_per_fixed_late_inr=expedite_cost,
        delivery_cost_reduction_pct=deliv_red,
        return_handling_cost_reduction_pct=rhc_red,
    )
    sim = simulate_scenario(df, inputs, scope_mask=scope_mask)
    base, scn, deltas = sim["baseline"], sim["scenario"], sim["deltas"]

    st.markdown("### Hypothetical Scenario vs. Historical Baseline")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Simulated Realized Revenue",
        _fmt_inr(scn["realized_revenue"]),
        delta=f"{deltas['realized_revenue']:+,.0f} INR",
    )
    m2.metric(
        "Simulated Contribution Profit",
        _fmt_inr(scn["contribution_profit"]),
        delta=f"{deltas['contribution_profit']:+,.0f} INR",
    )
    m3.metric(
        "Simulated Contribution Margin",
        f"{scn['profit_margin_pct']:.2f}%",
        delta=f"{deltas['profit_margin_pct']:+.2f} pp",
    )
    m4.metric(
        "Simulated Return Rate",
        f"{scn['return_rate_pct']:.2f}%",
        delta=f"{deltas['return_rate_pct']:+.2f} pp",
        delta_color="inverse",
    )

    comp_df = pd.DataFrame(
        {
            "Metric": [
                "Orders",
                "Gross Sales (INR)",
                "Discounts (INR)",
                "Billed Net Sales (INR)",
                "Returned Refunds (INR)",
                "Realized Revenue (INR)",
                "Product COGS (INR)",
                "Delivery Cost (INR)",
                "Return Handling Cost (INR)",
                "Contribution Profit (INR)",
                "Contribution Margin (%)",
                "Return Rate (%)",
                "Late Delivery Rate (%)",
            ],
            "Historical Baseline": [
                f"{base['orders']:,.0f}",
                f"₹{base['gross_sales']:,.0f}",
                f"₹{base['discount_amount']:,.0f}",
                f"₹{base['billed_net_sales']:,.0f}",
                f"₹{base['refunded_sales']:,.0f}",
                f"₹{base['realized_revenue']:,.0f}",
                f"₹{base['total_cogs']:,.0f}",
                f"₹{base['delivery_cost']:,.0f}",
                f"₹{base['return_handling_cost']:,.0f}",
                f"₹{base['contribution_profit']:,.0f}",
                f"{base['profit_margin_pct']:.2f}%",
                f"{base['return_rate_pct']:.2f}%",
                f"{base['late_rate_pct']:.1f}%",
            ],
            "Hypothetical Scenario": [
                f"{scn['orders']:,.0f}",
                f"₹{scn['gross_sales']:,.0f}",
                f"₹{scn['discount_amount']:,.0f}",
                f"₹{scn['billed_net_sales']:,.0f}",
                f"₹{scn['refunded_sales']:,.0f}",
                f"₹{scn['realized_revenue']:,.0f}",
                f"₹{scn['total_cogs']:,.0f}",
                f"₹{scn['delivery_cost']:,.0f}",
                f"₹{scn['return_handling_cost']:,.0f}",
                f"₹{scn['contribution_profit']:,.0f}",
                f"{scn['profit_margin_pct']:.2f}%",
                f"{scn['return_rate_pct']:.2f}%",
                f"{scn['late_rate_pct']:.1f}%",
            ],
        }
    )
    st.dataframe(comp_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("1-D Sensitivity Curves (Holding Other Levers at Current Scenario Values)")
    s1, s2 = st.columns(2)
    with s1:
        disc_curve = compute_sensitivity_curve(
            df, "discount_reduction_pp", [0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25], inputs, scope_mask
        )
        fig_s1 = px.line(
            disc_curve,
            x="lever_value",
            y="Contribution Profit (INR)",
            markers=True,
            title="Sensitivity to Discount Reduction (pp)",
            labels={"lever_value": "Discount Reduction (pp)"},
        )
        fig_s1.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_s1, width="stretch")

    with s2:
        ret_curve = compute_sensitivity_curve(
            df, "return_reduction_pct", [0, 10, 20, 30, 40, 50, 60], inputs, scope_mask
        )
        fig_s2 = px.line(
            ret_curve,
            x="lever_value",
            y="Contribution Profit (INR)",
            markers=True,
            title="Sensitivity to Return Rate Reduction (%)",
            labels={"lever_value": "Return Rate Reduction (%)"},
        )
        fig_s2.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_s2, width="stretch")

    sla_info = sim["sla_effect"]
    with st.expander("Model Assumptions, Interactions & Caveats", expanded=False):
        st.markdown(
            f"""
            - **Hypothetical Estimates Only:** Simulated changes reflect arithmetic sensitivity under stated assumptions, **not guaranteed financial outcomes**.
            - **Historical Association ≠ Proven Causality:** In the current dataset slice, late deliveries show a **{sla_info['late_ret_rate']:.2f}%** return rate vs **{sla_info['ontime_ret_rate']:.2f}%** for on-time orders (implied excess return share: **{sla_info['excess_return_share']*100:.1f}%**). SLA fixes are modeled using this observed association.
            - **No Double-Counting Across Levers:**
              - *Discount × Return interaction:* Prevented returns retain the **post-discount** simulated Net Sales, not the original higher/lower price.
              - *Return Reduction × SLA Improvement:* Combined return survival is multiplicative $(1 - r_{{\\text{{direct}}}}) \\times (1 - r_{{\\text{{SLA}}}})$, capping total reduction and preventing additive overlap.
              - *Return Prevention × Return Handling Cost:* Return handling cost savings apply only to orders that remain returned.
            """
        )


def _render_goalseek_tab(df: pd.DataFrame) -> None:
    """Render Goal-Seeking solver and Prioritized Managerial Action Roadmap."""
    st.subheader("Goal-Seeking: Find Feasible Levers for Profitability Targets")
    base = compute_kpis(df)

    col_g1, col_g2, col_g3 = st.columns(3)
    with col_g1:
        target_type = st.radio(
            "Target Type",
            ["Contribution Margin (%)", "Contribution Profit (INR)"],
            key="gs_target_type",
        )
    with col_g2:
        if target_type == "Contribution Margin (%)":
            default_margin = round(min(45.0, base["profit_margin_pct"] + 5.0), 1)
            target_val = st.number_input(
                "Target Contribution Margin (%)",
                min_value=-50.0,
                max_value=80.0,
                value=float(default_margin),
                step=0.5,
                key="gs_target_margin",
            )
            metric_key = "margin"
        else:
            default_profit = round(max(base["contribution_profit"] * 1.25, base["contribution_profit"] + 100000.0), -3)
            target_val = st.number_input(
                "Target Contribution Profit (INR)",
                value=float(default_profit),
                step=50000.0,
                key="gs_target_profit",
            )
            metric_key = "profit"
    with col_g3:
        gs_scope_mode = st.radio(
            "Goal-Seek Scope",
            ["All Filtered Orders", "Targeted Segment"],
            key="gs_scope_mode",
        )

    gs_camps: list[str] = []
    gs_cats: list[str] = []
    if gs_scope_mode != "All Filtered Orders":
        gc1, gc2 = st.columns(2)
        gs_camps = gc1.multiselect("Target Campaigns", sorted(df["Campaign"].unique().tolist()), key="gs_camps")
        gs_cats = gc2.multiselect("Target Categories", sorted(df["Category"].unique().tolist()), key="gs_cats")

    gs_mask = _build_scope_mask(df, gs_scope_mode, gs_camps, gs_cats)

    with st.expander("Intervention Feasibility Bounds & Elasticity", expanded=True):
        b1, b2, b3, b4 = st.columns(4)
        max_cut = b1.number_input("Max Discount Cut (pp)", 0.0, 40.0, 15.0, 1.0, key="gs_max_cut")
        allow_cap = b1.checkbox("Allow Discount Cap", value=True, key="gs_allow_cap")
        min_cap = b2.number_input("Min Allowed Discount Cap (%)", 0.0, 60.0, 20.0, 1.0, key="gs_min_cap")
        max_ret = b2.number_input("Max Return Reduction (%)", 0.0, 80.0, 40.0, 5.0, key="gs_max_ret")
        max_late = b3.number_input("Max Late Delivery Fix (%)", 0.0, 100.0, 75.0, 5.0, key="gs_max_late")
        max_deliv = b3.number_input("Max Delivery Cost Cut (%)", 0.0, 50.0, 20.0, 2.0, key="gs_max_deliv")
        max_rhc = b4.number_input("Max Return Handling Cut (%)", 0.0, 60.0, 30.0, 5.0, key="gs_max_rhc")
        gs_elast = b4.number_input("Demand Elasticity (%/pp)", 0.0, 2.0, 0.2, 0.05, key="gs_elast")

    bounds = GoalSeekBounds(
        max_discount_reduction_pp=max_cut,
        min_discount_cap_pct=min_cap,
        allow_discount_cap=allow_cap,
        max_return_reduction_pct=max_ret,
        max_late_delivery_fix_pct=max_late,
        max_delivery_cost_reduction_pct=max_deliv,
        max_rhc_reduction_pct=max_rhc,
        demand_elasticity_per_pp=gs_elast,
    )

    gs_res = solve_goal_seek(df, metric_key, target_val, bounds, scope_mask=gs_mask)
    status = gs_res["status"]

    if status == "already_achieved":
        st.success(gs_res["message"])
    elif status == "achieved":
        st.success(gs_res["message"])
        plans = gs_res["alternatives"]
        plan_tabs = st.tabs([p["label"] for p in plans])
        for tab, plan in zip(plan_tabs, plans):
            with tab:
                inp: ScenarioInputs = plan["inputs"]
                res = plan["result"]
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Target Profit", _fmt_inr(res["contribution_profit"]), delta=f"{res['contribution_profit'] - base['contribution_profit']:+,.0f} INR")
                p2.metric("Target Margin", f"{res['profit_margin_pct']:.2f}%", delta=f"{res['profit_margin_pct'] - base['profit_margin_pct']:+.2f} pp")
                p3.metric("Simulated Revenue", _fmt_inr(res["realized_revenue"]), delta=f"{res['realized_revenue'] - base['realized_revenue']:+,.0f} INR")
                p4.metric("Simulated Orders", f"{res['orders']:,.0f}", delta=f"{res['orders'] - base['orders']:+,.0f}")

                lev_df = pd.DataFrame(
                    {
                        "Decision Variable": [
                            "Discount Reduction (pp)",
                            "Maximum Discount Cap (%)",
                            "Return Rate Reduction (%)",
                            "Late Deliveries Fixed (%)",
                            "Delivery Cost Reduction (%)",
                            "Return Handling Cost Reduction (%)",
                        ],
                        "Recommended Setting": [
                            f"{inp.discount_reduction_pp:.2f} pp",
                            f"{inp.max_discount_cap_pct:.1f}%" if inp.max_discount_cap_pct is not None else "No Cap",
                            f"{inp.return_reduction_pct:.1f}%",
                            f"{inp.late_delivery_fix_pct:.1f}%",
                            f"{inp.delivery_cost_reduction_pct:.1f}%",
                            f"{inp.return_handling_cost_reduction_pct:.1f}%",
                        ],
                    }
                )
                st.dataframe(lev_df, hide_index=True, width="stretch")
    elif status == "proven_unattainable":
        st.error(gs_res["message"])
        if gs_res["recommended_result"] is not None:
            st.info(
                f"Best achievable within bounds: **₹{gs_res['recommended_result']['contribution_profit']:,.0f}** "
                f"contribution profit (**{gs_res['recommended_result']['profit_margin_pct']:.2f}%** margin)."
            )
    else:
        st.warning(gs_res["message"])

    st.divider()
    st.subheader("Prioritized Managerial Decision Matrix (Computed from Active Dataset)")
    # Evaluate single-lever benchmark impacts dynamically to help managers prioritize
    benchmark_levers = [
        ("Cap extreme discounts (≤25%)", ScenarioInputs(max_discount_cap_pct=25.0, demand_elasticity_per_pp=gs_elast)),
        ("Reduce average discounts by 5 pp", ScenarioInputs(discount_reduction_pp=5.0, demand_elasticity_per_pp=gs_elast)),
        ("Cut return rate by 25% (sizing/QA)", ScenarioInputs(return_reduction_pct=25.0)),
        ("Fix 50% of late deliveries (SLA)", ScenarioInputs(late_delivery_fix_pct=50.0)),
        ("Reduce outbound delivery cost by 15%", ScenarioInputs(delivery_cost_reduction_pct=15.0)),
    ]
    prio_rows = []
    for name, s_in in benchmark_levers:
        out = simulate_scenario(df, s_in, scope_mask=gs_mask)
        prio_rows.append(
            {
                "Potential Intervention": name,
                "Estimated Profit Uplift (INR)": out["deltas"]["contribution_profit"],
                "Margin Impact (pp)": out["deltas"]["profit_margin_pct"],
                "Simulated Margin (%)": out["scenario"]["profit_margin_pct"],
            }
        )
    prio_df = pd.DataFrame(prio_rows).sort_values("Estimated Profit Uplift (INR)", ascending=False)
    st.dataframe(
        prio_df.style.format(
            {
                "Estimated Profit Uplift (INR)": "₹{:+,.0f}",
                "Margin Impact (pp)": "{:+.2f} pp",
                "Simulated Margin (%)": "{:.2f}%",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Note: Single-lever benchmarks above are evaluated independently at current elasticity settings "
        "to rank relative profit leverage; combined plans should be evaluated in the What-If or Goal-Seek tabs to avoid double-counting."
    )


def _render_quality_tab(quality_report: dict[str, Any]) -> None:
    """Render dynamic Data Quality & Financial Methodology audit."""
    st.subheader("Uploaded Dataset Audit & Cleaning Summary")
    audit_rows = [
        ("Uploaded Filename", quality_report["filename"]),
        ("Date Coverage", f"{quality_report['date_min']} to {quality_report['date_max']}"),
        ("Raw Rows Read", f"{quality_report['raw_rows']:,}"),
        ("Valid Clean Rows Retained", f"{quality_report['clean_rows']:,}"),
        ("Exact Duplicate Rows Removed", f"{quality_report['exact_duplicates_removed']:,}"),
        ("Duplicate Order_IDs Removed", f"{quality_report['duplicate_order_ids_removed']:,}"),
        ("City Names Standardized (e.g., Bangalore → Bengaluru)", f"{quality_report['city_standardized_count']:,}"),
        ("Missing Customer Ratings (Preserved as NaN)", f"{quality_report['missing_ratings_count']:,} ({quality_report['missing_ratings_pct']:.2f}%)"),
        ("Invalid Dates / Return Flags / Numerics Dropped", f"{quality_report['invalid_dates_dropped'] + quality_report['invalid_returned_dropped'] + quality_report['invalid_numeric_rows_dropped']:,}"),
        ("Max Row-Level Profit Reconciliation Diff", f"₹{quality_report['max_profit_reconciliation_diff']:.4f}"),
        ("Total Profit Reconciliation Diff vs CSV Column", f"₹{quality_report['total_profit_reconciliation_diff']:.4f}"),
    ]
    st.dataframe(pd.DataFrame(audit_rows, columns=["Audit Check", "Observed Result"]), hide_index=True, width="stretch")

    if quality_report["max_profit_reconciliation_diff"] > 1.0:
        st.warning(
            "Some rows in the uploaded CSV have a `Contribution_Profit_INR` value that differs from "
            "`Realized Revenue - COGS - Delivery Cost - Return Handling Cost`. The dashboard uses the "
            "reconciled component calculation so all P&L totals remain mathematically consistent."
        )

    st.subheader("Financial Definitions & Accounting Logic")
    st.markdown(
        """
        - **Gross Sales (`Gross_Sales_INR`)**: `Units × List_Price_INR` before discounts or returns.
        - **Discounts**: `Gross_Sales_INR - Net_Sales_INR`.
        - **Billed Net Sales (`Net_Sales_INR`)**: Pre-return invoiced value after promotional discounts.
        - **Realized Revenue**: `Net_Sales_INR` on non-returned orders (`Returned = No`), and `₹0` on returned orders (`Returned = Yes`, full refund assumed).
        - **Product COGS**: `Units × Unit_Cost_INR` across all orders (returned items are not credited back to COGS in order contribution).
        - **Contribution Profit**: `Realized Revenue - Product COGS - Delivery_Cost_INR - Return_Handling_Cost_INR`.
        - **Contribution Margin (%)**: `Contribution Profit ÷ Realized Revenue × 100`.
        """
    )


def main() -> None:
    """Application entry point."""
    _render_privacy_and_header()
    filtered_df = _handle_sidebar_upload_and_filters()

    if filtered_df is None:
        if "ds_result" not in st.session_state or st.session_state["ds_result"].error is None:
            _render_upload_instructions()
        return

    if filtered_df.empty:
        st.warning(
            "No orders match the currently selected filters. "
            "Adjust or reset the sidebar filters to inspect data."
        )
        return

    quality_report = st.session_state["ds_result"].quality_report
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Overview",
            "Profitability Drivers",
            "What-If Simulator",
            "Goal-Seeking & Roadmap",
            "Data Quality & Methodology",
        ]
    )

    with tab1:
        _render_overview_tab(filtered_df)
    with tab2:
        _render_diagnostics_tab(filtered_df)
    with tab3:
        _render_whatif_tab(filtered_df)
    with tab4:
        _render_goalseek_tab(filtered_df)
    with tab5:
        _render_quality_tab(quality_report)


if __name__ == "__main__":
    main()
