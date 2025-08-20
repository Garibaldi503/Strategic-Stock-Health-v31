# AI-Stock3.py
# Strategic Stock Health Index — pandas 3.0 safe
# - No chained assignment
# - No GroupBy.apply deprecation (handles include_groups)
# - Traffic-light health bands + filters + "Only RED"
# - Email-ready summary (Top 10 At-Risk)
# - NEW: 1-click Remedial Action Plan (CSV export)
# Run: streamlit run AI-Stock3.py

import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Strategic Stock Health Index (v3)", layout="wide")
st.title("Strategic Stock Health Index (v3)")
st.caption(
    "Upload your CSV or use demo data. "
    "Required: product_id, date, price, quantity. Optional: unit_cost, lead_time_days"
)

# -------------------------------
# Helpers
# -------------------------------
REQUIRED = {"product_id", "date", "price", "quantity"}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2.columns = [c.strip().lower() for c in df2.columns]
    alias_map = {
        "qty": "quantity",
        "sales_units": "quantity",
        "units": "quantity",
        "unit price": "price",
        "unit_cost_price": "unit_cost",
        "cost": "unit_cost",
    }
    df2 = df2.rename(columns={k: v for k, v in alias_map.items() if k in df2.columns})
    return df2

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    if "date" in df2.columns:
        df2["date"] = pd.to_datetime(df2["date"], errors="coerce")
    for col in ("price", "quantity", "unit_cost", "lead_time_days"):
        if col in df2.columns:
            df2[col] = pd.to_numeric(df2[col], errors="coerce")
    return df2

@st.cache_data
def load_demo() -> pd.DataFrame:
    rng = pd.date_range(end=pd.Timestamp.today().normalize(), periods=90, freq="D")
    prods = ["A100", "A200", "B100", "B200", "C100"]
    rows = []
    rs = np.random.default_rng(7)
    for p in prods:
        base_price = rs.integers(50, 200)
        base_cost = round(base_price * rs.uniform(0.55, 0.75), 2)
        lt = int(rs.choice([7, 10, 14]))
        for d in rng:
            price = round(base_price * rs.uniform(0.9, 1.1), 2)
            qty = max(0, int(rs.normal(8, 3)))
            rows.append(
                {
                    "product_id": p,
                    "date": d,
                    "price": price,
                    "quantity": qty,
                    "unit_cost": base_cost,
                    "lead_time_days": lt,
                }
            )
    return pd.DataFrame(rows)

# -------------------------------
# Ingest
# -------------------------------
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    df_raw = pd.read_csv(uploaded)
else:
    df_raw = load_demo()

df = coerce_types(normalize_columns(df_raw))

missing = REQUIRED - set(df.columns)
if missing:
    st.error(f"Missing required columns: {sorted(list(missing))}")
    st.stop()

# Optional column defaults
if "unit_cost" not in df.columns:
    st.info("unit_cost not found. Assuming unit_cost = 70% of price (for demo).")
    df["unit_cost"] = df["price"] * 0.70
if "lead_time_days" not in df.columns:
    df["lead_time_days"] = 7

# Guardrails
df["quantity"] = df["quantity"].fillna(0).clip(lower=0)
df["price"] = df["price"].fillna(0).clip(lower=0)
df["unit_cost"] = df["unit_cost"].fillna(df["price"] * 0.70).clip(lower=0)
df["lead_time_days"] = df["lead_time_days"].fillna(7).clip(lower=0)

# -------------------------------
# Controls
# -------------------------------
st.sidebar.header("Settings")
period_days = st.sidebar.slider("Analysis window (days)", 14, 180, 90, 7)
holding_cost_rate = st.sidebar.slider("Annual holding cost rate (%)", 0, 60, 20, 1) / 100
target_currency = st.sidebar.selectbox("Currency symbol", ["R", "$", "€", "£"], index=0)

st.sidebar.header("Health thresholds")
green_thr = st.sidebar.slider("Green if ≥", 0.50, 0.95, 0.70, 0.01)
red_thr = st.sidebar.slider("Red if <", 0.05, 0.70, 0.40, 0.01)

# NEW: remediation knobs
st.sidebar.header("Remedial action knobs")
price_cut_pct = st.sidebar.slider("Suggested price cut for weak GMROI (%)", 1, 30, 8, 1) / 100
moq_reduce_pct = st.sidebar.slider("MOQ / reorder qty reduction (%)", 5, 80, 30, 5) / 100
red_severity_cut = st.sidebar.slider("Mark 'Severe Red' if Health Index < ", 0.05, 0.50, 0.25, 0.01)

end_date = df["date"].max()
if pd.isna(end_date):
    end_date = pd.Timestamp.today().normalize()
start_date = end_date - pd.Timedelta(days=period_days - 1)

df_period = df.loc[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
if df_period.empty:
    st.warning("No rows in the selected period.")
    st.stop()

# -------------------------------
# Pad product days (version-safe)
# -------------------------------
all_days = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="D")})

def pad_product(group: pd.DataFrame, pid) -> pd.DataFrame:
    base = group.drop(columns=[c for c in ["product_id"] if c in group.columns]).copy()
    merged = all_days.merge(base, on="date", how="left")
    merged.insert(0, "product_id", pid)

    if "quantity" in merged.columns:
        merged["quantity"] = merged["quantity"].fillna(0)
    for c in ["price", "unit_cost", "lead_time_days"]:
        if c in merged.columns:
            med = merged[c].median(skipna=True)
            if pd.isna(med):
                med = 0
            merged[c] = merged[c].fillna(med)

    return merged[["product_id", "date", "price", "unit_cost", "lead_time_days", "quantity"]]

gb = (
    df_period.sort_values(["product_id", "date"])
    .groupby("product_id", group_keys=False)
)
try:
    padded = gb.apply(lambda g: pad_product(g, pid=g.name), include_groups=False)
except TypeError:
    padded = gb.apply(lambda g: pad_product(g, pid=g.name))
padded = padded.reset_index(drop=True)

# -------------------------------
# Rolling averages and aggregates
# -------------------------------
padded = padded.sort_values(["product_id", "date"]).copy()
padded["avg_7d_units"] = (
    padded.groupby("product_id")["quantity"]
    .transform(lambda s: s.rolling(7, min_periods=1).mean())
).fillna(0)

calc = padded.assign(
    revenue=lambda x: x["price"] * x["quantity"],
    gross_profit=lambda x: (x["price"] - x["unit_cost"]) * x["quantity"],
)

agg = (
    calc.groupby("product_id", as_index=False)
    .agg(
        units_sold=("quantity", "sum"),
        revenue=("revenue", "sum"),
        gross_profit=("gross_profit", "sum"),
        avg_price=("price", "mean"),
        avg_unit_cost=("unit_cost", "mean"),
        lead_time_days=("lead_time_days", "median"),
        avg_daily_units=("avg_7d_units", "mean"),
    )
)

# Inventory estimates
agg["inventory_units_est"] = (agg["avg_daily_units"] * agg["lead_time_days"]).fillna(0)
agg["inventory_value_est"] = (agg["inventory_units_est"] * agg["avg_unit_cost"]).fillna(0)

# Turnover & GMROI
agg["turnover_u"] = (agg["units_sold"] / agg["inventory_units_est"].replace(0, np.nan)).fillna(0)
agg["gmroi"] = (agg["gross_profit"] / agg["inventory_value_est"].replace(0, np.nan)).fillna(0)

# Holding cost estimate (annualized → prorated to window)
period_fraction = period_days / 365
agg["holding_cost_est"] = agg["inventory_value_est"] * holding_cost_rate * period_fraction

# Health Index (composite)
def safe_norm(s: pd.Series) -> pd.Series:
    s = s.replace([np.inf, -np.inf], np.nan).fillna(0)
    vmax = s.max()
    return s / vmax if vmax and not math.isclose(vmax, 0.0) else s * 0

agg["norm_turnover"] = safe_norm(agg["turnover_u"])
agg["norm_gmroi"] = safe_norm(agg["gmroi"])
agg["norm_holding"] = 1 - safe_norm(agg["holding_cost_est"])

w_turn, w_gmroi, w_hold = 0.45, 0.45, 0.10
agg["health_index"] = (
    w_turn * agg["norm_turnover"] + w_gmroi * agg["norm_gmroi"] + w_hold * agg["norm_holding"]
)

# Bands
def band(v: float) -> str:
    if v >= green_thr:
        return "🟢 Healthy"
    if v >= red_thr:
        return "🟠 Watch"
    return "🔴 At Risk"

agg["health_band"] = agg["health_index"].apply(band)

# -------------------------------
# Diagnostics (reasons)
# -------------------------------
p_turn_low = agg["turnover_u"].quantile(0.25)
p_gmroi_low = agg["gmroi"].quantile(0.25)
p_hold_high = agg["holding_cost_est"].quantile(0.75)

def reason_row(r) -> str:
    reasons = []
    if r["turnover_u"] <= p_turn_low:
        reasons.append("slow sell-through")
    if r["gmroi"] <= p_gmroi_low:
        reasons.append("weak margin return")
    if r["holding_cost_est"] >= p_hold_high:
        reasons.append("high holding cost")
    return ", ".join(reasons) if reasons else "balanced but underperforming"

agg["reason"] = agg.apply(reason_row, axis=1)

# -------------------------------
# UI: Summary
# -------------------------------
st.subheader("Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("SKUs", f"{agg['product_id'].nunique():,}")
c2.metric("Revenue", f"{target_currency}{agg['revenue'].sum():,.0f}")
c3.metric("Gross Profit", f"{target_currency}{agg['gross_profit'].sum():,.0f}")
c4.metric("Avg Health Index", f"{agg['health_index'].mean():0.2f}")

# -------------------------------
# Filters (bands + only red)
# -------------------------------
st.sidebar.header("Filter")
band_options = ["🟢 Healthy", "🟠 Watch", "🔴 At Risk"]
only_red = st.sidebar.checkbox("Only show 🔴 At Risk", value=False)
if only_red:
    selected_bands = ["🔴 At Risk"]
else:
    selected_bands = st.sidebar.multiselect("Show bands", band_options, default=band_options)

filtered = agg.loc[agg["health_band"].isin(selected_bands)].copy()

# -------------------------------
# Main table
# -------------------------------
st.subheader("Stock Health Table (Filtered)")
display_cols = [
    "product_id", "units_sold", "revenue", "gross_profit",
    "avg_price", "avg_unit_cost", "inventory_units_est", "inventory_value_est",
    "turnover_u", "gmroi", "holding_cost_est", "health_index", "health_band", "reason"
]

st.dataframe(
    filtered.loc[:, display_cols].sort_values("health_index", ascending=only_red),
    use_container_width=True,
    hide_index=True,
    column_config={
        "revenue": st.column_config.NumberColumn("Revenue", format=target_currency + "%,.0f"),
        "gross_profit": st.column_config.NumberColumn("Gross Profit", format=target_currency + "%,.0f"),
        "avg_price": st.column_config.NumberColumn("Avg Price", format=target_currency + "%,.2f"),
        "avg_unit_cost": st.column_config.NumberColumn("Avg Unit Cost", format=target_currency + "%,.2f"),
        "inventory_value_est": st.column_config.NumberColumn("Inventory Value (Est.)", format=target_currency + "%,.0f"),
        "holding_cost_est": st.column_config.NumberColumn("Holding Cost (Est.)", format=target_currency + "%,.0f"),
        "turnover_u": st.column_config.NumberColumn("Turnover (x)", format="%.2f"),
        "gmroi": st.column_config.NumberColumn("GMROI (x)", format="%.2f"),
        "health_index": st.column_config.ProgressColumn(
            "Health Index",
            help="Composite of Turnover, GMROI, and inverted Holding Cost",
            min_value=0.0,
            max_value=1.0,
            format="%.2f",
        ),
        "health_band": st.column_config.TextColumn("Status"),
        "reason": st.column_config.TextColumn("Reason"),
    },
)

csv_bytes = filtered.loc[:, display_cols].sort_values("health_index", ascending=only_red).to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Filtered CSV",
    data=csv_bytes,
    file_name="stock_health_filtered.csv",
    mime="text/csv",
)

# -------------------------------
# Email-ready summary (Top 10 RED)
# -------------------------------
red = agg.loc[agg["health_band"] == "🔴 At Risk"].copy()
top_red = red.sort_values("health_index", ascending=True).head(10)

if top_red.empty:
    summary_text = "No 'At Risk' SKUs right now. ✅"
else:
    lines = [
        "Subject: Top 10 At-Risk SKUs — Action Required",
        "",
        "Hi team,",
        "Below are the top 10 SKUs flagged as 🔴 At Risk by the Stock Health Index, with primary reasons and key metrics.",
        "",
    ]
    for _, r in top_red.iterrows():
        lines.append(
            f"- {r['product_id']}: HI {r['health_index']:.2f} | "
            f"Turn {r['turnover_u']:.2f}x | GMROI {r['gmroi']:.2f}x | "
            f"Hold {target_currency}{r['holding_cost_est']:,.0f} — {r['reason']}"
        )
    lines += [
        "",
        "Recommendations:",
        "• Review pricing & promo levers on low-GMROI items.",
        "• Cut reorder quantities or delist persistent slow movers.",
        "• Negotiate costs or reduce lead times on high holding cost items.",
        "",
        "Regards,",
        "Inventory Analytics",
    ]
    summary_text = "\n".join(lines)

st.subheader("Email-Ready Summary (Top 10 🔴)")
st.text_area("Copy & paste into your email client:", value=summary_text, height=260)
st.download_button(
    label="⬇️ Download Email Summary (.txt)",
    data=summary_text.encode("utf-8"),
    file_name="top10_at_risk_summary.txt",
    mime="text/plain",
)

# -------------------------------
# Remedial Action Plan (rules & CSV)
# -------------------------------
st.subheader("1-Click Remedial Action Plan")

def action_plan_row(r) -> dict:
    """
    Simple, transparent heuristics:
    - If GMROI is low (<= p25) and HI < green threshold: suggest price cut.
    - If Turnover is low (<= p25): reduce MOQ/reorder qty.
    - If Holding cost is high (>= p75) OR HI < severe cut: flag reorder hold.
    - Otherwise: monitor / minor adjustments.
    """
    actions = []
    # price suggestion
    suggested_price = r["avg_price"]
    price_action = ""
    if (r["gmroi"] <= p_gmroi_low) and (r["health_index"] < green_thr):
        discount = price_cut_pct
        suggested_price = max(0.0, r["avg_price"] * (1 - discount))
        price_action = f"Cut price by {int(price_cut_pct*100)}% → {target_currency}{suggested_price:,.2f}"

    # moq/reorder suggestion
    moq_action = ""
    if r["turnover_u"] <= p_turn_low:
        moq_action = f"Reduce MOQ/Reorder by {int(moq_reduce_pct*100)}%"

    # hold flag
    hold_flag = False
    hold_reason = ""
    if (r["holding_cost_est"] >= p_hold_high) or (r["health_index"] < red_severity_cut):
        hold_flag = True
        hold_reason = "High holding cost / severe red"

    # build a human-readable suggestion
    if price_action:
        actions.append(price_action)
    if moq_action:
        actions.append(moq_action)
    if hold_flag:
        actions.append("Reorder HOLD (review SKU)")

    if not actions:
        actions.append("Monitor — minor adjustments only")

    return {
        "product_id": r["product_id"],
        "health_index": round(r["health_index"], 3),
        "health_band": r["health_band"],
        "reason": r["reason"],
        "turnover_u": round(r["turnover_u"], 3),
        "gmroi": round(r["gmroi"], 3),
        "holding_cost_est": round(float(r["holding_cost_est"]), 2),
        "avg_price": round(float(r["avg_price"]), 2),
        "avg_unit_cost": round(float(r["avg_unit_cost"]), 2),
        "suggested_price": round(float(suggested_price), 2),
        "price_action": price_action or "—",
        "moq_action": moq_action or "—",
        "reorder_hold": "YES" if hold_flag else "NO",
        "hold_reason": hold_reason or "—",
        "recommended_actions": " | ".join(actions),
    }

# Build plan for either full set or current filtered view
target_for_plan = filtered.copy()
plan_rows = [action_plan_row(r) for _, r in target_for_plan.iterrows()]
plan_df = pd.DataFrame(plan_rows)

# Show and export
st.dataframe(
    plan_df.sort_values(["reorder_hold", "health_index"], ascending=[False, True]),
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    label="⬇️ Download Remedial Action Plan (CSV)",
    data=plan_df.to_csv(index=False).encode("utf-8"),
    file_name="remedial_action_plan.csv",
    mime="text/csv",
)

st.markdown(
    f"""
**Legend**  
🟢 Healthy (≥ {green_thr:0.2f}) | 🟠 Watch (≥ {red_thr:0.2f} & < {green_thr:0.2f}) | 🔴 At Risk (< {red_thr:0.2f})
"""
)

st.subheader("Notes")
st.markdown(
    """
- **Turnover** = units sold ÷ estimated inventory units (7-day avg demand × lead time).  
- **GMROI** = gross profit ÷ estimated inventory value.  
- **Holding cost** = inventory value × annual rate × (period_days / 365).  
- **Health Index** weights: 0.45 turnover, 0.45 GMROI, 0.10 (inverted) holding cost.  
- **Action rules** use quartiles for context (p25/p75) and a severity cutoff for HI. Tune sliders in the sidebar.  
"""
)

st.caption("© Real Analytics 101")
