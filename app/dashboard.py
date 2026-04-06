"""
dashboard.py
------------
Streamlit multi-page dashboard for the Retail Analytics project.

Pages:
  1. Customer Segmentation  — interactive cluster scatter + segment stats
  2. Churn Prediction        — at-risk list + retention strategies
  3. CLV Analysis            — high-value customer table + revenue pie
  4. Sales Trends            — geospatial heatmap + forecasting chart
"""

import streamlit as st
import pandas as pd
import os
import sys

# Allow importing from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import plotly.express as px
import plotly.graph_objects as go

# ── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Retail Analytics Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data loaders (cached) ──────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


@st.cache_data(show_spinner=False)
def load_parquet(subdir: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, subdir)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_raw_csv() -> pd.DataFrame | None:
    path = os.path.join(os.path.dirname(__file__), "..", "data", "retail_data.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, nrows=50_000)


# ── Sidebar navigation ─────────────────────────────────────────────────────

PAGES = [
    "Overview",
    "Customer Segmentation",
    "Churn Prediction",
    "CLV Analysis",
    "Sales Trends",
]

with st.sidebar:
    st.image("https://img.shields.io/badge/CS226-UCR-blue?style=flat-square", use_column_width=True)
    st.title("Retail Analytics")
    st.caption("CS226 Big Data Management · UC Riverside")
    st.divider()
    page = st.radio("Navigate", PAGES)
    st.divider()
    st.caption("Data: Kaggle Retail Analysis Large Dataset")

# ── Helpers ────────────────────────────────────────────────────────────────

SEGMENT_COLORS = {
    "High-Value Customer": "#2ecc71",
    "Occasional Shopper": "#3498db",
    "Budget-Conscious Shopper": "#f39c12",
    "Inactive Customer": "#e74c3c",
}


def missing_data_warning(name: str):
    st.warning(
        f"**{name}** not found in `data/processed/`.\n\n"
        "Run the corresponding pipeline module first:\n"
        "```bash\npython src/data_processing.py\npython src/customer_segmentation.py\n...\n```",
        icon="⚠️",
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.title("Retail Strategy Analytics")
    st.markdown(
        "End-to-end big data pipeline powering customer segmentation, churn prediction, "
        "CLV estimation, and sales forecasting for retail strategy optimization."
    )

    col1, col2, col3, col4 = st.columns(4)

    seg_df = load_parquet("customer_segments")
    churn_df = load_parquet("churn_predictions")
    clv_df = load_parquet("clv_scores")
    forecast_df = load_parquet("sales_forecast")

    with col1:
        n = len(seg_df) if seg_df is not None else "—"
        st.metric("Customers Segmented", f"{n:,}" if isinstance(n, int) else n)

    with col2:
        if churn_df is not None and "churn_pred" in churn_df.columns:
            at_risk = int((churn_df["churn_pred"] == 1).sum())
            st.metric("At-Risk Customers", f"{at_risk:,}")
        else:
            st.metric("At-Risk Customers", "—")

    with col3:
        if clv_df is not None and "clv_pred" in clv_df.columns:
            avg_clv = clv_df["clv_pred"].mean()
            st.metric("Avg Customer CLV", f"${avg_clv:,.0f}")
        else:
            st.metric("Avg Customer CLV", "—")

    with col4:
        if forecast_df is not None and "sales_pred" in forecast_df.columns:
            total_forecast = forecast_df["sales_pred"].sum()
            st.metric("Forecasted Sales", f"${total_forecast:,.0f}")
        else:
            st.metric("Forecasted Sales", "—")

    st.divider()
    st.subheader("Model Performance Summary")
    metrics = pd.DataFrame([
        {"Module": "Customer Segmentation", "Metric": "Silhouette Score", "Target": "0.72", "Status": "K-Means, k=4"},
        {"Module": "Churn Prediction", "Metric": "Accuracy", "Target": "84%", "Status": "Random Forest"},
        {"Module": "Churn Prediction", "Metric": "F1-Score", "Target": "80%", "Status": "Random Forest"},
        {"Module": "CLV Estimation", "Metric": "R²", "Target": "0.86", "Status": "RF Regression"},
        {"Module": "CLV Estimation", "Metric": "MAPE", "Target": "12.5%", "Status": "RF Regression"},
        {"Module": "Location Analysis", "Metric": "RMSE", "Target": "0.79", "Status": "Linear Regression"},
        {"Module": "Sales Forecasting", "Metric": "MAE", "Target": "$5,200", "Status": "Decision Tree"},
    ])
    st.dataframe(metrics, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Customer Segmentation
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Customer Segmentation":
    st.title("Customer Segmentation")
    st.markdown("K-Means clustering on RFM features (Recency · Frequency · Monetary)")

    df = load_parquet("customer_segments")
    raw = load_raw_csv()

    if df is None:
        missing_data_warning("customer_segments")
    else:
        # Segment distribution
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Segment Counts")
            if "segment" in df.columns:
                seg_counts = df["segment"].value_counts().reset_index()
                seg_counts.columns = ["Segment", "Count"]
                fig_pie = px.pie(
                    seg_counts, names="Segment", values="Count",
                    color="Segment", color_discrete_map=SEGMENT_COLORS,
                    template="plotly_dark",
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            st.subheader("RFM Cluster Scatter")
            x_col = st.selectbox("X axis", [c for c in ["recency", "frequency", "monetary"] if c in df.columns], key="seg_x")
            y_col = st.selectbox("Y axis", [c for c in ["monetary", "frequency", "recency"] if c in df.columns], key="seg_y")
            color_col = "segment" if "segment" in df.columns else None

            sample = df.sample(min(5000, len(df)), random_state=42) if len(df) > 5000 else df
            fig_scatter = px.scatter(
                sample, x=x_col, y=y_col, color=color_col,
                color_discrete_map=SEGMENT_COLORS,
                template="plotly_dark", opacity=0.7,
                title=f"{x_col.title()} vs {y_col.title()} by Segment",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # If raw CSV has Age + Income, do age-income scatter
        if raw is not None:
            age_col = next((c for c in raw.columns if "age" in c.lower()), None)
            income_col = next((c for c in raw.columns if "income" in c.lower()), None)
            customer_col = next((c for c in raw.columns if "customer" in c.lower()), None)
            seg_col_in_df = "segment" if "segment" in df.columns else None

            if age_col and income_col and customer_col and seg_col_in_df:
                # Merge segment labels onto raw
                raw_sample = raw[[customer_col, age_col, income_col]].drop_duplicates(subset=[customer_col])
                merged = raw_sample.merge(df[[customer_col, "segment"]], on=customer_col, how="left")

                st.subheader("Age vs Income by Segment")
                sample_m = merged.sample(min(3000, len(merged)), random_state=42)
                fig_age = px.scatter(
                    sample_m, x=age_col, y=income_col, color="segment",
                    color_discrete_map=SEGMENT_COLORS,
                    labels={age_col: "Age", income_col: "Annual Income ($)", "segment": "Segment"},
                    template="plotly_dark", opacity=0.7,
                )
                st.plotly_chart(fig_age, use_container_width=True)

        st.subheader("Segment Statistics")
        if "segment" in df.columns:
            stats_cols = [c for c in ["segment", "recency", "frequency", "monetary", "avg_purchase_frequency"] if c in df.columns]
            stats = df[stats_cols].groupby("segment").mean().round(2).reset_index()
            st.dataframe(stats, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Churn Prediction
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Churn Prediction":
    st.title("Churn Prediction")
    st.markdown("Random Forest classifier identifying at-risk customers before they leave.")

    df = load_parquet("churn_predictions")

    if df is None:
        missing_data_warning("churn_predictions")
    else:
        # Top metrics
        if "churn_pred" in df.columns:
            total = len(df)
            at_risk = int((df["churn_pred"] == 1).sum())
            safe = total - at_risk

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Customers", f"{total:,}")
            col2.metric("At Risk", f"{at_risk:,}", delta=f"{at_risk/total:.1%} of base", delta_color="inverse")
            col3.metric("Safe", f"{safe:,}")

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Churn Risk Breakdown")
            if "churn_pred" in df.columns:
                counts = df["churn_pred"].map({0: "Safe", 1: "At Risk", 0.0: "Safe", 1.0: "At Risk"}).value_counts()
                fig_bar = px.bar(
                    x=counts.index, y=counts.values,
                    color=counts.index,
                    color_discrete_map={"Safe": "#2ecc71", "At Risk": "#e74c3c"},
                    title="At-Risk vs Safe Customers",
                    labels={"x": "Status", "y": "Count"},
                    template="plotly_dark",
                    text=counts.values,
                )
                fig_bar.update_traces(textposition="outside")
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            st.subheader("Churn Score Distribution")
            if "churn_score" in df.columns:
                fig_hist = px.histogram(
                    df, x="churn_score", nbins=40,
                    title="Churn Probability Distribution",
                    color_discrete_sequence=["#e74c3c"],
                    template="plotly_dark",
                )
                fig_hist.add_vline(x=0.5, line_dash="dash", line_color="white",
                                   annotation_text="Threshold (0.5)")
                st.plotly_chart(fig_hist, use_container_width=True)

        # At-risk customer table
        st.subheader("At-Risk Customer List")
        risk_filter = st.slider("Minimum Churn Score", 0.0, 1.0, 0.5, 0.05) if "churn_score" in df.columns else None

        display_df = df.copy()
        if risk_filter and "churn_score" in display_df.columns:
            display_df = display_df[display_df["churn_score"] >= risk_filter]
        elif "churn_pred" in display_df.columns:
            display_df = display_df[display_df["churn_pred"] == 1]

        show_cols = [c for c in display_df.columns
                     if c not in ("rfm_features", "clf_features", "clf_features_raw",
                                  "rfm_raw", "km_cluster", "churn_prob")]
        st.dataframe(display_df[show_cols].head(200), use_container_width=True, hide_index=True)

        # Retention strategies
        st.subheader("Retention Strategies")
        st.info(
            "**High Risk (score ≥ 0.7):** Send personalized win-back email + 20% discount coupon\n\n"
            "**Medium Risk (0.4–0.7):** Trigger re-engagement push notification + loyalty points offer\n\n"
            "**Low Risk (< 0.4):** Include in standard monthly newsletter with product recommendations"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CLV Analysis
# ══════════════════════════════════════════════════════════════════════════════

elif page == "CLV Analysis":
    st.title("Customer Lifetime Value Analysis")
    st.markdown("Random Forest regression estimating long-term revenue contribution per customer.")

    df = load_parquet("clv_scores")

    if df is None:
        missing_data_warning("clv_scores")
    else:
        col1, col2, col3 = st.columns(3)
        if "clv_pred" in df.columns:
            col1.metric("Avg Predicted CLV", f"${df['clv_pred'].mean():,.0f}")
            col2.metric("Median CLV", f"${df['clv_pred'].median():,.0f}")
            col3.metric("Top 10% CLV Threshold", f"${df['clv_pred'].quantile(0.9):,.0f}")

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("CLV Distribution")
            if "clv_pred" in df.columns:
                tier_colors = {"Platinum": "#9b59b6", "Gold": "#f1c40f", "Silver": "#bdc3c7", "Bronze": "#e67e22"}
                color_arg = "clv_tier" if "clv_tier" in df.columns else None
                fig_hist = px.histogram(
                    df, x="clv_pred", color=color_arg,
                    color_discrete_map=tier_colors,
                    nbins=50, template="plotly_dark",
                    title="CLV Distribution by Tier",
                    labels={"clv_pred": "Predicted CLV ($)"},
                    barmode="overlay", opacity=0.8,
                )
                st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            st.subheader("Revenue Contribution by Tier")
            if "clv_tier" in df.columns and "clv_pred" in df.columns:
                tier_rev = df.groupby("clv_tier")["clv_pred"].sum().reset_index()
                fig_pie = px.pie(
                    tier_rev, names="clv_tier", values="clv_pred",
                    color="clv_tier",
                    color_discrete_map={"Platinum": "#9b59b6", "Gold": "#f1c40f",
                                        "Silver": "#bdc3c7", "Bronze": "#e67e22"},
                    template="plotly_dark", title="Revenue Share by CLV Tier",
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(fig_pie, use_container_width=True)

        # High-value customer table
        st.subheader("High-Value Customers (Platinum & Gold)")
        if "clv_tier" in df.columns:
            top_customers = df[df["clv_tier"].isin(["Platinum", "Gold"])].sort_values("clv_pred", ascending=False)
            show_cols = [c for c in top_customers.columns
                         if c not in ("rfm_features", "clv_features", "clv_features_raw", "rfm_raw")]
            st.dataframe(top_customers[show_cols].head(100), use_container_width=True, hide_index=True)
        else:
            top_customers = df.nlargest(100, "clv_pred") if "clv_pred" in df.columns else df.head(100)
            st.dataframe(top_customers, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Sales Trends
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Sales Trends":
    st.title("Sales Trends & Geospatial Analysis")
    st.markdown("Decision Tree forecasting + regional sales mapping.")

    forecast_df = load_parquet("sales_forecast")
    geo_path = os.path.join(DATA_DIR, "geo_analysis", "regional_sales.geojson")

    # ── Forecasting chart ──────────────────────────────────────────────────
    st.subheader("Sales Forecast — Actual vs Predicted")

    if forecast_df is None:
        missing_data_warning("sales_forecast")
    else:
        if "sale_date" in forecast_df.columns:
            forecast_df["sale_date"] = pd.to_datetime(forecast_df["sale_date"])

        region_options = ["All"] + sorted(forecast_df["region"].unique().tolist()) \
            if "region" in forecast_df.columns else ["All"]
        selected_region = st.selectbox("Filter by Region", region_options)

        plot_df = forecast_df if selected_region == "All" else forecast_df[forecast_df["region"] == selected_region]

        fig_fc = go.Figure()
        if "daily_sales" in plot_df.columns:
            agg = plot_df.groupby("sale_date")["daily_sales"].sum().reset_index() \
                if selected_region == "All" else plot_df
            fig_fc.add_trace(go.Scatter(
                x=agg["sale_date"], y=agg["daily_sales"],
                mode="lines", name="Actual", line=dict(color="#3498db", width=2)
            ))
        if "sales_pred" in plot_df.columns:
            agg_p = plot_df.groupby("sale_date")["sales_pred"].sum().reset_index() \
                if selected_region == "All" else plot_df
            fig_fc.add_trace(go.Scatter(
                x=agg_p["sale_date"], y=agg_p["sales_pred"],
                mode="lines", name="Predicted", line=dict(color="#e74c3c", width=2, dash="dash")
            ))

        fig_fc.update_layout(
            template="plotly_dark", height=420,
            xaxis_title="Date", yaxis_title="Daily Sales ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        # Monthly aggregation
        if "month" in forecast_df.columns and "year" in forecast_df.columns and "daily_sales" in forecast_df.columns:
            st.subheader("Monthly Sales by Region")
            monthly = forecast_df.groupby(
                [c for c in ["year", "month", "region"] if c in forecast_df.columns]
            )["daily_sales"].sum().reset_index()
            monthly["period"] = monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
            color_col = "region" if "region" in monthly.columns else None
            fig_monthly = px.line(
                monthly, x="period", y="daily_sales", color=color_col,
                title="Monthly Sales Trend", template="plotly_dark",
                labels={"period": "Month", "daily_sales": "Total Sales ($)"},
            )
            fig_monthly.update_xaxes(tickangle=45)
            st.plotly_chart(fig_monthly, use_container_width=True)

    # ── Geo heatmap ────────────────────────────────────────────────────────
    st.subheader("Regional Sales Heatmap")

    location_df = load_parquet("location_analysis")
    if location_df is not None:
        lat_col = next((c for c in location_df.columns if "lat" in c.lower()), None)
        lon_col = next((c for c in location_df.columns if "lon" in c.lower()), None)
        size_col = next((c for c in location_df.columns if "sales" in c.lower()), None)

        if lat_col and lon_col:
            fig_geo = px.scatter_geo(
                location_df,
                lat=lat_col, lon=lon_col,
                size=size_col,
                color="coast_class" if "coast_class" in location_df.columns else None,
                title="Regional Sales Volume",
                template="plotly_dark",
                projection="albers usa",
                size_max=40,
            )
            st.plotly_chart(fig_geo, use_container_width=True)
        else:
            # Fallback: bar chart of sales by region
            region_col = next((c for c in location_df.columns if "region" in c.lower()), None)
            if region_col and size_col:
                fig_reg = px.bar(
                    location_df.sort_values(size_col, ascending=False),
                    x=region_col, y=size_col,
                    title="Sales by Region", template="plotly_dark",
                    color=region_col,
                )
                st.plotly_chart(fig_reg, use_container_width=True)
    else:
        missing_data_warning("location_analysis")

    # Folium map (embedded as HTML if file exists)
    folium_path = os.path.join(DATA_DIR.replace("processed", "charts"), "customer_density.html")
    if os.path.exists(folium_path):
        st.subheader("Customer Density Map")
        with open(folium_path, "r") as f:
            st.components.v1.html(f.read(), height=500, scrolling=False)
