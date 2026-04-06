"""
visualization.py
----------------
All Plotly and Geopandas/Folium chart generation for the retail analytics project.

Charts produced:
  1. Customer segmentation scatter (Age vs Income, coloured by cluster)
  2. Churn prediction bar chart (at-risk vs safe counts)
  3. CLV distribution histogram
  4. Sales forecasting line chart (actual vs predicted)
  5. Geospatial sales heatmap (Plotly Express choropleth / scatter_geo)
  6. Customer density map (Folium)
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

try:
    import folium
    from folium.plugins import HeatMap
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

try:
    import geopandas as gpd
    HAS_GEO = True
except ImportError:
    HAS_GEO = False


OUTPUT_DIR = "data/charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEGMENT_COLORS = {
    "High-Value Customer": "#2ecc71",
    "Occasional Shopper": "#3498db",
    "Budget-Conscious Shopper": "#f39c12",
    "Inactive Customer": "#e74c3c",
}


# ── 1. Customer Segmentation Scatter ─────────────────────────────────────────

def plot_segmentation_scatter(df: pd.DataFrame, age_col: str = "Age", income_col: str = "Income",
                               segment_col: str = "segment") -> go.Figure:
    """Age vs Income scatter plot coloured by customer segment."""
    available_cols = [c for c in [age_col, income_col, segment_col] if c in df.columns]
    if len(available_cols) < 2:
        # Fallback: use first two numeric cols
        numeric = df.select_dtypes(include="number").columns.tolist()
        if len(numeric) >= 2:
            age_col, income_col = numeric[0], numeric[1]
        else:
            raise ValueError("Not enough numeric columns for segmentation scatter plot")

    color_col = segment_col if segment_col in df.columns else None
    fig = px.scatter(
        df,
        x=age_col,
        y=income_col,
        color=color_col,
        color_discrete_map=SEGMENT_COLORS,
        title="Customer Segmentation — Age vs Income",
        labels={age_col: "Age", income_col: "Annual Income ($)", color_col: "Segment"},
        opacity=0.7,
        template="plotly_dark",
        hover_data=[c for c in ["monetary", "frequency", "recency"] if c in df.columns],
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(legend_title_text="Segment", height=500)
    _save_fig(fig, "segmentation_scatter.html")
    return fig


# ── 2. Churn Prediction Bar Chart ────────────────────────────────────────────

def plot_churn_bar(df: pd.DataFrame, churn_col: str = "churn_pred") -> go.Figure:
    """Stacked bar chart: at-risk vs safe customers."""
    if churn_col not in df.columns:
        churn_col = next((c for c in df.columns if "churn" in c.lower()), None)
    if churn_col is None:
        raise ValueError("No churn column found in DataFrame")

    counts = df[churn_col].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    counts["Label"] = counts["Status"].map({0.0: "Safe", 1.0: "At Risk", 0: "Safe", 1: "At Risk"})
    counts["Label"] = counts["Label"].fillna(counts["Status"].astype(str))

    fig = px.bar(
        counts,
        x="Label",
        y="Count",
        color="Label",
        color_discrete_map={"Safe": "#2ecc71", "At Risk": "#e74c3c"},
        title="Churn Prediction — At-Risk vs Safe Customers",
        text="Count",
        template="plotly_dark",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, height=400)
    _save_fig(fig, "churn_bar.html")
    return fig


def plot_churn_score_distribution(df: pd.DataFrame, score_col: str = "churn_score") -> go.Figure:
    """Histogram of churn probability scores."""
    if score_col not in df.columns:
        return None
    fig = px.histogram(
        df,
        x=score_col,
        nbins=40,
        title="Churn Score Distribution",
        labels={score_col: "Churn Probability"},
        color_discrete_sequence=["#e74c3c"],
        template="plotly_dark",
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color="white", annotation_text="Decision Threshold")
    fig.update_layout(height=400)
    _save_fig(fig, "churn_score_dist.html")
    return fig


# ── 3. CLV Distribution Histogram ───────────────────────────────────────────

def plot_clv_histogram(df: pd.DataFrame, clv_col: str = "clv_pred", tier_col: str = "clv_tier") -> go.Figure:
    """CLV distribution histogram, optionally coloured by tier."""
    if clv_col not in df.columns:
        raise ValueError(f"CLV column '{clv_col}' not found")

    color_arg = tier_col if tier_col in df.columns else None
    tier_colors = {
        "Platinum": "#9b59b6",
        "Gold": "#f1c40f",
        "Silver": "#bdc3c7",
        "Bronze": "#e67e22",
    }

    fig = px.histogram(
        df,
        x=clv_col,
        color=color_arg,
        color_discrete_map=tier_colors,
        nbins=50,
        title="Customer Lifetime Value Distribution",
        labels={clv_col: "Predicted CLV ($)"},
        template="plotly_dark",
        barmode="overlay",
        opacity=0.8,
    )
    fig.update_layout(height=450)
    _save_fig(fig, "clv_histogram.html")
    return fig


def plot_clv_revenue_contribution(df: pd.DataFrame, clv_col: str = "clv_pred",
                                   tier_col: str = "clv_tier") -> go.Figure:
    """Pie chart: revenue contribution by CLV tier."""
    if tier_col not in df.columns or clv_col not in df.columns:
        return None
    tier_revenue = df.groupby(tier_col)[clv_col].sum().reset_index()
    tier_revenue.columns = ["Tier", "Revenue"]

    fig = px.pie(
        tier_revenue,
        names="Tier",
        values="Revenue",
        title="Revenue Contribution by CLV Tier",
        color="Tier",
        color_discrete_map={"Platinum": "#9b59b6", "Gold": "#f1c40f", "Silver": "#bdc3c7", "Bronze": "#e67e22"},
        template="plotly_dark",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    _save_fig(fig, "clv_revenue_pie.html")
    return fig


# ── 4. Sales Forecasting Line Chart ─────────────────────────────────────────

def plot_sales_forecast(df: pd.DataFrame, date_col: str = "sale_date",
                         actual_col: str = "daily_sales", pred_col: str = "sales_pred") -> go.Figure:
    """Actual vs predicted sales line chart."""
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found")

    df_sorted = df.sort_values(date_col)

    fig = go.Figure()
    if actual_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df_sorted[date_col], y=df_sorted[actual_col],
            mode="lines", name="Actual Sales",
            line=dict(color="#3498db", width=2),
        ))
    if pred_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df_sorted[date_col], y=df_sorted[pred_col],
            mode="lines", name="Predicted Sales",
            line=dict(color="#e74c3c", width=2, dash="dash"),
        ))

    fig.update_layout(
        title="Sales Forecasting — Actual vs Predicted",
        xaxis_title="Date",
        yaxis_title="Daily Sales ($)",
        template="plotly_dark",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    _save_fig(fig, "sales_forecast.html")
    return fig


def plot_monthly_sales_trend(df: pd.DataFrame, date_col: str = "sale_date",
                              sales_col: str = "daily_sales", region_col: str = "region") -> go.Figure:
    """Monthly aggregated sales trends by region."""
    if date_col not in df.columns or sales_col not in df.columns:
        return None

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["year_month"] = df[date_col].dt.to_period("M").astype(str)

    group_cols = ["year_month"] + ([region_col] if region_col in df.columns else [])
    monthly = df.groupby(group_cols)[sales_col].sum().reset_index()

    color_arg = region_col if region_col in df.columns else None
    fig = px.line(
        monthly,
        x="year_month",
        y=sales_col,
        color=color_arg,
        title="Monthly Sales Trend by Region",
        labels={"year_month": "Month", sales_col: "Total Sales ($)"},
        template="plotly_dark",
    )
    fig.update_xaxes(tickangle=45)
    fig.update_layout(height=450)
    _save_fig(fig, "monthly_sales_trend.html")
    return fig


# ── 5. Geospatial Heatmap (Plotly) ──────────────────────────────────────────

def plot_geo_sales_heatmap(df: pd.DataFrame, lat_col: str = "centroid_lat",
                            lon_col: str = "centroid_lon", size_col: str = "total_sales",
                            color_col: str = "coast_class") -> go.Figure:
    """Scatter map of regional sales volume using Plotly."""
    required = [lat_col, lon_col]
    if not all(c in df.columns for c in required):
        print(f"[viz] Geo columns not available — skipping heatmap")
        return None

    size_arg = size_col if size_col in df.columns else None
    color_arg = color_col if color_col in df.columns else None

    fig = px.scatter_geo(
        df,
        lat=lat_col,
        lon=lon_col,
        size=size_arg,
        color=color_arg,
        hover_name=color_col if color_arg else None,
        hover_data={c: True for c in [size_col, "avg_income", "transaction_count"] if c in df.columns},
        title="Regional Sales Volume Map",
        template="plotly_dark",
        projection="albers usa",
        size_max=40,
    )
    fig.update_layout(height=520)
    _save_fig(fig, "geo_sales_heatmap.html")
    return fig


# ── 6. Folium Customer Density Map ──────────────────────────────────────────

def plot_folium_density_map(df: pd.DataFrame, lat_col: str = "Latitude",
                             lon_col: str = "Longitude", output_name: str = "customer_density.html"):
    """Folium HeatMap of customer density."""
    if not HAS_FOLIUM:
        print("[viz] folium not available — skipping density map")
        return None
    if lat_col not in df.columns or lon_col not in df.columns:
        print(f"[viz] Lat/lon columns not found — skipping folium map")
        return None

    coords = df[[lat_col, lon_col]].dropna().values.tolist()
    m = folium.Map(location=[37.5, -96], zoom_start=4, tiles="CartoDB dark_matter")
    HeatMap(coords, radius=12, blur=15, min_opacity=0.3).add_to(m)

    out_path = os.path.join(OUTPUT_DIR, output_name)
    m.save(out_path)
    print(f"[viz] Folium map saved to '{out_path}'")
    return m


# ── Combined dashboard snapshot ──────────────────────────────────────────────

def plot_overview_dashboard(seg_df: pd.DataFrame = None, churn_df: pd.DataFrame = None,
                             clv_df: pd.DataFrame = None, forecast_df: pd.DataFrame = None) -> go.Figure:
    """2×2 subplot overview."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Customer Segments", "Churn Risk", "CLV Distribution", "Sales Forecast"],
    )

    # Segment scatter
    if seg_df is not None and "recency" in seg_df.columns and "monetary" in seg_df.columns:
        for seg, grp in seg_df.groupby("segment") if "segment" in seg_df.columns else [(None, seg_df)]:
            fig.add_trace(
                go.Scatter(x=grp["recency"], y=grp["monetary"], mode="markers",
                           name=str(seg), marker=dict(size=4, opacity=0.6)),
                row=1, col=1
            )

    # Churn bar
    if churn_df is not None and "churn_pred" in churn_df.columns:
        counts = churn_df["churn_pred"].value_counts()
        fig.add_trace(
            go.Bar(x=["Safe", "At Risk"], y=[counts.get(0, 0), counts.get(1, 0)],
                   marker_color=["#2ecc71", "#e74c3c"], showlegend=False),
            row=1, col=2
        )

    # CLV histogram
    if clv_df is not None and "clv_pred" in clv_df.columns:
        fig.add_trace(
            go.Histogram(x=clv_df["clv_pred"], nbinsx=30, marker_color="#9b59b6",
                         showlegend=False, opacity=0.8),
            row=2, col=1
        )

    # Sales forecast
    if forecast_df is not None and "sale_date" in forecast_df.columns:
        fc = forecast_df.sort_values("sale_date")
        if "daily_sales" in fc.columns:
            fig.add_trace(go.Scatter(x=fc["sale_date"], y=fc["daily_sales"],
                                     line=dict(color="#3498db"), showlegend=False, name="Actual"),
                          row=2, col=2)
        if "sales_pred" in fc.columns:
            fig.add_trace(go.Scatter(x=fc["sale_date"], y=fc["sales_pred"],
                                     line=dict(color="#e74c3c", dash="dash"), showlegend=False, name="Predicted"),
                          row=2, col=2)

    fig.update_layout(template="plotly_dark", height=800, title_text="Retail Analytics Overview")
    _save_fig(fig, "overview_dashboard.html")
    return fig


# ── Utility ──────────────────────────────────────────────────────────────────

def _save_fig(fig: go.Figure, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.write_html(path)
    print(f"[viz] Saved chart → '{path}'")
