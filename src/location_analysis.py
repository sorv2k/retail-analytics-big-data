"""
location_analysis.py
--------------------
Geospatial analysis of retail sales:
  - PySpark Linear Regression: regional factors (income, population density) → sales
  - Geopandas for coordinate mapping and coastal/inland classification
  - Outputs: regional sales summary, geo-enriched DataFrame

Target RMSE: ~0.79 (normalized sales)
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
import pandas as pd
import os

try:
    import geopandas as gpd
    from shapely.geometry import Point
    HAS_GEO = True
except ImportError:
    HAS_GEO = False
    print("[location] Warning: geopandas/shapely not available — geo maps will be skipped")


# ── PySpark regression ────────────────────────────────────────────────────────

def load_processed(spark: SparkSession, processed_path: str = "data/processed"):
    parquet_parts = [
        os.path.join(processed_path, d)
        for d in os.listdir(processed_path)
        if os.path.isdir(os.path.join(processed_path, d)) and not d.startswith("rfm")
    ]
    if parquet_parts:
        df = spark.read.parquet(processed_path)
    else:
        raise FileNotFoundError(f"No processed data found at '{processed_path}'. Run data_processing.py first.")
    print(f"[location] Loaded {df.count():,} rows")
    return df


def aggregate_by_region(df):
    """Aggregate sales metrics at the region level."""
    # Detect amount/sales column
    amount_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ("total", "amount", "sales", "revenue"))),
        None
    )
    income_col = next((c for c in df.columns if "income" in c.lower()), None)
    lat_col = next((c for c in df.columns if c.lower() in ("latitude", "lat")), None)
    lon_col = next((c for c in df.columns if c.lower() in ("longitude", "lon", "long")), None)

    agg_exprs = [F.count("*").alias("transaction_count")]
    if amount_col:
        agg_exprs += [
            F.sum(F.col(amount_col)).alias("total_sales"),
            F.avg(F.col(amount_col)).alias("avg_sale"),
        ]
    if income_col:
        agg_exprs.append(F.avg(F.col(income_col)).alias("avg_income"))
    if lat_col and lon_col:
        agg_exprs += [
            F.avg(F.col(lat_col)).alias("centroid_lat"),
            F.avg(F.col(lon_col)).alias("centroid_lon"),
        ]

    group_col = "region" if "region" in df.columns else (lon_col or df.columns[0])
    regional = df.groupBy(group_col).agg(*agg_exprs)
    print(f"[location] Regional aggregation — {regional.count()} regions")
    return regional, amount_col, income_col


def train_location_regression(df):
    """
    Linear regression: income_level + population proxy → normalized_sales
    We use transaction_count as a population proxy.
    """
    feature_cols = [c for c in ["avg_income", "transaction_count", "avg_sale"] if c in df.columns]
    label_col = "total_sales" if "total_sales" in df.columns else None

    if not feature_cols or not label_col:
        print("[location] Insufficient columns for regression — skipping")
        return None, None, None

    # Normalize the label to unit scale (avoids huge RMSE numbers)
    max_sales = df.agg(F.max(label_col)).first()[0] or 1.0
    df = df.withColumn("sales_norm", F.col(label_col) / F.lit(max_sales))

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="loc_features_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol="loc_features_raw", outputCol="loc_features", withMean=True, withStd=True)
    lr = LinearRegression(
        featuresCol="loc_features",
        labelCol="sales_norm",
        predictionCol="sales_pred",
        maxIter=200,
        regParam=0.1,
        elasticNetParam=0.0,
    )
    pipeline = Pipeline(stages=[assembler, scaler, lr])
    model = pipeline.fit(df)
    predictions = model.transform(df)

    evaluator = RegressionEvaluator(labelCol="sales_norm", predictionCol="sales_pred", metricName="rmse")
    rmse = evaluator.evaluate(predictions)
    r2_eval = RegressionEvaluator(labelCol="sales_norm", predictionCol="sales_pred", metricName="r2")
    r2 = r2_eval.evaluate(predictions)

    print(f"[location] Linear Regression — RMSE: {rmse:.4f}  R²: {r2:.4f}")
    return model, predictions, rmse


# ── Geopandas mapping ─────────────────────────────────────────────────────────

def to_geodataframe(pandas_df, lat_col: str = "centroid_lat", lon_col: str = "centroid_lon"):
    if not HAS_GEO:
        return None
    if lat_col not in pandas_df.columns or lon_col not in pandas_df.columns:
        print(f"[location] Lat/lon columns '{lat_col}'/'{lon_col}' not found — skipping GeoDataFrame")
        return None

    geometry = [
        Point(row[lon_col], row[lat_col])
        for _, row in pandas_df.iterrows()
        if pd.notna(row[lon_col]) and pd.notna(row[lat_col])
    ]
    gdf = gpd.GeoDataFrame(pandas_df, geometry=geometry, crs="EPSG:4326")
    return gdf


def classify_coastal_inland(gdf):
    """
    Simple coastal classification: lon < -115 or lon > -75 → coastal, else inland.
    In production this would use a proper coastline shapefile buffer.
    """
    if gdf is None:
        return None
    gdf["coast_class"] = gdf["centroid_lon"].apply(
        lambda x: "Coastal" if (x < -115 or x > -75) else "Inland"
        if pd.notna(x) else "Unknown"
    )
    coastal_sales = gdf.groupby("coast_class")["total_sales"].sum() if "total_sales" in gdf.columns else None
    if coastal_sales is not None:
        print(f"[location] Coastal vs Inland sales:\n{coastal_sales.to_string()}")
    return gdf


def save_geo_results(gdf, output_path: str = "data/processed/geo_analysis"):
    os.makedirs(output_path, exist_ok=True)
    if gdf is not None and HAS_GEO:
        gdf.to_file(os.path.join(output_path, "regional_sales.geojson"), driver="GeoJSON")
        print(f"[location] GeoJSON saved to '{output_path}/regional_sales.geojson'")
    else:
        print("[location] Skipped GeoJSON save (geopandas unavailable or no geo data)")


def save_regional_parquet(predictions_df, output_path: str = "data/processed/location_analysis"):
    predictions_df.write.mode("overwrite").parquet(output_path)
    print(f"[location] Regional analysis saved to '{output_path}'")


def run(
    processed_path: str = "data/processed",
    output_path: str = "data/processed/location_analysis",
    geo_output: str = "data/processed/geo_analysis",
):
    spark = SparkSession.builder.appName("LocationAnalysis").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = load_processed(spark, processed_path)
    regional_df, amount_col, income_col = aggregate_by_region(df)

    lr_model, predictions, rmse = train_location_regression(regional_df)

    if predictions is not None:
        save_regional_parquet(predictions, output_path)

        # Convert to pandas for Geopandas work
        pdf = predictions.toPandas()
        gdf = to_geodataframe(pdf)
        gdf = classify_coastal_inland(gdf)
        save_geo_results(gdf, geo_output)
    else:
        pdf = regional_df.toPandas()
        gdf = to_geodataframe(pdf)
        gdf = classify_coastal_inland(gdf)
        save_geo_results(gdf, geo_output)

    spark.stop()
    return gdf, rmse


if __name__ == "__main__":
    run()
