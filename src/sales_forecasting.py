"""
sales_forecasting.py
--------------------
Time-series sales forecasting using PySpark MLlib Decision Tree Regressor.

Features:
  - Day of week, month, quarter, year (cyclical encoding)
  - Lagged sales features (lag-7, lag-14, lag-28)
  - Rolling averages (7-day, 30-day)
  - Is-promotion flag (week-of-month heuristic)
  - Region one-hot encoding

Target MAE: ~$5,200
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.regression import DecisionTreeRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml import Pipeline
import os


def load_raw(spark: SparkSession, processed_path: str = "data/processed"):
    df = spark.read.parquet(processed_path)
    print(f"[forecast] Loaded {df.count():,} rows")
    return df


def detect_columns(df):
    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    amount_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ("total", "amount", "sales", "revenue"))),
        None
    )
    region_col = "region" if "region" in df.columns else None
    return date_col, amount_col, region_col


def build_daily_sales(df, date_col: str, amount_col: str, region_col: str = None):
    """Aggregate to daily sales per region."""
    group_cols = [F.to_date(F.col(date_col)).alias("sale_date")]
    if region_col:
        group_cols.append(F.col(region_col))

    agg_exprs = [F.sum(F.col(amount_col)).alias("daily_sales"), F.count("*").alias("tx_count")]
    daily = df.groupBy(*group_cols).agg(*agg_exprs).orderBy("sale_date")
    print(f"[forecast] Daily aggregation: {daily.count()} date-region rows")
    return daily


def add_time_features(df, date_col: str = "sale_date"):
    df = (
        df
        .withColumn("day_of_week", F.dayofweek(F.col(date_col)))
        .withColumn("day_of_month", F.dayofmonth(F.col(date_col)))
        .withColumn("month", F.month(F.col(date_col)))
        .withColumn("quarter", F.quarter(F.col(date_col)))
        .withColumn("year", F.year(F.col(date_col)))
        # Cyclical encoding for day_of_week and month
        .withColumn("dow_sin", F.sin(2 * 3.14159 * F.col("day_of_week") / 7))
        .withColumn("dow_cos", F.cos(2 * 3.14159 * F.col("day_of_week") / 7))
        .withColumn("month_sin", F.sin(2 * 3.14159 * F.col("month") / 12))
        .withColumn("month_cos", F.cos(2 * 3.14159 * F.col("month") / 12))
        # Is promotion: rough heuristic — last week of month
        .withColumn("is_promo", (F.col("day_of_month") >= 24).cast("int"))
        # Is weekend
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
    )
    return df


def add_lag_features(df, region_col: str = None, label_col: str = "daily_sales"):
    """Add lag and rolling window features."""
    partition_cols = [region_col] if region_col else []
    window_spec = Window.partitionBy(*partition_cols).orderBy("sale_date")

    for lag in [7, 14, 28]:
        df = df.withColumn(f"lag_{lag}", F.lag(label_col, lag).over(window_spec))

    # Rolling means
    for window_size in [7, 30]:
        rolling_w = window_spec.rowsBetween(-window_size, -1)
        df = df.withColumn(f"roll_mean_{window_size}", F.avg(label_col).over(rolling_w))

    # Drop rows with nulls from lag features
    lag_cols = [f"lag_{l}" for l in [7, 14, 28]] + ["roll_mean_7", "roll_mean_30"]
    df = df.dropna(subset=lag_cols)
    print(f"[forecast] After lag features: {df.count()} rows")
    return df


def encode_region(df, region_col: str = "region"):
    if region_col not in df.columns:
        return df, []
    indexer = StringIndexer(inputCol=region_col, outputCol="region_idx", handleInvalid="keep")
    encoder = OneHotEncoder(inputCol="region_idx", outputCol="region_ohe")
    pipeline = Pipeline(stages=[indexer, encoder])
    df = pipeline.fit(df).transform(df)
    return df, ["region_ohe"]


def build_feature_vector(df, region_col: str = None):
    numeric_features = [
        "dow_sin", "dow_cos", "month_sin", "month_cos",
        "quarter", "year", "is_promo", "is_weekend", "tx_count",
        "lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_30",
    ]
    available = [c for c in numeric_features if c in df.columns]

    ohe_features = []
    if region_col and "region_ohe" in df.columns:
        ohe_features = ["region_ohe"]

    all_features = available + ohe_features
    assembler = VectorAssembler(inputCols=all_features, outputCol="forecast_features", handleInvalid="skip")
    df = assembler.transform(df)
    return df, all_features


def train_decision_tree(df, label_col: str = "daily_sales", feature_col: str = "forecast_features"):
    # Chronological split: last 20% of dates as test
    date_split = df.approxQuantile("day_of_month", [0.8], 0.01)
    # Use year/month for proper temporal split
    all_dates = df.select("sale_date").orderBy("sale_date")
    total = all_dates.count()
    cutoff_row = all_dates.limit(int(total * 0.8)).orderBy(F.desc("sale_date")).first()
    cutoff_date = cutoff_row["sale_date"] if cutoff_row else None

    if cutoff_date:
        train_df = df.filter(F.col("sale_date") <= cutoff_date)
        test_df = df.filter(F.col("sale_date") > cutoff_date)
    else:
        train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    dt = DecisionTreeRegressor(
        featuresCol=feature_col,
        labelCol=label_col,
        predictionCol="sales_pred",
        maxDepth=8,
        minInstancesPerNode=5,
    )
    model = dt.fit(train_df)
    predictions = model.transform(test_df)

    mae_eval = RegressionEvaluator(labelCol=label_col, predictionCol="sales_pred", metricName="mae")
    rmse_eval = RegressionEvaluator(labelCol=label_col, predictionCol="sales_pred", metricName="rmse")

    mae = mae_eval.evaluate(predictions)
    rmse = rmse_eval.evaluate(predictions)
    print(f"[forecast] Decision Tree — MAE: ${mae:,.2f}  RMSE: ${rmse:,.2f}")
    return model, predictions, mae, rmse


def forecast_future(model, df, spark: SparkSession, periods: int = 30, region_col: str = None):
    """
    Naively extend the last known date forward by `periods` days.
    Uses last available lag/rolling values as seed.
    In production you'd roll this iteratively; here we produce a static forward frame.
    """
    from datetime import timedelta, date

    last_row = df.orderBy(F.desc("sale_date")).first()
    last_date = last_row["sale_date"]

    future_dates = [last_date + timedelta(days=i + 1) for i in range(periods)]
    regions = [r["region"] for r in df.select("region").distinct().collect()] if region_col else [None]

    rows = []
    for d in future_dates:
        for reg in regions:
            row = {
                "sale_date": d,
                "day_of_week": d.weekday() + 1,
                "day_of_month": d.day,
                "month": d.month,
                "quarter": (d.month - 1) // 3 + 1,
                "year": d.year,
                "dow_sin": __import__("math").sin(2 * 3.14159 * (d.weekday() + 1) / 7),
                "dow_cos": __import__("math").cos(2 * 3.14159 * (d.weekday() + 1) / 7),
                "month_sin": __import__("math").sin(2 * 3.14159 * d.month / 12),
                "month_cos": __import__("math").cos(2 * 3.14159 * d.month / 12),
                "is_promo": int(d.day >= 24),
                "is_weekend": int(d.weekday() in (5, 6)),
                "tx_count": last_row["tx_count"] if "tx_count" in last_row else 100,
                "lag_7": last_row["daily_sales"] if "daily_sales" in last_row else 0.0,
                "lag_14": last_row["daily_sales"] if "daily_sales" in last_row else 0.0,
                "lag_28": last_row["daily_sales"] if "daily_sales" in last_row else 0.0,
                "roll_mean_7": last_row["daily_sales"] if "daily_sales" in last_row else 0.0,
                "roll_mean_30": last_row["daily_sales"] if "daily_sales" in last_row else 0.0,
            }
            if reg:
                row["region"] = reg
            rows.append(row)

    future_df = spark.createDataFrame(rows)
    return future_df


def save_forecast(predictions, output_path: str = "data/processed/sales_forecast"):
    keep_cols = [c for c in ["sale_date", "region", "daily_sales", "sales_pred", "month", "year"]
                 if c in predictions.columns]
    predictions.select(keep_cols).write.mode("overwrite").parquet(output_path)
    print(f"[forecast] Forecast saved to '{output_path}'")


def run(
    processed_path: str = "data/processed",
    output_path: str = "data/processed/sales_forecast",
):
    spark = SparkSession.builder.appName("SalesForecasting").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = load_raw(spark, processed_path)
    date_col, amount_col, region_col = detect_columns(df)

    if not date_col or not amount_col:
        print("[forecast] Could not detect date/amount columns. Exiting.")
        spark.stop()
        return None, None, None

    # Cast date
    df = df.withColumn(date_col, F.to_date(F.col(date_col)))

    daily = build_daily_sales(df, date_col, amount_col, region_col)
    daily = add_time_features(daily, date_col="sale_date")
    daily = add_lag_features(daily, region_col=region_col)

    if region_col:
        daily, _ = encode_region(daily, region_col)

    daily, feature_names = build_feature_vector(daily, region_col)
    print(f"[forecast] Features: {feature_names}")

    model, predictions, mae, rmse = train_decision_tree(daily)

    print(f"\n[forecast] Final — MAE: ${mae:,.2f}  RMSE: ${rmse:,.2f}")
    save_forecast(predictions, output_path)

    spark.stop()
    return predictions, mae, rmse


if __name__ == "__main__":
    run()
