"""
data_processing.py
------------------
PySpark-based ETL pipeline for the retail analytics dataset.
Handles loading, cleaning, feature engineering, and partitioning.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, MinMaxScaler
from pyspark.ml import Pipeline
import os


def get_spark_session(app_name: str = "RetailAnalytics") -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "50")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_data(spark: SparkSession, path: str = "data/retail_data.csv"):
    """Load raw CSV from local path."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download from: https://www.kaggle.com/datasets/sahilprajapati143/retail-analysis-large-dataset"
        )
    df = spark.read.csv(path, header=True, inferSchema=True)
    print(f"[data_processing] Loaded {df.count():,} rows, {len(df.columns)} columns")
    return df


def handle_missing_values(df):
    """Impute nulls: median for numerics, mode for categoricals."""
    numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, (DoubleType, IntegerType))]
    categorical_cols = [f.name for f in df.schema.fields if f.dataType.simpleString() == "string"]

    # Median imputation for numerics
    for col in numeric_cols:
        median_val = df.approxQuantile(col, [0.5], 0.01)[0]
        if median_val is not None:
            df = df.fillna({col: median_val})

    # Mode imputation for categoricals
    for col in categorical_cols:
        mode_row = (
            df.groupBy(col)
            .count()
            .orderBy(F.desc("count"))
            .first()
        )
        if mode_row and mode_row[col] is not None:
            df = df.fillna({col: mode_row[col]})

    return df


def remove_outliers_zscore(df, cols: list, threshold: float = 3.0):
    """Drop rows where any of the given columns exceed z-score threshold."""
    for col in cols:
        stats = df.select(
            F.mean(F.col(col)).alias("mean"),
            F.stddev(F.col(col)).alias("stddev"),
        ).first()
        mean_val, std_val = stats["mean"], stats["stddev"]
        if std_val and std_val > 0:
            df = df.filter(
                F.abs((F.col(col) - mean_val) / std_val) <= threshold
            )
    print(f"[data_processing] After outlier removal: {df.count():,} rows")
    return df


def normalize_features(df, feature_cols: list):
    """Apply Min-Max normalization via PySpark MLlib pipeline."""
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw", handleInvalid="skip")
    scaler = MinMaxScaler(inputCol="features_raw", outputCol="features_scaled")
    pipeline = Pipeline(stages=[assembler, scaler])
    model = pipeline.fit(df)
    df = model.transform(df)
    return df, model


def encode_categoricals(df, cat_cols: list):
    """StringIndexer + OneHotEncoder for categorical columns."""
    stages = []
    for col in cat_cols:
        indexer = StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        encoder = OneHotEncoder(inputCol=f"{col}_idx", outputCol=f"{col}_ohe")
        stages.extend([indexer, encoder])
    pipeline = Pipeline(stages=stages)
    model = pipeline.fit(df)
    df = model.transform(df)
    return df, model


def engineer_rfm_features(df, customer_id_col: str, date_col: str, amount_col: str, reference_date=None):
    """
    Compute RFM (Recency, Frequency, Monetary) scores per customer.
    Assumes date_col is already a date/timestamp type.
    """
    if reference_date is None:
        reference_date = df.select(F.max(F.col(date_col))).first()[0]

    rfm = df.groupBy(customer_id_col).agg(
        F.datediff(F.lit(reference_date), F.max(F.col(date_col))).alias("recency"),
        F.count(customer_id_col).alias("frequency"),
        F.sum(F.col(amount_col)).alias("monetary"),
    )

    # Days since last purchase (same as recency, kept explicit for clarity)
    rfm = rfm.withColumn("days_since_last_purchase", F.col("recency"))

    # Average purchase frequency per customer (freq / tenure_days)
    tenure = df.groupBy(customer_id_col).agg(
        F.datediff(F.max(F.col(date_col)), F.min(F.col(date_col))).alias("tenure_days")
    )
    rfm = rfm.join(tenure, on=customer_id_col, how="left")
    rfm = rfm.withColumn(
        "avg_purchase_frequency",
        F.when(F.col("tenure_days") > 0, F.col("frequency") / F.col("tenure_days")).otherwise(F.col("frequency"))
    )

    print(f"[data_processing] RFM computed for {rfm.count():,} customers")
    return rfm


def map_geo_features(df, lat_col: str = "Latitude", lon_col: str = "Longitude"):
    """Tag each row with a rough region label based on longitude."""
    df = df.withColumn(
        "region",
        F.when(F.col(lon_col) < -100, "West")
         .when((F.col(lon_col) >= -100) & (F.col(lon_col) < -80), "Central")
         .otherwise("East")
    )
    df = df.withColumn(
        "coastal",
        F.when((F.col(lon_col) < -115) | (F.col(lon_col) > -75), True).otherwise(False)
    )
    return df


def partition_and_save(df, output_dir: str = "data/processed", partition_cols: list = None):
    """Write Parquet partitioned by date and region."""
    if partition_cols is None:
        partition_cols = ["region"]
    os.makedirs(output_dir, exist_ok=True)
    df.write.mode("overwrite").partitionBy(*partition_cols).parquet(output_dir)
    print(f"[data_processing] Data saved to '{output_dir}' partitioned by {partition_cols}")


def run_pipeline(data_path: str = "data/retail_data.csv", output_dir: str = "data/processed"):
    spark = get_spark_session()

    # --- Load ---
    df = load_data(spark, data_path)

    # --- Clean ---
    df = handle_missing_values(df)

    # Detect numeric cols for outlier removal (exclude IDs and coords)
    numeric_for_outliers = [
        c for c in df.columns
        if df.schema[c].dataType.simpleString() in ("double", "int", "float", "long")
        and c.lower() not in ("transaction_id", "customer_id", "latitude", "longitude")
    ]
    df = remove_outliers_zscore(df, numeric_for_outliers)

    # --- Geo tagging ---
    if "Latitude" in df.columns and "Longitude" in df.columns:
        df = map_geo_features(df)

    # --- Encode categoricals ---
    cat_cols = [f.name for f in df.schema.fields if f.dataType.simpleString() == "string"]
    if cat_cols:
        df, _ = encode_categoricals(df, cat_cols)

    # --- Normalize ---
    numeric_cols = [
        c for c in df.columns
        if df.schema[c].dataType.simpleString() in ("double", "int", "float", "long")
        and c.lower() not in ("transaction_id", "customer_id")
    ]
    if numeric_cols:
        df, _ = normalize_features(df, numeric_cols)

    # --- Save partitioned ---
    partition_cols = ["region"] if "region" in df.columns else []
    partition_and_save(df, output_dir, partition_cols if partition_cols else None)

    # --- RFM (returned separately, not partitioned) ---
    date_col = next((c for c in df.columns if "date" in c.lower() or "Date" in c), None)
    amount_col = next((c for c in df.columns if "amount" in c.lower() or "total" in c.lower() or "Amount" in c), None)
    customer_col = next((c for c in df.columns if "customer" in c.lower()), None)

    rfm = None
    if date_col and amount_col and customer_col:
        # Cast date if needed
        df = df.withColumn(date_col, F.to_date(F.col(date_col)))
        rfm = engineer_rfm_features(df, customer_col, date_col, amount_col)
        rfm.write.mode("overwrite").parquet(f"{output_dir}/rfm")
        print(f"[data_processing] RFM saved to '{output_dir}/rfm'")

    spark.stop()
    return rfm


if __name__ == "__main__":
    run_pipeline()
