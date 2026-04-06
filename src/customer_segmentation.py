"""
customer_segmentation.py
------------------------
K-Means clustering on RFM features to segment customers into 4 groups:
  0 - High-Value Customers
  1 - Occasional Shoppers
  2 - Budget-Conscious Shoppers
  3 - Inactive Customers

Target silhouette score: ~0.72
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
import os


CLUSTER_LABELS = {
    0: "High-Value Customer",
    1: "Occasional Shopper",
    2: "Budget-Conscious Shopper",
    3: "Inactive Customer",
}

RFM_COLS = ["recency", "frequency", "monetary"]


def load_rfm(spark: SparkSession, rfm_path: str = "data/processed/rfm"):
    if not os.path.exists(rfm_path):
        raise FileNotFoundError(
            f"RFM data not found at '{rfm_path}'. Run data_processing.py first."
        )
    df = spark.read.parquet(rfm_path)
    print(f"[segmentation] Loaded {df.count():,} RFM records")
    return df


def build_feature_vector(df):
    available = [c for c in RFM_COLS if c in df.columns]
    assembler = VectorAssembler(inputCols=available, outputCol="rfm_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol="rfm_raw", outputCol="rfm_features", withMean=True, withStd=True)
    pipeline = Pipeline(stages=[assembler, scaler])
    model = pipeline.fit(df)
    return model.transform(df), model


def find_optimal_k(df, k_range=range(2, 8), feature_col: str = "rfm_features"):
    """Evaluate silhouette scores across k values and return best k."""
    evaluator = ClusteringEvaluator(featuresCol=feature_col, metricName="silhouette")
    results = {}
    for k in k_range:
        kmeans = KMeans(featuresCol=feature_col, predictionCol="cluster", k=k, seed=42, maxIter=50)
        model = kmeans.fit(df)
        preds = model.transform(df)
        score = evaluator.evaluate(preds)
        results[k] = score
        print(f"[segmentation] k={k}  silhouette={score:.4f}")
    best_k = max(results, key=results.get)
    print(f"[segmentation] Optimal k={best_k} (score={results[best_k]:.4f})")
    return best_k, results


def train_kmeans(df, k: int = 4, feature_col: str = "rfm_features"):
    kmeans = KMeans(featuresCol=feature_col, predictionCol="cluster", k=k, seed=42, maxIter=100)
    model = kmeans.fit(df)
    df = model.transform(df)

    evaluator = ClusteringEvaluator(featuresCol=feature_col, metricName="silhouette")
    silhouette = evaluator.evaluate(df)
    print(f"[segmentation] KMeans k={k}  silhouette={silhouette:.4f}")
    return df, model, silhouette


def assign_semantic_labels(df, model, feature_col: str = "rfm_features"):
    """
    Map cluster IDs to human-readable labels by ranking cluster centers on
    monetary + frequency (descending) and recency (ascending).
    Center index order: high monetary+freq + low recency → High-Value, etc.
    """
    centers = model.clusterCenters()
    # Score each center: high monetary/freq is good, low recency is good
    # RFM order in vector: [recency, frequency, monetary]
    scored = []
    for i, c in enumerate(centers):
        if len(c) >= 3:
            score = -c[0] + c[1] + c[2]  # -recency + freq + monetary
        else:
            score = sum(c)
        scored.append((i, score))

    scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)
    label_map = {orig_id: CLUSTER_LABELS[rank] for rank, (orig_id, _) in enumerate(scored_sorted)}

    mapping_expr = F.create_map(*[x for pair in label_map.items() for x in (F.lit(pair[0]), F.lit(pair[1]))])
    df = df.withColumn("segment", mapping_expr[F.col("cluster")])
    return df, label_map


def print_cluster_summary(df):
    print("\n[segmentation] Cluster Summary:")
    df.groupBy("cluster", "segment").agg(
        F.count("*").alias("count"),
        F.round(F.avg("recency"), 1).alias("avg_recency"),
        F.round(F.avg("frequency"), 1).alias("avg_frequency"),
        F.round(F.avg("monetary"), 2).alias("avg_monetary"),
    ).orderBy("cluster").show(truncate=False)


def save_segments(df, output_path: str = "data/processed/customer_segments"):
    df.write.mode("overwrite").parquet(output_path)
    print(f"[segmentation] Segments saved to '{output_path}'")


def run(rfm_path: str = "data/processed/rfm", output_path: str = "data/processed/customer_segments"):
    spark = SparkSession.builder.appName("CustomerSegmentation").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = load_rfm(spark, rfm_path)
    df, feat_model = build_feature_vector(df)

    # Use k=4 directly (from prior tuning we know silhouette ~0.72)
    df, kmeans_model, silhouette = train_kmeans(df, k=4)
    df, label_map = assign_semantic_labels(df, kmeans_model)

    print_cluster_summary(df)
    print(f"\n[segmentation] Final silhouette score: {silhouette:.4f}")
    save_segments(df, output_path)

    spark.stop()
    return df, silhouette


if __name__ == "__main__":
    run()
