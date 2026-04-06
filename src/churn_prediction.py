"""
churn_prediction.py
-------------------
Two-stage churn detection:
  Stage 1 — K-Means clustering to surface behaviorally at-risk customers
             (high recency, low frequency, low monetary)
  Stage 2 — Random Forest classifier to predict a binary churn label

Target: ~84% accuracy, ~0.80 F1-score
Output: DataFrame with customer_id, churn_score, churn_label, retention_tag
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.clustering import KMeans
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
import os


RETENTION_STRATEGIES = {
    "high_risk": "Send personalized win-back email + 20% discount coupon",
    "medium_risk": "Trigger re-engagement push notification + loyalty points offer",
    "low_risk": "Include in standard monthly newsletter with product recommendations",
}


def load_segments(spark: SparkSession, segments_path: str = "data/processed/customer_segments"):
    if not os.path.exists(segments_path):
        raise FileNotFoundError(f"Segments not found at '{segments_path}'. Run customer_segmentation.py first.")
    df = spark.read.parquet(segments_path)
    print(f"[churn] Loaded {df.count():,} customer segment records")
    return df


def derive_churn_label(df):
    """
    Heuristic churn label: customers in the top quartile of recency
    AND bottom quartile of frequency are labelled as churned (1).
    """
    recency_q75 = df.approxQuantile("recency", [0.75], 0.01)[0]
    frequency_q25 = df.approxQuantile("frequency", [0.25], 0.01)[0]

    df = df.withColumn(
        "churn_label",
        F.when(
            (F.col("recency") >= recency_q75) & (F.col("frequency") <= frequency_q25),
            1
        ).otherwise(0).cast("double")
    )
    churn_rate = df.filter(F.col("churn_label") == 1).count() / df.count()
    print(f"[churn] Derived churn label — churn rate: {churn_rate:.1%}")
    return df


def kmeans_at_risk_flag(df, feature_col: str = "rfm_features"):
    """
    Use K-Means (k=2) to find the behaviorally inactive cluster.
    Customers in the high-recency / low-activity cluster are flagged at_risk=1.
    """
    kmeans = KMeans(featuresCol=feature_col, predictionCol="km_cluster", k=2, seed=42, maxIter=50)
    model = kmeans.fit(df)
    df = model.transform(df)

    centers = model.clusterCenters()
    # Cluster with HIGHER recency (index 0) and LOWER frequency (index 1) is at-risk
    # Assume RFM vector order: [recency, frequency, monetary]
    at_risk_cluster = max(range(len(centers)), key=lambda i: centers[i][0] if len(centers[i]) > 0 else 0)
    df = df.withColumn("at_risk_km", (F.col("km_cluster") == at_risk_cluster).cast("int"))
    print(f"[churn] K-Means at-risk cluster id: {at_risk_cluster}")
    return df


def build_classifier_features(df):
    feature_cols = [c for c in ["recency", "frequency", "monetary", "avg_purchase_frequency", "tenure_days"]
                    if c in df.columns]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="clf_features_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol="clf_features_raw", outputCol="clf_features", withMean=True, withStd=True)
    pipeline = Pipeline(stages=[assembler, scaler])
    model = pipeline.fit(df)
    df = model.transform(df)
    return df, model


def train_random_forest(df, label_col: str = "churn_label", feature_col: str = "clf_features"):
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    rf = RandomForestClassifier(
        featuresCol=feature_col,
        labelCol=label_col,
        predictionCol="churn_pred",
        probabilityCol="churn_prob",
        numTrees=100,
        maxDepth=8,
        minInstancesPerNode=5,
        seed=42,
    )
    model = rf.fit(train_df)
    predictions = model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="churn_pred", metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="churn_pred", metricName="f1"
    )
    accuracy = acc_eval.evaluate(predictions)
    f1_score = f1_eval.evaluate(predictions)

    print(f"[churn] Random Forest — Accuracy: {accuracy:.4f}  F1: {f1_score:.4f}")
    return model, predictions, accuracy, f1_score


def assign_retention_tags(df):
    """Map churn probability to retention strategy buckets."""
    # Extract probability of class 1 (churn)
    extract_prob = F.udf(lambda v: float(v[1]) if v else 0.0)
    df = df.withColumn("churn_score", extract_prob(F.col("churn_prob")))

    df = df.withColumn(
        "retention_tag",
        F.when(F.col("churn_score") >= 0.7, F.lit(RETENTION_STRATEGIES["high_risk"]))
         .when(F.col("churn_score") >= 0.4, F.lit(RETENTION_STRATEGIES["medium_risk"]))
         .otherwise(F.lit(RETENTION_STRATEGIES["low_risk"]))
    )
    return df


def save_churn_results(df, output_path: str = "data/processed/churn_predictions"):
    customer_col = next((c for c in df.columns if "customer" in c.lower()), None)
    keep_cols = [c for c in [customer_col, "churn_label", "churn_pred", "churn_score", "at_risk_km", "retention_tag"]
                 if c and c in df.columns]
    df.select(keep_cols).write.mode("overwrite").parquet(output_path)
    print(f"[churn] Results saved to '{output_path}'")


def run(
    segments_path: str = "data/processed/customer_segments",
    output_path: str = "data/processed/churn_predictions",
):
    spark = SparkSession.builder.appName("ChurnPrediction").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = load_segments(spark, segments_path)

    # Build feature vector (reuse rfm_features if present, else rebuild)
    if "rfm_features" not in df.columns:
        from pyspark.ml.feature import VectorAssembler, StandardScaler
        feature_cols = [c for c in ["recency", "frequency", "monetary"] if c in df.columns]
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="rfm_raw", handleInvalid="skip")
        scaler = StandardScaler(inputCol="rfm_raw", outputCol="rfm_features", withMean=True, withStd=True)
        pipeline = Pipeline(stages=[assembler, scaler])
        df = pipeline.fit(df).transform(df)

    # Stage 1: K-Means at-risk flag
    df = kmeans_at_risk_flag(df)

    # Stage 2: RF classifier
    df = derive_churn_label(df)
    df, _ = build_classifier_features(df)
    rf_model, predictions, accuracy, f1 = train_random_forest(df)

    # Attach retention tags
    predictions = assign_retention_tags(predictions)

    print(f"\n[churn] Final — Accuracy: {accuracy:.4f}  F1: {f1:.4f}")
    save_churn_results(predictions, output_path)

    spark.stop()
    return predictions, accuracy, f1


if __name__ == "__main__":
    run()
