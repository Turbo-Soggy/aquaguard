"""
AquaGuard - Water Quality Dataset Generator and S3 Uploader

Generates realistic synthetic water quality sensor data and uploads
to AWS S3 for ingestion into the cloud analytics pipeline.

Features: pH, Hardness, Solids, Chloramines, Sulfate,
          Conductivity, Organic Carbon, Trihalomethanes, Turbidity
Target:   Potability (0 = not potable, 1 = potable)
"""

import os
import json
import logging
import argparse
import numpy as np
import pandas as pd
import boto3
from datetime import datetime, timedelta
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DISTRIBUTIONS = {
    "ph":               {"potable": (7.2, 0.5),  "non_potable": (6.0, 1.2)},
    "hardness":         {"potable": (185, 30),    "non_potable": (210, 45)},
    "solids":           {"potable": (14000, 3000),"non_potable": (22000, 6000)},
    "chloramines":      {"potable": (3.2, 0.8),   "non_potable": (5.5, 1.5)},
    "sulfate":          {"potable": (300, 50),     "non_potable": (380, 70)},
    "conductivity":     {"potable": (350, 60),     "non_potable": (480, 90)},
    "organic_carbon":   {"potable": (13, 3),       "non_potable": (19, 5)},
    "trihalomethanes":  {"potable": (55, 15),      "non_potable": (85, 20)},
    "turbidity":        {"potable": (2.5, 0.8),    "non_potable": (4.8, 1.5)},
}

WHO_THRESHOLDS = {
    "ph":              (6.5, 8.5),
    "chloramines":     (0,   4.0),
    "trihalomethanes": (0,   80),
    "turbidity":       (0,   4.0),
}


def generate_water_quality_records(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic water quality sensor readings."""
    rng = np.random.default_rng(seed)
    records = []

    base_time = datetime.utcnow() - timedelta(days=30)

    for i in range(n_samples):
        potable = int(rng.random() > 0.40)
        label = "potable" if potable else "non_potable"

        row = {
            "record_id": f"WQ-{i:07d}",
            "timestamp": (base_time + timedelta(minutes=i * 8.64)).isoformat() + "Z",
            "sensor_id": f"SENSOR-{rng.integers(1, 21):03d}",
            "zone": f"ZONE-{rng.integers(1, 6):02d}",
        }
        for feat, dists in FEATURE_DISTRIBUTIONS.items():
            mu, sigma = dists[label]
            value = rng.normal(mu, sigma)
            row[feat] = round(float(np.clip(value, 0, None)), 4)

        row["potability"] = potable
        row["anomaly_score"] = round(
            float(
                abs(row["ph"] - 7.0) / 1.5
                + max(0, row["turbidity"] - 4.0) / 2.0
                + max(0, row["trihalomethanes"] - 80) / 20.0
            ),
            4,
        )
        row["data_quality"] = "GOOD" if rng.random() > 0.05 else "SENSOR_ERROR"
        records.append(row)

    df = pd.DataFrame(records)
    logger.info("Generated %d records (%d potable, %d non-potable)",
                n_samples,
                df["potability"].sum(),
                (df["potability"] == 0).sum())
    return df


def introduce_drift(df: pd.DataFrame, drift_fraction: float = 0.05) -> pd.DataFrame:
    """Inject a concept-drift window to simulate contamination events."""
    n = len(df)
    start = int(n * 0.60)
    end = start + int(n * drift_fraction)
    df.loc[start:end, "turbidity"] *= 2.2
    df.loc[start:end, "trihalomethanes"] *= 1.8
    df.loc[start:end, "potability"] = 0
    df.loc[start:end, "anomaly_score"] += 3.0
    logger.info("Injected contamination drift in rows %d–%d", start, end)
    return df


def split_and_save_locally(df: pd.DataFrame, out_dir: str = "data") -> dict:
    """Save train/val/test CSV splits locally."""
    from sklearn.model_selection import train_test_split

    train_val, test = train_test_split(df, test_size=0.10, random_state=42,
                                       stratify=df["potability"])
    train, val = train_test_split(train_val, test_size=0.111, random_state=42,
                                  stratify=train_val["potability"])

    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for split_name, split_df in [("full", df), ("train", train),
                                  ("val", val), ("test", test)]:
        path = os.path.join(out_dir, f"water_quality_{split_name}.csv")
        split_df.to_csv(path, index=False)
        paths[split_name] = path
        logger.info("Saved %s → %s (%d rows)", split_name, path, len(split_df))

    return paths


def upload_to_s3(local_paths: dict, bucket: str, prefix: str = "water-quality/raw/",
                  region: str = "us-east-1") -> dict:
    """Upload dataset splits to AWS S3."""
    s3 = boto3.client("s3", region_name=region)
    s3_uris = {}

    # Ensure bucket exists
    try:
        s3.head_bucket(Bucket=bucket)
        logger.info("Using existing bucket: %s", bucket)
    except ClientError:
        logger.info("Creating bucket: %s", bucket)
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region}
            )
        s3.put_bucket_versioning(
            Bucket=bucket,
            VersioningConfiguration={"Status": "Enabled"}
        )

    date_prefix = datetime.utcnow().strftime("%Y/%m/%d")
    for split_name, local_path in local_paths.items():
        s3_key = f"{prefix}{date_prefix}/{os.path.basename(local_path)}"
        s3.upload_file(local_path, bucket, s3_key,
                       ExtraArgs={"Metadata": {
                           "split": split_name,
                           "generated_at": datetime.utcnow().isoformat(),
                           "project": "aquaguard"
                       }})
        s3_uri = f"s3://{bucket}/{s3_key}"
        s3_uris[split_name] = s3_uri
        logger.info("Uploaded %s → %s", split_name, s3_uri)

    return s3_uris


def stream_to_kinesis(df: pd.DataFrame, stream_name: str,
                       region: str = "us-east-1", batch_size: int = 500) -> None:
    """Stream records to AWS Kinesis Data Streams for real-time ingestion."""
    kinesis = boto3.client("kinesis", region_name=region)
    records = df.tail(batch_size).to_dict("records")

    kinesis_records = [
        {
            "Data": json.dumps(r, default=str).encode("utf-8"),
            "PartitionKey": r.get("sensor_id", "DEFAULT")
        }
        for r in records
    ]

    response = kinesis.put_records(Records=kinesis_records, StreamName=stream_name)
    failed = response.get("FailedRecordCount", 0)
    logger.info("Streamed %d records to Kinesis (%d failed)", len(kinesis_records), failed)


def generate_statistics_report(df: pd.DataFrame) -> dict:
    """Compute dataset statistics for CloudWatch metrics."""
    feature_cols = list(FEATURE_DISTRIBUTIONS.keys())
    stats = {
        "total_records": len(df),
        "potable_pct": round(df["potability"].mean() * 100, 2),
        "non_potable_pct": round((1 - df["potability"].mean()) * 100, 2),
        "anomaly_rate": round((df["anomaly_score"] > 2.0).mean() * 100, 2),
        "sensor_error_rate": round((df["data_quality"] == "SENSOR_ERROR").mean() * 100, 2),
        "feature_stats": {
            col: {
                "mean": round(df[col].mean(), 4),
                "std": round(df[col].std(), 4),
                "min": round(df[col].min(), 4),
                "max": round(df[col].max(), 4),
                "who_violations": int(
                    sum(
                        1 for val in df[col]
                        if col in WHO_THRESHOLDS and not (
                            WHO_THRESHOLDS[col][0] <= val <= WHO_THRESHOLDS[col][1]
                        )
                    )
                )
            }
            for col in feature_cols
        }
    }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AquaGuard Dataset Generator")
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--bucket", default="aquaguard-raw-data")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--upload", action="store_true", help="Upload to S3")
    parser.add_argument("--stream", action="store_true", help="Stream to Kinesis")
    parser.add_argument("--local-only", action="store_true", help="Save locally only")
    args = parser.parse_args()

    logger.info("=== AquaGuard Dataset Generator ===")
    df = generate_water_quality_records(n_samples=args.n_samples)
    df = introduce_drift(df)

    local_paths = split_and_save_locally(df)

    stats = generate_statistics_report(df)
    with open("data/dataset_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Statistics: %s", json.dumps(
        {k: v for k, v in stats.items() if k != "feature_stats"}, indent=2))

    if args.upload and not args.local_only:
        s3_uris = upload_to_s3(local_paths, bucket=args.bucket, region=args.region)
        logger.info("S3 URIs: %s", json.dumps(s3_uris, indent=2))

    if args.stream and not args.local_only:
        stream_to_kinesis(df, stream_name="aquaguard-water-sensors", region=args.region)

    logger.info("Dataset generation complete.")
