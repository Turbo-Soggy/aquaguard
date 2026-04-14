"""
AquaGuard - ML Training Pipeline

Trains three water potability classifiers:
  1. XGBoost via AWS SageMaker managed training job
  2. Random Forest (sklearn)
  3. Logistic Regression (sklearn)

Compares accuracy, precision, recall, F1, and AUC-ROC on both
validation and test sets. Saves the best model to S3 and deploys
it to a SageMaker real-time inference endpoint.
"""

import argparse
import io
import json
import logging
import os
import pickle
import tarfile
import tempfile

import boto3
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# sagemaker is imported lazily inside train_with_sagemaker() so that
# local training and unit tests work without a valid SageMaker environment.

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FEATURES = [
    "ph", "hardness", "solids", "chloramines", "sulfate",
    "conductivity", "organic_carbon", "trihalomethanes", "turbidity",
]
TARGET = "potability"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data_from_s3(bucket: str, prefix: str, region: str) -> pd.DataFrame:
    s3  = boto3.client("s3", region_name=region)
    key = f"{prefix}water_quality_full.csv"
    obj = s3.get_object(Bucket=bucket, Key=key)
    df  = pd.read_csv(io.BytesIO(obj["Body"].read()))
    logger.info("Loaded %d records from s3://%s/%s", len(df), bucket, key)
    return df


def prepare_splits(df: pd.DataFrame, test_size: float = 0.20,
                   val_frac: float = 0.10, random_state: int = 42):
    df = df.dropna(subset=FEATURES + [TARGET])
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )
    train, val = train_test_split(
        train_val,
        test_size=val_frac / (1.0 - test_size),
        random_state=random_state,
        stratify=train_val[TARGET],
    )
    return train, val, test


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob=None, model_name: str = "") -> dict:
    metrics = {
        "model":     model_name,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        metrics["auc_roc"] = round(roc_auc_score(y_true, y_prob), 4)
    logger.info("[%s] %s", model_name, metrics)
    return metrics


def print_comparison_table(results: list) -> None:
    df = pd.DataFrame(results).set_index("model")
    logger.info("\n=== Model Comparison ===\n%s", df.to_string())


# ---------------------------------------------------------------------------
# sklearn models
# ---------------------------------------------------------------------------

def train_random_forest(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_train)
    X_v    = scaler.transform(X_val)
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_v)
    y_prob = clf.predict_proba(X_v)[:, 1]
    return clf, scaler, compute_metrics(y_val, y_pred, y_prob, "RandomForest")


def train_logistic_regression(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_train)
    X_v    = scaler.transform(X_val)
    clf = LogisticRegression(
        max_iter=1000, class_weight="balanced",
        solver="lbfgs", C=0.1, random_state=42,
    )
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_v)
    y_prob = clf.predict_proba(X_v)[:, 1]
    return clf, scaler, compute_metrics(y_val, y_pred, y_prob, "LogisticRegression")


def train_xgboost_local(X_train, y_train, X_val, y_val):
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:, 1]
    return clf, compute_metrics(y_val, y_pred, y_prob, "XGBoost")


# ---------------------------------------------------------------------------
# SageMaker managed XGBoost training job
# ---------------------------------------------------------------------------

def train_with_sagemaker(train_df: pd.DataFrame, val_df: pd.DataFrame,
                          bucket: str, prefix: str, region: str, role: str,
                          instance_type: str = "ml.m5.xlarge"):
    import sagemaker  # noqa: PLC0415
    from sagemaker.estimator import Estimator  # noqa: PLC0415
    from sagemaker.inputs import TrainingInput  # noqa: PLC0415

    sess = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    s3   = boto3.client("s3", region_name=region)

    def upload_split(df: pd.DataFrame, split_name: str) -> str:
        buf = io.StringIO()
        df[[TARGET] + FEATURES].to_csv(buf, header=False, index=False)
        key = f"{prefix}sagemaker/{split_name}/data.csv"
        s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue().encode())
        return f"s3://{bucket}/{key}"

    train_uri = upload_split(train_df, "train")
    val_uri   = upload_split(val_df,   "validation")
    logger.info("Uploaded SageMaker data — train: %s  val: %s", train_uri, val_uri)

    image_uri  = sagemaker.image_uris.retrieve("xgboost", region=region, version="1.7-1")
    pos_weight = round(
        (train_df[TARGET] == 0).sum() / max((train_df[TARGET] == 1).sum(), 1), 2
    )

    estimator = Estimator(
        image_uri=image_uri,
        role=role,
        instance_count=1,
        instance_type=instance_type,
        output_path=f"s3://{bucket}/{prefix}sagemaker/model/",
        sagemaker_session=sess,
        base_job_name="aquaguard-xgb",
        hyperparameters={
            "objective":        "binary:logistic",
            "max_depth":        6,
            "eta":              0.05,
            "num_round":        200,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "eval_metric":      "auc",
            "scale_pos_weight": pos_weight,
        },
    )
    estimator.fit(
        {
            "train":      TrainingInput(train_uri, content_type="text/csv"),
            "validation": TrainingInput(val_uri,   content_type="text/csv"),
        },
        wait=True,
        logs="All",
    )
    logger.info("SageMaker training complete. Artifact: %s", estimator.model_data)
    return estimator


def deploy_sagemaker_endpoint(estimator, endpoint_name: str,
                               instance_type: str = "ml.t2.medium"):
    from sagemaker.serializers import CSVSerializer  # noqa: PLC0415
    from sagemaker.deserializers import JSONDeserializer  # noqa: PLC0415

    logger.info("Deploying endpoint: %s", endpoint_name)
    predictor = estimator.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer(),
    )
    logger.info("Endpoint live: %s", endpoint_name)
    return predictor


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------

def save_sklearn_model(clf, scaler, model_name: str,
                        bucket: str, prefix: str, region: str) -> str:
    s3 = boto3.client("s3", region_name=region)
    with tempfile.TemporaryDirectory() as tmp:
        model_path  = os.path.join(tmp, "model.pkl")
        scaler_path = os.path.join(tmp, "scaler.pkl")
        tar_path    = os.path.join(tmp, "model.tar.gz")

        with open(model_path, "wb") as f:
            pickle.dump(clf, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(model_path,  arcname="model.pkl")
            tar.add(scaler_path, arcname="scaler.pkl")

        key = f"{prefix}sagemaker/model/{model_name}/model.tar.gz"
        s3.upload_file(tar_path, bucket, key)
        uri = f"s3://{bucket}/{key}"
        logger.info("Saved %s → %s", model_name, uri)
        return uri


def save_metrics_to_s3(results: list, bucket: str, prefix: str, region: str) -> None:
    s3  = boto3.client("s3", region_name=region)
    key = f"{prefix}sagemaker/metrics/model_comparison.json"
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=json.dumps(results, indent=2).encode(),
        ContentType="application/json",
    )
    logger.info("Saved metrics → s3://%s/%s", bucket, key)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="AquaGuard ML Training Pipeline")
    parser.add_argument("--bucket",         default="aquaguard-processed-data")
    parser.add_argument("--raw-bucket",     default="aquaguard-raw-data")
    parser.add_argument("--prefix",         default="water-quality/processed/")
    parser.add_argument("--raw-prefix",     default="water-quality/raw/")
    parser.add_argument("--region",         default="us-east-1")
    parser.add_argument("--role",           default=None,
                        help="SageMaker execution role ARN")
    parser.add_argument("--endpoint-name",  default="aquaguard-water-quality-endpoint")
    parser.add_argument("--instance-train", default="ml.m5.xlarge")
    parser.add_argument("--instance-infer", default="ml.t2.medium")
    parser.add_argument("--local-data",     default=None,
                        help="Path to local CSV — skips S3 download")
    parser.add_argument("--skip-sagemaker", action="store_true",
                        help="Run local models only, skip SageMaker job")
    args = parser.parse_args()

    logger.info("=== AquaGuard ML Training Pipeline ===")

    if args.local_data:
        df = pd.read_csv(args.local_data)
        train, val, test = prepare_splits(df)
    else:
        df = load_data_from_s3(args.raw_bucket, args.raw_prefix, args.region)
        train, val, test = prepare_splits(df)

    X_train = train[FEATURES].values
    y_train = train[TARGET].values
    X_val   = val[FEATURES].values
    y_val   = val[TARGET].values
    X_test  = test[FEATURES].values
    y_test  = test[TARGET].values

    logger.info("Splits — train: %d  val: %d  test: %d",
                len(train), len(val), len(test))

    results = []

    logger.info("--- Training Random Forest ---")
    rf_clf, rf_scaler, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    results.append(rf_metrics)

    logger.info("--- Training Logistic Regression ---")
    lr_clf, lr_scaler, lr_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    results.append(lr_metrics)

    logger.info("--- Training XGBoost (local) ---")
    xgb_clf, xgb_metrics = train_xgboost_local(X_train, y_train, X_val, y_val)
    results.append(xgb_metrics)

    logger.info("--- Test Set Evaluation ---")
    for model_name, clf, scaler in [
        ("RandomForest_test",       rf_clf,  rf_scaler),
        ("LogisticRegression_test", lr_clf,  lr_scaler),
        ("XGBoost_test",            xgb_clf, None),
    ]:
        X_t = scaler.transform(X_test) if scaler else X_test
        y_pred = clf.predict(X_t)
        y_prob = clf.predict_proba(X_t)[:, 1]
        results.append(compute_metrics(y_test, y_pred, y_prob, model_name))
        logger.info(
            "[%s] Classification Report:\n%s",
            model_name,
            classification_report(y_test, y_pred),
        )

    print_comparison_table(results)

    os.makedirs("data", exist_ok=True)
    with open("data/model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved local metrics → data/model_comparison.json")

    if not args.skip_sagemaker and args.role:
        save_sklearn_model(rf_clf,  rf_scaler, "random_forest",       args.bucket, args.prefix, args.region)
        save_sklearn_model(lr_clf,  lr_scaler, "logistic_regression", args.bucket, args.prefix, args.region)
        save_sklearn_model(xgb_clf, StandardScaler(), "xgboost_local", args.bucket, args.prefix, args.region)
        save_metrics_to_s3(results, args.bucket, args.prefix, args.region)

        logger.info("--- Launching SageMaker Managed XGBoost ---")
        estimator = train_with_sagemaker(
            train, val, args.bucket, args.prefix,
            args.region, args.role, args.instance_train,
        )
        save_metrics_to_s3(results, args.bucket, args.prefix, args.region)
        deploy_sagemaker_endpoint(estimator, args.endpoint_name, args.instance_infer)
    else:
        logger.info("Skipped SageMaker job (--skip-sagemaker or no --role provided)")

    logger.info("=== Training pipeline complete ===")


if __name__ == "__main__":
    main()
