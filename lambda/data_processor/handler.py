"""
AquaGuard - Lambda Data Processor

Triggered by Kinesis Data Streams. Decodes sensor records,
applies WHO threshold validation, computes WQI and risk score,
writes results to DynamoDB, and publishes SNS alerts on anomalies.
"""

import os
import json
import base64
import decimal
import logging
from datetime import datetime, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

DYNAMODB_TABLE    = os.environ.get("DYNAMODB_TABLE",    "aquaguard-predictions")
ALERTS_TABLE      = os.environ.get("ALERTS_TABLE",      "aquaguard-alerts")
SNS_TOPIC_ARN     = os.environ.get("SNS_TOPIC_ARN",     "")
ANOMALY_THRESHOLD = float(os.environ.get("ANOMALY_THRESHOLD", "3.0"))

WHO_THRESHOLDS = {
    "ph":              (6.5,  8.5),
    "chloramines":     (0.0,  4.0),
    "trihalomethanes": (0.0, 80.0),
    "turbidity":       (0.0,  4.0),
}

IDEAL_VALUES = {
    "ph":              7.0,
    "turbidity":       2.0,
    "chloramines":     2.5,
    "trihalomethanes": 40.0,
    "conductivity":    300.0,
}

WEIGHTS = {
    "ph":              0.15,
    "turbidity":       0.25,
    "chloramines":     0.20,
    "trihalomethanes": 0.25,
    "conductivity":    0.15,
}

_REGION  = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
dynamodb = boto3.resource("dynamodb", region_name=_REGION)
sns      = boto3.client("sns",        region_name=_REGION)


def compute_wqi(record: dict) -> float:
    return round(
        sum(
            abs(record.get(p, ideal) - ideal) * WEIGHTS[p]
            for p, ideal in IDEAL_VALUES.items()
        ),
        4,
    )


def check_who_violations(record: dict) -> dict:
    return {
        f"{param}_who_flag": int(not (lo <= float(record.get(param, lo)) <= hi))
        for param, (lo, hi) in WHO_THRESHOLDS.items()
        if record.get(param) is not None
    }


def classify_risk(wqi: float) -> str:
    if wqi < 2.0:   return "LOW"
    if wqi < 5.0:   return "MEDIUM"
    if wqi < 10.0:  return "HIGH"
    return "CRITICAL"


def _to_decimal(obj):
    """Recursively convert floats to Decimal for DynamoDB."""
    if isinstance(obj, float):
        return decimal.Decimal(str(round(obj, 6)))
    if isinstance(obj, dict):
        return {k: _to_decimal(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_decimal(i) for i in obj]
    return obj


def process_record(record: dict) -> dict:
    wqi        = compute_wqi(record)
    violations = check_who_violations(record)
    risk       = classify_risk(wqi)
    anomaly_score = round(
        abs(record.get("ph", 7.0) - 7.0) / 1.5
        + max(0.0, record.get("turbidity", 0.0) - 4.0) / 2.0
        + max(0.0, record.get("trihalomethanes", 0.0) - 80.0) / 20.0,
        4,
    )
    return {
        **record,
        **violations,
        "wqi_score":              wqi,
        "risk_category":          risk,
        "anomaly_score":          anomaly_score,
        "is_anomaly":             int(anomaly_score > ANOMALY_THRESHOLD),
        "potability_predicted":   int(risk in ("LOW", "MEDIUM") and anomaly_score < ANOMALY_THRESHOLD),
        "total_who_violations":   sum(violations.values()),
        "processed_at":           _now().isoformat() + "Z",
    }


def write_to_dynamodb(table_name: str, item: dict) -> None:
    dynamodb.Table(table_name).put_item(Item=_to_decimal(item))


def publish_alert(record: dict) -> None:
    if not SNS_TOPIC_ARN:
        return
    message = {
        "alert_type":    "WATER_QUALITY_ANOMALY",
        "sensor_id":     record.get("sensor_id"),
        "zone":          record.get("zone"),
        "risk_category": record.get("risk_category"),
        "wqi_score":     record.get("wqi_score"),
        "anomaly_score": record.get("anomaly_score"),
        "timestamp":     record.get("timestamp"),
        "violations":    {
            k: v for k, v in record.items()
            if k.endswith("_who_flag") and v == 1
        },
    }
    try:
        sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=f"[AquaGuard] ALERT: {record.get('risk_category')} risk in {record.get('zone')}",
            Message=json.dumps(message, indent=2),
            MessageAttributes={
                "risk_category": {
                    "DataType":    "String",
                    "StringValue": record.get("risk_category", "UNKNOWN"),
                }
            },
        )
    except ClientError as e:
        logger.error("SNS publish failed: %s", e)


def lambda_handler(event, _context):
    """Entry point — processes a batch of Kinesis records."""
    processed = alerts = errors = 0

    for kinesis_record in event.get("Records", []):
        try:
            payload = json.loads(
                base64.b64decode(kinesis_record["kinesis"]["data"]).decode("utf-8")
            )
            if payload.get("data_quality") == "SENSOR_ERROR":
                continue

            enriched = process_record(payload)

            write_to_dynamodb(DYNAMODB_TABLE, {
                "record_id": enriched.get("record_id",
                                          f"UNKNOWN-{_now().timestamp()}"),
                **enriched,
            })

            if enriched["is_anomaly"]:
                write_to_dynamodb(ALERTS_TABLE, {
                    "alert_id": (
                        f"ALERT-{enriched.get('sensor_id')}"
                        f"-{int(_now().timestamp())}"
                    ),
                    "timestamp":     enriched.get("timestamp"),
                    "sensor_id":     enriched.get("sensor_id"),
                    "zone":          enriched.get("zone"),
                    "risk_category": enriched.get("risk_category"),
                    "wqi_score":     enriched.get("wqi_score"),
                    "anomaly_score": enriched.get("anomaly_score"),
                    "ttl":           int(_now().timestamp()) + 7 * 24 * 3600,
                })
                publish_alert(enriched)
                alerts += 1

            processed += 1

        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to process record: %s", exc, exc_info=True)
            errors += 1

    logger.info("Processed %d  alerts %d  errors %d", processed, alerts, errors)
    return {"processed": processed, "alerts": alerts, "errors": errors}
