"""
AquaGuard - Lambda Alert Trigger

Formats and routes water quality alerts via SNS and emits
custom CloudWatch metrics. Can be triggered by SNS, CloudWatch
Alarms, or direct invocation.
"""

import os
import json
import logging
from datetime import datetime, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
CLOUDWATCH_NS = os.environ.get("CLOUDWATCH_NAMESPACE", "AquaGuard/WaterQuality")

_REGION    = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
sns        = boto3.client("sns",        region_name=_REGION)
cloudwatch = boto3.client("cloudwatch", region_name=_REGION)

RISK_PRIORITY = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def emit_cloudwatch_metrics(risk_category: str, zone: str, wqi: float) -> None:
    try:
        cloudwatch.put_metric_data(
            Namespace=CLOUDWATCH_NS,
            MetricData=[
                {
                    "MetricName": "WQIScore",
                    "Dimensions": [
                        {"Name": "Zone",         "Value": zone},
                        {"Name": "RiskCategory", "Value": risk_category},
                    ],
                    "Value":     wqi,
                    "Unit":      "None",
                    "Timestamp": _now(),
                },
                {
                    "MetricName": "AlertCount",
                    "Dimensions": [{"Name": "RiskCategory", "Value": risk_category}],
                    "Value":     1,
                    "Unit":      "Count",
                    "Timestamp": _now(),
                },
            ],
        )
    except ClientError as e:
        logger.warning("CloudWatch emit failed: %s", e)


def format_alert_message(alert: dict) -> str:
    risk      = alert.get("risk_category", "UNKNOWN")
    sensor    = alert.get("sensor_id",     "UNKNOWN")
    zone      = alert.get("zone",          "UNKNOWN")
    wqi       = float(alert.get("wqi_score",     0))
    anomaly   = float(alert.get("anomaly_score", 0))
    timestamp = alert.get("timestamp",     _now().isoformat())
    violations = [
        k.replace("_who_flag", "").upper()
        for k, v in alert.items()
        if k.endswith("_who_flag") and v == 1
    ]
    lines = [
        "=" * 52,
        "   AquaGuard Water Quality Alert",
        "=" * 52,
        f"  Risk Level    : {risk}",
        f"  Sensor        : {sensor}",
        f"  Zone          : {zone}",
        f"  WQI Score     : {wqi:.4f}",
        f"  Anomaly Score : {anomaly:.4f}",
        f"  Timestamp     : {timestamp}",
    ]
    if violations:
        lines.append(f"  WHO Violations: {', '.join(violations)}")
    lines += [
        "=" * 52,
        "  ACTION: Inspect water treatment for affected zone.",
        "=" * 52,
    ]
    return "\n".join(lines)


def _handle_alert(alert: dict) -> bool:
    """Emit metrics and publish SNS if risk level is HIGH or CRITICAL."""
    risk = alert.get("risk_category", "LOW")
    zone = alert.get("zone", "UNKNOWN")
    wqi  = float(alert.get("wqi_score", 0))

    emit_cloudwatch_metrics(risk, zone, wqi)

    if RISK_PRIORITY.get(risk, 0) >= RISK_PRIORITY["HIGH"]:
        message = format_alert_message(alert)
        subject = f"[AquaGuard URGENT] {risk} Water Quality Alert — {zone}"
        try:
            sns.publish(TopicArn=SNS_TOPIC_ARN, Subject=subject, Message=message)
            logger.info("Alert sent: risk=%s zone=%s wqi=%.4f", risk, zone, wqi)
            return True
        except ClientError as e:
            logger.error("SNS publish failed: %s", e)
    return False


def lambda_handler(event, _context):
    """Entry point — handles SNS trigger or direct invocation."""
    alerts_sent = 0

    # SNS-triggered (forwarded from data_processor Lambda)
    for record in event.get("Records", []):
        sns_msg = record.get("Sns", {})
        try:
            alert = json.loads(sns_msg.get("Message", "{}"))
        except json.JSONDecodeError:
            logger.warning("Could not parse SNS message body")
            continue
        if alert and _handle_alert(alert):
            alerts_sent += 1

    # Direct invocation with alert payload
    if not event.get("Records") and "risk_category" in event:
        if _handle_alert(event):
            alerts_sent += 1

    logger.info("Alerts sent: %d", alerts_sent)
    return {"alerts_sent": alerts_sent}
