"""
AquaGuard - AWS Glue ETL Job

Reads raw water quality CSV data from S3, applies transformations
(type casting, feature engineering, WHO threshold labeling, anomaly
scoring), and writes Parquet partitioned output back to S3.

Deploy this script to AWS Glue as a PySpark ETL job.
"""

import sys
import json
import logging
from datetime import datetime

from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.dynamicframe import DynamicFrame

from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, TimestampType
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Job initialization
# ---------------------------------------------------------------------------
args = getResolvedOptions(sys.argv, [
    "JOB_NAME",
    "SOURCE_BUCKET",
    "DEST_BUCKET",
    "SOURCE_PREFIX",
    "DEST_PREFIX",
    "GLUE_DATABASE",
    "GLUE_TABLE",
])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

SOURCE_PATH = f"s3://{args['SOURCE_BUCKET']}/{args['SOURCE_PREFIX']}"
DEST_PATH   = f"s3://{args['DEST_BUCKET']}/{args['DEST_PREFIX']}"

# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------
RAW_SCHEMA = StructType([
    StructField("record_id",         StringType(),  True),
    StructField("timestamp",         StringType(),  True),
    StructField("sensor_id",         StringType(),  True),
    StructField("zone",              StringType(),  True),
    StructField("ph",                DoubleType(),  True),
    StructField("hardness",          DoubleType(),  True),
    StructField("solids",            DoubleType(),  True),
    StructField("chloramines",       DoubleType(),  True),
    StructField("sulfate",           DoubleType(),  True),
    StructField("conductivity",      DoubleType(),  True),
    StructField("organic_carbon",    DoubleType(),  True),
    StructField("trihalomethanes",   DoubleType(),  True),
    StructField("turbidity",         DoubleType(),  True),
    StructField("potability",        IntegerType(), True),
    StructField("anomaly_score",     DoubleType(),  True),
    StructField("data_quality",      StringType(),  True),
])

WHO_THRESHOLDS = {
    "ph":              (6.5, 8.5),
    "chloramines":     (0.0, 4.0),
    "trihalomethanes": (0.0, 80.0),
    "turbidity":       (0.0, 4.0),
}

# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
logger.info("Reading raw data from %s", SOURCE_PATH)
raw_df = spark.read.csv(SOURCE_PATH, header=True, schema=RAW_SCHEMA)
logger.info("Raw record count: %d", raw_df.count())

# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

# 1. Parse timestamps
df = raw_df.withColumn(
    "event_time",
    F.to_timestamp(F.col("timestamp"), "yyyy-MM-dd'T'HH:mm:ss'Z'")
).withColumn("year",  F.year("event_time")) \
 .withColumn("month", F.month("event_time")) \
 .withColumn("day",   F.dayofmonth("event_time")) \
 .withColumn("hour",  F.hour("event_time"))

# 2. Drop sensor errors
df = df.filter(F.col("data_quality") == "GOOD")

# 3. Drop nulls in critical columns
critical_cols = ["ph", "turbidity", "chloramines", "trihalomethanes", "potability"]
df = df.dropna(subset=critical_cols)

# 4. Clip values to physically plausible ranges
df = df.withColumn("ph",             F.least(F.greatest(F.col("ph"), F.lit(0.0)), F.lit(14.0))) \
       .withColumn("turbidity",      F.greatest(F.col("turbidity"),     F.lit(0.0))) \
       .withColumn("conductivity",   F.greatest(F.col("conductivity"),  F.lit(0.0))) \
       .withColumn("solids",         F.greatest(F.col("solids"),        F.lit(0.0)))

# 5. WHO compliance flags
for param, (lo, hi) in WHO_THRESHOLDS.items():
    flag_col = f"{param}_who_flag"
    df = df.withColumn(
        flag_col,
        F.when((F.col(param) < lo) | (F.col(param) > hi), 1).otherwise(0)
    )

df = df.withColumn(
    "total_who_violations",
    sum(F.col(f"{p}_who_flag") for p in WHO_THRESHOLDS)
)

# 6. Composite water quality index (WQI) — weighted average
WEIGHTS = {
    "ph":             0.15,
    "turbidity":      0.25,
    "chloramines":    0.20,
    "trihalomethanes":0.25,
    "conductivity":   0.15,
}

def normalize(col_name, ideal, weight):
    return F.abs(F.col(col_name) - F.lit(ideal)) * F.lit(weight)

df = df.withColumn(
    "wqi_score",
    F.round(
        normalize("ph", 7.0, WEIGHTS["ph"]) +
        normalize("turbidity", 2.0, WEIGHTS["turbidity"]) +
        normalize("chloramines", 2.5, WEIGHTS["chloramines"]) +
        normalize("trihalomethanes", 40.0, WEIGHTS["trihalomethanes"]) +
        normalize("conductivity", 300.0, WEIGHTS["conductivity"]),
        4
    )
)

# 7. Risk category
df = df.withColumn(
    "risk_category",
    F.when(F.col("wqi_score") < 2.0, "LOW")
     .when(F.col("wqi_score") < 5.0, "MEDIUM")
     .when(F.col("wqi_score") < 10.0, "HIGH")
     .otherwise("CRITICAL")
)

# 8. Anomaly flag (3-sigma on anomaly_score)
anomaly_stats = df.select(
    F.mean("anomaly_score").alias("mu"),
    F.stddev("anomaly_score").alias("sigma")
).collect()[0]
mu, sigma = anomaly_stats["mu"], anomaly_stats["sigma"]

df = df.withColumn(
    "is_anomaly",
    F.when(F.col("anomaly_score") > mu + 3 * sigma, 1).otherwise(0)
)

# 9. Feature: moving average turbidity (window per sensor, 6-hour)
from pyspark.sql.window import Window

sensor_window = Window.partitionBy("sensor_id") \
                      .orderBy(F.col("event_time").cast("long")) \
                      .rangeBetween(-6 * 3600, 0)

df = df.withColumn("turbidity_6h_avg",
                   F.round(F.avg("turbidity").over(sensor_window), 4))

# 10. ETL metadata
df = df.withColumn("etl_processed_at", F.lit(datetime.utcnow().isoformat())) \
       .withColumn("etl_job_name",     F.lit(args["JOB_NAME"]))

logger.info("Transformed record count: %d", df.count())

# ---------------------------------------------------------------------------
# Load — write Parquet partitioned by year/month/day
# ---------------------------------------------------------------------------
logger.info("Writing Parquet to %s", DEST_PATH)
df.write.mode("overwrite") \
        .partitionBy("year", "month", "day") \
        .parquet(DEST_PATH)

# ---------------------------------------------------------------------------
# Update Glue Data Catalog
# ---------------------------------------------------------------------------
output_dyf = DynamicFrame.fromDF(df, glueContext, "output_dyf")

glueContext.write_dynamic_frame.from_catalog(
    frame=output_dyf,
    database=args["GLUE_DATABASE"],
    table_name=args["GLUE_TABLE"],
    transformation_ctx="catalog_sink",
)

# ---------------------------------------------------------------------------
# Emit summary metrics to a JSON file on S3 for CloudWatch pickup
# ---------------------------------------------------------------------------
summary = {
    "job_name":        args["JOB_NAME"],
    "processed_at":    datetime.utcnow().isoformat(),
    "input_records":   raw_df.count(),
    "output_records":  df.count(),
    "anomaly_count":   df.filter(F.col("is_anomaly") == 1).count(),
    "critical_zones":  df.filter(F.col("risk_category") == "CRITICAL")
                         .select("zone").distinct().count(),
    "potable_pct":     round(df.filter(F.col("potability") == 1).count() /
                             df.count() * 100, 2),
}
logger.info("ETL Summary: %s", json.dumps(summary, indent=2))

sc.parallelize([json.dumps(summary)]) \
  .saveAsTextFile(f"{DEST_PATH}/_etl_summary/{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}/")

job.commit()
logger.info("Glue ETL job complete.")
