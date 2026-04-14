# AquaGuard — AWS Cloud-Based Water Quality Analytics

A real-time water quality monitoring and potability prediction system built on AWS. Sensor readings stream through Kinesis into Lambda processors, WHO compliance checks and anomaly scores are computed on the fly, an XGBoost model trained via SageMaker predicts potability, and results surface in a Streamlit dashboard with CloudWatch alerting.

Built for **Cloud Computing for Data Analytics (23DC2043)** — B.Tech AI&DS Semester VI.

---

## Architecture

```
IoT Sensors / Simulator
        |
        v
  Kinesis Data Streams  (aquaguard-water-sensors, 2 shards)
        |
        v
  Lambda: data_processor
  - WHO threshold validation
  - WQI scoring & risk classification
  - Anomaly detection
  - Write → DynamoDB (aquaguard-predictions)
  - Alert → SNS (if anomaly)
        |
        +---> Lambda: alert_trigger
        |     - CloudWatch custom metrics
        |     - SNS email for HIGH/CRITICAL risk
        |
        v
  S3 (aquaguard-raw-data)
        |
        v
  AWS Glue PySpark ETL
  - Feature engineering
  - WHO compliance flags
  - Parquet → S3 (aquaguard-processed-data)
        |
        v
  SageMaker Training Job (XGBoost managed)
  + Local training (RandomForest, LogisticRegression)
        |
        v
  SageMaker Real-Time Endpoint
        |
        v
  Streamlit Dashboard  ←→  DynamoDB / CloudWatch
```

---

## Project Structure

```
cloudcomp/
├── app/
│   └── dashboard.py          # 5-page Streamlit web dashboard
├── config/
│   └── config.yaml           # AWS resource names and ML hyperparameters
├── data/
│   ├── generate_dataset.py   # Synthetic dataset generator (5,000 records)
│   ├── model_comparison.json # Training results
│   └── water_quality_*.csv   # Train / val / test splits
├── etl/
│   ├── Dockerfile            # Container image for dataset generation
│   ├── glue_etl_job.py       # PySpark ETL for Glue
│   └── kinesis_producer.py   # Real-time IoT sensor simulator
├── lambda/
│   ├── data_processor/
│   │   └── handler.py        # Kinesis-triggered stream processor
│   └── alert_trigger/
│       └── handler.py        # SNS alert router + CloudWatch emitter
├── ml/
│   ├── train.py              # Training pipeline (local + SageMaker)
│   └── inference.py          # SageMaker serving script
├── tests/
│   └── test_pipeline.py      # 20 unit tests (no AWS credentials needed)
├── .github/workflows/
│   └── ci-cd.yml             # 4-stage CI/CD: lint → test → ECR → deploy
└── requirements.txt
```

---

## Dataset

5,000 synthetic water quality records generated with realistic distributions based on WHO drinking-water guidelines.

| Feature | Description | WHO Limit |
|---|---|---|
| `ph` | Hydrogen ion concentration | 6.5 – 8.5 |
| `hardness` | Calcium/magnesium content (mg/L) | — |
| `solids` | Total dissolved solids (ppm) | — |
| `chloramines` | Disinfectant level (mg/L) | ≤ 4.0 |
| `sulfate` | Sulfate concentration (mg/L) | — |
| `conductivity` | Electrical conductivity (μS/cm) | — |
| `organic_carbon` | Total organic carbon (ppm) | — |
| `trihalomethanes` | Disinfection by-products (μg/L) | ≤ 80.0 |
| `turbidity` | Cloudiness (NTU) | ≤ 4.0 |
| `potability` | Label — 1 = safe, 0 = unsafe | — |

---

## Model Results

All three models trained on 70% of the dataset, validated on 10%, and evaluated on a held-out 20% test set.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| RandomForest | 0.984 | 0.989 | 0.983 | 0.986 | 0.997 |
| LogisticRegression | 0.980 | 0.983 | 0.983 | 0.983 | 0.996 |
| XGBoost | 0.980 | 0.986 | 0.979 | 0.983 | 0.995 |
| **RandomForest (test)** | **0.992** | **0.998** | **0.988** | **0.993** | **0.998** |
| LogisticRegression (test) | 0.991 | 0.988 | 0.997 | 0.992 | 0.998 |
| XGBoost (test) | 0.993 | 0.997 | 0.991 | 0.994 | 0.998 |

The SageMaker managed XGBoost training job is launched automatically by `ml/train.py` when `--role` is provided.

---

## Running Locally (no AWS needed)

### Prerequisites

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 1 — Generate the dataset

```bash
python data/generate_dataset.py --local-only
```

Produces `data/water_quality_full.csv` and the train/val/test splits.

### 2 — Train models

```bash
python ml/train.py \
  --local-data data/water_quality_full.csv \
  --skip-sagemaker
```

Results saved to `data/model_comparison.json`.

### 3 — Launch the dashboard

```bash
streamlit run app/dashboard.py
```

Open `http://localhost:8501`. Without AWS credentials the dashboard uses local heuristics for predictions and displays sample data.

### 4 — Run tests

```bash
pytest tests/ -v
```

20 tests, no AWS credentials required.

---

## Deploying to AWS

### Phase 1 — Infrastructure

```bash
# S3 buckets
aws s3 mb s3://aquaguard-raw-data       --region us-east-1
aws s3 mb s3://aquaguard-processed-data --region us-east-1
aws s3 mb s3://aquaguard-ml-models      --region us-east-1

# DynamoDB tables
aws dynamodb create-table \
  --table-name aquaguard-predictions \
  --attribute-definitions AttributeName=record_id,AttributeType=S \
  --key-schema AttributeName=record_id,KeyType=HASH \
  --billing-mode PAY_PER_REQUEST --region us-east-1

aws dynamodb create-table \
  --table-name aquaguard-alerts \
  --attribute-definitions AttributeName=alert_id,AttributeType=S \
  --key-schema AttributeName=alert_id,KeyType=HASH \
  --billing-mode PAY_PER_REQUEST --region us-east-1

# SNS topic (save the TopicArn output)
aws sns create-topic --name aquaguard-alerts --region us-east-1

# Kinesis stream
aws kinesis create-stream \
  --stream-name aquaguard-water-sensors \
  --shard-count 2 --region us-east-1
```

### Phase 2 — Lambda Functions

Create an IAM role `aquaguard-lambda-role` with policies:
`AWSLambdaBasicExecutionRole`, `AmazonDynamoDBFullAccess`, `AmazonSNSFullAccess`, `CloudWatchFullAccess`, `AmazonKinesisReadOnlyAccess`.

```bash
# Package and deploy data_processor
cd lambda/data_processor && zip -r ../../data_processor.zip handler.py && cd ../..
aws lambda create-function \
  --function-name aquaguard-data-processor \
  --runtime python3.12 \
  --role <LAMBDA_ROLE_ARN> \
  --handler handler.lambda_handler \
  --zip-file fileb://data_processor.zip \
  --timeout 300 --memory-size 512 \
  --environment "Variables={DYNAMODB_TABLE=aquaguard-predictions,ALERTS_TABLE=aquaguard-alerts,SNS_TOPIC_ARN=<SNS_ARN>}" \
  --region us-east-1

# Package and deploy alert_trigger
cd lambda/alert_trigger && zip -r ../../alert_trigger.zip handler.py && cd ../..
aws lambda create-function \
  --function-name aquaguard-alert-trigger \
  --runtime python3.12 \
  --role <LAMBDA_ROLE_ARN> \
  --handler handler.lambda_handler \
  --zip-file fileb://alert_trigger.zip \
  --timeout 60 --memory-size 256 \
  --environment "Variables={SNS_TOPIC_ARN=<SNS_ARN>}" \
  --region us-east-1

# Wire Kinesis → data_processor
aws lambda create-event-source-mapping \
  --function-name aquaguard-data-processor \
  --event-source-arn <KINESIS_STREAM_ARN> \
  --batch-size 100 --starting-position LATEST \
  --region us-east-1
```

### Phase 3 — Train and Deploy SageMaker Endpoint

Create a SageMaker IAM role in the console (use case: SageMaker) with `AmazonSageMakerFullAccess` and `AmazonS3FullAccess`.

```bash
aws s3 cp data/water_quality_full.csv \
  s3://aquaguard-raw-data/water-quality/raw/water_quality_full.csv

python ml/train.py \
  --local-data data/water_quality_full.csv \
  --bucket aquaguard-processed-data \
  --region us-east-1 \
  --role <SAGEMAKER_ROLE_ARN> \
  --endpoint-name aquaguard-water-quality-endpoint
```

### Phase 4 — Start Streaming

```bash
python etl/kinesis_producer.py \
  --stream aquaguard-water-sensors \
  --region us-east-1 \
  --rate 10 \
  --contaminate 60
```

After 60 seconds a contamination event fires, triggering HIGH/CRITICAL alerts through the Lambda → SNS pipeline and CloudWatch metrics.

---

## CI/CD Pipeline

GitHub Actions (`.github/workflows/ci-cd.yml`) runs on every push to `main`:

| Stage | What it does |
|---|---|
| `lint-and-test` | flake8 + pytest across the full repo |
| `build-and-push` | Builds Docker image, pushes to ECR |
| `deploy-lambdas` | Zips and deploys both Lambda functions via AWS CLI |
| `integration-test` | Smoke-invokes both Lambda functions |

Requires GitHub secrets: `AWS_ROLE_ARN`, `AWS_ACCOUNT_ID`.

---

## AWS Services Used

| Service | Role |
|---|---|
| Kinesis Data Streams | Real-time IoT sensor ingestion |
| Lambda | Serverless stream processing and alert routing |
| S3 | Raw and processed data lake |
| Glue (PySpark) | Batch ETL, WHO compliance flags, Parquet output |
| SageMaker | Managed XGBoost training + real-time inference endpoint |
| DynamoDB | Low-latency predictions and alerts storage |
| SNS | Email alert notifications |
| CloudWatch | Metrics, logs, and alarms |
| ECR | Docker image registry for CI/CD |
| IAM | Service roles and least-privilege policies |

---

## Environment Variables

| Variable | Default | Used by |
|---|---|---|
| `DYNAMODB_TABLE` | `aquaguard-predictions` | data_processor Lambda |
| `ALERTS_TABLE` | `aquaguard-alerts` | data_processor Lambda |
| `SNS_TOPIC_ARN` | — | both Lambdas |
| `ANOMALY_THRESHOLD` | `3.0` | data_processor Lambda |
| `CLOUDWATCH_NAMESPACE` | `AquaGuard/WaterQuality` | alert_trigger Lambda |
| `AWS_DEFAULT_REGION` | `us-east-1` | all modules |
