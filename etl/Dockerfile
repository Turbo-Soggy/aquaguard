FROM python:3.11-slim

LABEL maintainer="AquaGuard Team"
LABEL description="AquaGuard ETL container — data generation and Kinesis streaming"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: generate dataset and upload to S3
ENTRYPOINT ["python", "data/generate_dataset.py"]
CMD ["--n-samples", "5000", "--upload"]
