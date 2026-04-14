"""
AquaGuard - Kinesis Real-Time Sensor Data Producer

Simulates IoT water quality sensors streaming readings to
AWS Kinesis Data Streams for real-time ingestion.
"""

import json
import time
import random
import logging
import argparse
from datetime import datetime
from typing import Optional

import boto3
import numpy as np
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SENSOR_PROFILES = {
    f"SENSOR-{i:03d}": {
        "zone": f"ZONE-{(i % 5) + 1:02d}",
        "base_ph": 7.0 + random.uniform(-0.5, 0.5),
        "base_turbidity": 2.0 + random.uniform(0, 1.5),
        "contaminated": random.random() < 0.1,
    }
    for i in range(1, 21)
}


def generate_sensor_reading(sensor_id: str, contamination_event: bool = False) -> dict:
    profile = SENSOR_PROFILES[sensor_id]
    rng = np.random.default_rng()

    if contamination_event or profile["contaminated"]:
        multiplier = rng.uniform(1.5, 3.0)
    else:
        multiplier = 1.0

    ph          = float(np.clip(rng.normal(profile["base_ph"], 0.3 * multiplier), 4, 10))
    turbidity   = float(np.clip(rng.normal(profile["base_turbidity"], 0.5 * multiplier), 0, 20))
    chloramines = float(np.clip(rng.normal(3.0, 0.6 * multiplier), 0, 12))
    thm         = float(np.clip(rng.normal(55, 10 * multiplier), 0, 200))

    return {
        "record_id":        f"RT-{sensor_id}-{int(time.time() * 1000)}",
        "timestamp":        datetime.utcnow().isoformat() + "Z",
        "sensor_id":        sensor_id,
        "zone":             profile["zone"],
        "ph":               round(ph, 4),
        "hardness":         round(float(rng.normal(185, 30)), 4),
        "solids":           round(float(np.clip(rng.normal(14000, 4000), 0, None)), 2),
        "chloramines":      round(chloramines, 4),
        "sulfate":          round(float(rng.normal(300, 50)), 4),
        "conductivity":     round(float(np.clip(rng.normal(350, 70), 0, None)), 4),
        "organic_carbon":   round(float(rng.normal(13, 3)), 4),
        "trihalomethanes":  round(thm, 4),
        "turbidity":        round(turbidity, 4),
        "data_quality":     "GOOD" if rng.random() > 0.03 else "SENSOR_ERROR",
        "contamination_flag": int(contamination_event or profile["contaminated"]),
    }


class WaterQualityProducer:
    def __init__(self, stream_name: str, region: str = "us-east-1",
                 records_per_second: int = 10):
        self.stream_name = stream_name
        self.kinesis = boto3.client("kinesis", region_name=region)
        self.records_per_second = records_per_second
        self._running = False
        self._stats = {"total_sent": 0, "total_failed": 0, "batches": 0}

    def _send_batch(self, records: list) -> int:
        """Send a batch of records to Kinesis, returns count of failed records."""
        kinesis_records = [
            {
                "Data": json.dumps(r, default=str).encode("utf-8"),
                "PartitionKey": r["sensor_id"],
            }
            for r in records
        ]
        try:
            resp = self.kinesis.put_records(
                Records=kinesis_records,
                StreamName=self.stream_name
            )
            return resp.get("FailedRecordCount", 0)
        except ClientError as e:
            logger.error("Kinesis PutRecords failed: %s", e)
            return len(records)

    def run_continuous(self, duration_seconds: Optional[int] = None,
                        contamination_after: Optional[int] = None):
        """
        Continuously stream sensor readings.

        Args:
            duration_seconds:      Stop after N seconds (None = run forever).
            contamination_after:   Trigger contamination event after N seconds.
        """
        self._running = True
        start_time = time.time()
        sensor_ids = list(SENSOR_PROFILES.keys())
        interval = 1.0 / max(1, self.records_per_second)
        contamination_active = False

        logger.info("Starting producer → %s at %d rec/s",
                    self.stream_name, self.records_per_second)

        batch, batch_size = [], 25

        while self._running:
            elapsed = time.time() - start_time

            if duration_seconds and elapsed > duration_seconds:
                break

            if contamination_after and elapsed > contamination_after:
                if not contamination_active:
                    logger.warning("CONTAMINATION EVENT TRIGGERED at %.0fs", elapsed)
                contamination_active = True

            sensor_id = random.choice(sensor_ids)
            record = generate_sensor_reading(sensor_id, contamination_event=contamination_active)
            batch.append(record)

            if len(batch) >= batch_size:
                failed = self._send_batch(batch)
                self._stats["total_sent"]   += len(batch) - failed
                self._stats["total_failed"] += failed
                self._stats["batches"]      += 1
                if self._stats["batches"] % 20 == 0:
                    logger.info("Stats: %s", self._stats)
                batch = []

            time.sleep(interval)

        if batch:
            self._send_batch(batch)

        logger.info("Producer stopped. Final stats: %s", self._stats)

    def stop(self):
        self._running = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AquaGuard Kinesis Producer")
    parser.add_argument("--stream",      default="aquaguard-water-sensors")
    parser.add_argument("--region",      default="us-east-1")
    parser.add_argument("--rate",        type=int, default=10, help="Records per second")
    parser.add_argument("--duration",    type=int, default=None, help="Seconds to run")
    parser.add_argument("--contaminate", type=int, default=None,
                        help="Trigger contamination after N seconds")
    args = parser.parse_args()

    producer = WaterQualityProducer(
        stream_name=args.stream,
        region=args.region,
        records_per_second=args.rate,
    )
    try:
        producer.run_continuous(
            duration_seconds=args.duration,
            contamination_after=args.contaminate,
        )
    except KeyboardInterrupt:
        producer.stop()
