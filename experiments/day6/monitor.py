import csv
import time
import requests

from prometheus_client.parser import (
    text_string_to_metric_families,
)

URL = "http://127.0.0.1:8000/metrics"

METRICS = {
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
}

with open("results/vllm_metrics.csv", "w") as file:

    writer = csv.writer(file)

    writer.writerow([
        "timestamp",
        "kv_cache_percent",
        "running_requests",
        "waiting_requests",
    ])

    while True:
        response = requests.get(URL, timeout=5)
        response.raise_for_status()

        values = {}

        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                if sample.name in METRICS:
                    values[sample.name] = sample.value

        cache = values.get("vllm:kv_cache_usage_perc")

        writer.writerow([
            time.time(),
            cache * 100 if cache is not None else "",
            values.get("vllm:num_requests_running", ""),
            values.get("vllm:num_requests_waiting", ""),
        ])

        file.flush()
        time.sleep(1)