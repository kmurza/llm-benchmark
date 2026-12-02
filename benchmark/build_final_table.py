import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary"
OUTPUT = SUMMARY / "final_results.csv"


def read_csv(filename):
    path = SUMMARY / filename
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    if value in ("", None):
        return ""
    return value


rows = []

for item in read_csv("sequential_summary.csv"):
    rows.append({
        "experiment": item["experiment"],
        "kv_cache": item["kv_cache"],
        "input_tokens": item["prompt_tokens_mean"],
        "output_tokens": item["output_tokens_mean"],
        "concurrency": 1,
        "repeats": item["repeats"],
        "ttft_mean_sec": item["ttft_sec_mean"],
        "ttft_median_sec": item["ttft_sec_median"],
        "tpot_mean_sec": item["tpot_sec_mean"],
        "tpot_median_sec": item["tpot_sec_median"],
        "latency_mean_sec": item["total_time_sec_mean"],
        "latency_median_sec": item["total_time_sec_median"],
        "output_tps_mean": item["output_tokens_per_sec_mean"],
        "output_tps_median": item["output_tokens_per_sec_median"],
        "p50_sec": "",
        "p95_sec": "",
        "aggregate_tps_mean": "",
        "aggregate_tps_median": "",
        "rss_peak_mean_mb": item["rss_peak_mb_mean"],
        "rss_peak_median_mb": item["rss_peak_mb_median"],
        "cached_tokens": "",
    })

batches = {
    x["experiment"]: x
    for x in read_csv("concurrent_batches_summary.csv")
}

for item in read_csv("concurrent_summary.csv"):

    if item["experiment"] in ("E4_concurrent", "E4_q8"):
        continue

    batch = batches.get(item["experiment"], {})

    rows.append({
        "experiment": item["experiment"],
        "kv_cache": item["kv_cache"],
        "input_tokens": 115,
        "output_tokens": 128,
        "concurrency": item["concurrency"],
        "repeats": item["requests"],
        "ttft_mean_sec": item["ttft_mean_sec"],
        "ttft_median_sec": item["ttft_median_sec"],
        "tpot_mean_sec": item["tpot_mean_sec"],
        "tpot_median_sec": item["tpot_median_sec"],
        "latency_mean_sec": item["latency_mean_sec"],
        "latency_median_sec": item["latency_median_sec"],
        "output_tps_mean": item["individual_tps_mean"],
        "output_tps_median": item["individual_tps_median"],
        "p50_sec": item["latency_p50_sec"],
        "p95_sec": item["latency_p95_sec"],
        "aggregate_tps_mean": batch.get("aggregate_tps_mean", ""),
        "aggregate_tps_median": batch.get("aggregate_tps_median", ""),
        "rss_peak_mean_mb": batch.get("rss_peak_mean_mb", ""),
        "rss_peak_median_mb": batch.get("rss_peak_median_mb", ""),
        "cached_tokens": "",
    })

for item in read_csv("prompt_cache_summary.csv"):
    rows.append({
        "experiment": "CACHE_LONG",
        "kv_cache": "f16",
        "input_tokens": item["prompt_tokens"],
        "output_tokens": 128,
        "concurrency": 1,
        "repeats": 1,
        "ttft_mean_sec": item["ttft_sec"],
        "ttft_median_sec": item["ttft_sec"],
        "tpot_mean_sec": item["tpot_sec"],
        "tpot_median_sec": item["tpot_sec"],
        "latency_mean_sec": item["total_time_sec"],
        "latency_median_sec": item["total_time_sec"],
        "output_tps_mean": item["output_tokens_per_sec"],
        "output_tps_median": item["output_tokens_per_sec"],
        "p50_sec": "",
        "p95_sec": "",
        "aggregate_tps_mean": "",
        "aggregate_tps_median": "",
        "rss_peak_mean_mb": item["rss_peak_mb"],
        "rss_peak_median_mb": item["rss_peak_mb"],
        "cached_tokens": item["cached_tokens"],
    })

if rows:
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Создан файл: {OUTPUT}")
    print(f"Всего строк: {len(rows)}")
else:
    print("Нет данных для итоговой таблицы.")
