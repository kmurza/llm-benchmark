import csv
import math
import statistics
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
SUMMARY = ROOT / "results" / "summary"
SUMMARY.mkdir(parents=True, exist_ok=True)

CACHE_EXPERIMENT_ID = "CACHE_LONG_f1620261202_171000_4205d7"


def read_csv(filename):
    path = RAW / filename
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(filename, rows):
    if not rows:
        print(f"Нет данных для {filename}")
        return

    path = SUMMARY / filename

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Создан файл: {path}")


def number(row, field):
    value = row.get(field, "")
    return float(value) if value not in ("", None) else None


def stats(values):
    values = [v for v in values if v is not None]

    if not values:
        return None, None

    return statistics.mean(values), statistics.median(values)


def rounded(value):
    return round(value, 5) if value is not None else ""


sequential_rows = []

files = [
    ("benchmark_results.csv", "f16"),
    ("benchmark_q8_results.csv", "q8_0"),
]

for filename, kv_cache in files:
    data = read_csv(filename)

    groups = defaultdict(list)

    for row in data:
        groups[row["experiment"]].append(row)

    for experiment, rows in groups.items():
        if experiment == "2_long_output":
            experiment_name = "E2_long_output"
        else:
            experiment_name = experiment

        result = {
            "experiment": experiment_name,
            "kv_cache": kv_cache,
            "repeats": len(rows),
        }

        fields = [
            "prompt_tokens",
            "output_tokens",
            "ttft_sec",
            "tpot_sec",
            "total_time_sec",
            "output_tokens_per_sec",
            "rss_before_mb",
            "rss_after_mb",
            "rss_peak_mb",
        ]

        for field in fields:
            values = [number(row, field) for row in rows]
            mean, median = stats(values)

            result[field + "_mean"] = rounded(mean)
            result[field + "_median"] = rounded(median)

        sequential_rows.append(result)

write_csv("sequential_summary.csv", sequential_rows)


concurrent_data = read_csv("concurrent_results.csv")

concurrent_groups = defaultdict(list)

for row in concurrent_data:
    concurrent_groups[row["experiment"]].append(row)


def nearest_rank_p95(values):
    values = sorted(values)

    if not values:
        return None

    index = math.ceil(0.95 * len(values)) - 1
    return values[index]


concurrent_rows = []

for experiment, rows in concurrent_groups.items():
    first = rows[0]

    latency = [number(r, "total_time_sec") for r in rows]
    ttft = [number(r, "ttft_sec") for r in rows]
    tpot = [number(r, "tpot_sec") for r in rows]
    individual_tps = [
        number(r, "output_tokens_per_sec") for r in rows
    ]

    latency_mean, latency_median = stats(latency)
    ttft_mean, ttft_median = stats(ttft)
    tpot_mean, tpot_median = stats(tpot)
    tps_mean, tps_median = stats(individual_tps)

    kv_cache = "q8_0" if "_q8" in experiment else "f16"

    result = {
        "experiment": experiment,
        "kv_cache": kv_cache,
        "concurrency": first["concurrency"],
        "requests": len(rows),
        "latency_mean_sec": rounded(latency_mean),
        "latency_median_sec": rounded(latency_median),
        "latency_p50_sec": rounded(latency_median),
        "latency_p95_sec": rounded(nearest_rank_p95(latency)),
        "ttft_mean_sec": rounded(ttft_mean),
        "ttft_median_sec": rounded(ttft_median),
        "tpot_mean_sec": rounded(tpot_mean),
        "tpot_median_sec": rounded(tpot_median),
        "individual_tps_mean": rounded(tps_mean),
        "individual_tps_median": rounded(tps_median),
    }

    concurrent_rows.append(result)

write_csv("concurrent_summary.csv", concurrent_rows)


batch_data = read_csv("concurrent_batches.csv")

batch_groups = defaultdict(list)

for row in batch_data:
    batch_groups[row["experiment"]].append(row)

batch_rows = []

for experiment, rows in batch_groups.items():
    first = rows[0]

    batch_times = [number(r, "batch_time_sec") for r in rows]
    aggregate_tps = [
        number(r, "aggregate_output_tps") for r in rows
    ]
    rss_peak = [number(r, "rss_peak_mb") for r in rows]

    time_mean, time_median = stats(batch_times)
    tps_mean, tps_median = stats(aggregate_tps)
    rss_mean, rss_median = stats(rss_peak)

    kv_cache = "q8_0" if "_q8" in experiment else "f16"

    batch_rows.append({
        "experiment": experiment,
        "kv_cache": kv_cache,
        "concurrency": first.get("concurrency", ""),
        "batches": len(rows),
        "batch_time_mean_sec": rounded(time_mean),
        "batch_time_median_sec": rounded(time_median),
        "aggregate_tps_mean": rounded(tps_mean),
        "aggregate_tps_median": rounded(tps_median),
        "rss_peak_mean_mb": rounded(rss_mean),
        "rss_peak_median_mb": rounded(rss_median),
    })

write_csv("concurrent_batches_summary.csv", batch_rows)



cache_data = read_csv("prompt_cache_results.csv")

cache_rows = [
    row for row in cache_data
    if row["experiment_id"] == CACHE_EXPERIMENT_ID
]

cache_rows.sort(key=lambda row: int(row["repeat"]))

if len(cache_rows) != 3:
    raise ValueError(
        f"Ожидалось 3 повтора cache-эксперимента, "
        f"найдено: {len(cache_rows)}"
    )

cache_summary = []

for row in cache_rows:
    cache_summary.append({
        "repeat": row["repeat"],
        "prompt_tokens": row["prompt_tokens"],
        "cached_tokens": row["cached_tokens"],
        "ttft_sec": row["ttft_sec"],
        "tpot_sec": row["tpot_sec"],
        "total_time_sec": row["total_time_sec"],
        "output_tokens_per_sec": row["output_tokens_per_sec"],
        "rss_peak_mb": row["rss_peak_mb"],
        "cache_status": (
            "cold" if int(row["cached_tokens"]) == 0 else "warm"
        ),
    })

write_csv("prompt_cache_summary.csv", cache_summary)


print("\nВсе сводные таблицы сформированы.")
