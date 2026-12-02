import csv
from pathlib import Path

path = Path("results/raw/concurrent_batches.csv")

rows = [
    # f16, concurrency = 2
    ["E2_concurrent", 2, 1, 19.839, 12.904, 2389.39],
    ["E2_concurrent", 2, 2, 22.606, 11.325, 2398.32],
    ["E2_concurrent", 2, 3, 21.771, 11.759, 2407.00],

    # f16, concurrency = 3
    ["E4_concurrent", 3, 1, 29.453, 13.038, 2468.69],
    ["E4_concurrent", 3, 2, 31.298, 12.269, 2477.42],
    ["E4_concurrent", 3, 3, 31.107, 12.344, 2486.12],

    # q8_0, concurrency = 2
    ["E3_q8", 2, 1, 27.395, 9.345, 2325.27],
    ["E3_q8", 2, 2, 28.133, 9.100, 2329.95],
    ["E3_q8", 2, 3, 28.887, 8.862, 2329.94],

    # q8_0, concurrency = 3
    ["E4_q8", 3, 1, 37.078, 10.357, 2367.11],
    ["E4_q8", 3, 2, 38.002, 10.105, 2380.46],
    ["E4_q8", 3, 3, 37.468, 10.249, 2380.46],
]

with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "experiment",
        "concurrency",
        "batch",
        "batch_time_sec",
        "aggregate_output_tps",
        "rss_peak_mb",
    ])
    writer.writerows(rows)

print(f"Обновлён файл: {path}")
print(f"Количество пакетов: {len(rows)}")
