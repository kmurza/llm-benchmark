import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "results" / "summary" / "final_results.csv"
PLOTS_DIR = ROOT / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_data():
    with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def number(row, field):
    value = row.get(field, "")
    return float(value) if value not in ("", None) else None


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Создан график: plots/{filename}")


data = load_data()

# Последовательные эксперименты
sequential = [
    row for row in data
    if row["concurrency"] == "1"
    and row["experiment"] in {
        "E0_baseline", "E1_long_input", "E2_long_output",
        "E0_q8", "E1_q8", "E2_q8"
    }
]

order = ["E0", "E1", "E2"]
labels = ["Короткий вход\n128 выходных токенов",
          "Длинный вход\n128 выходных токенов",
          "Короткий вход\n512 выходных токенов"]

configs = {
    "f16": ["E0_baseline", "E1_long_input", "E2_long_output"],
    "q8_0": ["E0_q8", "E1_q8", "E2_q8"],
}


def grouped_sequential_plot(field, ylabel, title, filename):
    x = np.arange(len(order))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (cache, experiments) in enumerate(configs.items()):
        values = []
        for experiment in experiments:
            row = next(r for r in sequential if r["experiment"] == experiment)
            values.append(number(row, field))

        ax.bar(x + (i - 0.5) * width, values, width, label=cache)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Тип KV cache")
    ax.grid(axis="y", alpha=0.3)

    save_plot(fig, filename)


grouped_sequential_plot(
    "latency_mean_sec",
    "Задержка, секунды",
    "Влияние длины входа и генерации на задержку",
    "01_sequential_latency.png",
)

grouped_sequential_plot(
    "output_tps_mean",
    "Токенов в секунду",
    "Скорость генерации в последовательных экспериментах",
    "02_sequential_throughput.png",
)

grouped_sequential_plot(
    "rss_peak_mean_mb",
    "RSS, МБ",
    "Использование оперативной памяти",
    "03_sequential_rss.png",
)


# Конкурентные эксперименты
concurrent = [
    row for row in data
    if int(row["concurrency"]) > 1
]

concurrency_values = [2, 3]
cache_types = ["f16", "q8_0"]


def concurrent_plot(field, ylabel, title, filename):
    x = np.arange(len(concurrency_values))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, cache in enumerate(cache_types):
        values = []
        for concurrency in concurrency_values:
            row = next(
                r for r in concurrent
                if r["kv_cache"] == cache
                and int(r["concurrency"]) == concurrency
            )
            values.append(number(row, field))

        ax.bar(x + (i - 0.5) * width, values, width, label=cache)

    ax.set_xticks(x)
    ax.set_xticklabels(["2 параллельных запроса",
                        "3 параллельных запроса"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Тип KV cache")
    ax.grid(axis="y", alpha=0.3)

    save_plot(fig, filename)


concurrent_plot(
    "aggregate_tps_mean",
    "Токенов в секунду",
    "Совокупная пропускная способность при конкурентности",
    "04_concurrent_throughput.png",
)

concurrent_plot(
    "p95_sec",
    "Задержка, секунды",
    "95-й перцентиль задержки при конкурентности",
    "05_concurrent_p95.png",
)


cache_rows = [
    row for row in data
    if row["experiment"] == "CACHE_LONG"
]

cache_rows.sort(key=lambda r: number(r, "ttft_mean_sec"))

cache_labels = ["Первый запрос\n(cold)", "Второй запрос\n(warm)",
                "Третий запрос\n(warm)"]


def prompt_cache_plot(field, ylabel, title, filename):
    values = [number(row, field) for row in cache_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(cache_labels, values)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    save_plot(fig, filename)


prompt_cache_plot(
    "ttft_mean_sec",
    "TTFT, секунды",
    "Влияние prompt cache на время до первого токена",
    "06_prompt_cache_ttft.png",
)

prompt_cache_plot(
    "latency_mean_sec",
    "Задержка, секунды",
    "Влияние prompt cache на полную задержку",
    "07_prompt_cache_latency.png",
)


print("\nВсе графики успешно построены.")