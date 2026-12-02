import csv
import json
import time
import uuid
import threading
import statistics
import urllib.request
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import psutil


BASE_URL = "http://127.0.0.1:8080"

N_BATCHES = 3
CONCURRENCY = 3

MAX_TOKENS = 128
TEMPERATURE = 0
SEED = 42
TARGET_TEXT_TOKENS = 85
EXPERIMENT_NAME = "E4_q8_c4096"

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "results" / "raw"
SUMMARY_DIR = ROOT / "results" / "summary"

RAW_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / "concurrent_results.csv"
BATCH_FILE = RAW_DIR / "concurrent_batches.csv"
SUMMARY_FILE = SUMMARY_DIR / "concurrent_summary.csv"


def post_json(endpoint, data, timeout=600):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def count_tokens(text):
    result = post_json("/tokenize", {"content": text})
    return len(result["tokens"])


def build_prompt():
    sentence = (
        "Explain how machine learning works in everyday life. "
        "Describe how computers learn patterns from examples, "
        "how training data is used, and give practical applications. "
    )

    prompt = ""

    while count_tokens(prompt) < TARGET_TEXT_TOKENS:
        prompt += sentence

    return prompt


def find_server_processes():
    processes = []

    for process in psutil.process_iter(["name"]):
        try:
            name = process.info["name"] or ""

            if "llama-server" in name.lower():
                processes.append(process)

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not processes:
        raise RuntimeError("llama-server process not found.")

    return processes


def get_rss_mb(processes):
    total = 0.0

    for process in processes:
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return total / (1024 * 1024)


def start_memory_monitor(processes):
    stop_event = threading.Event()
    measurements = [get_rss_mb(processes)]

    def monitor():
        while not stop_event.is_set():
            measurements.append(get_rss_mb(processes))
            stop_event.wait(0.05)

        measurements.append(get_rss_mb(processes))

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    return stop_event, thread, measurements


def run_single_request(prompt, batch_number, request_number,
                       experiment_id, barrier):

    request_data = {
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
    }

    body = json.dumps(
        request_data, ensure_ascii=False
    ).encode("utf-8")

    request = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    barrier.wait()

    start = time.perf_counter()
    first_token_time = None
    answer_parts = []
    usage_info = None

    with urllib.request.urlopen(request, timeout=600) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()

            if not line.startswith("data:"):
                continue

            payload = line[5:].strip()

            if payload == "[DONE]":
                break

            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if usage:
                usage_info = usage

            choices = chunk.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            content = delta.get("content", "")

            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()

                answer_parts.append(content)

    end = time.perf_counter()

    if first_token_time is None or usage_info is None:
        raise RuntimeError("Missing generated text or usage information.")

    prompt_tokens = usage_info["prompt_tokens"]
    output_tokens = usage_info["completion_tokens"]

    cached_tokens = usage_info.get(
        "prompt_tokens_details", {}
    ).get("cached_tokens", 0)

    ttft = first_token_time - start
    total_time = end - start
    generation_time = total_time - ttft

    if output_tokens > 1 and generation_time > 0:
        tpot = generation_time / (output_tokens - 1)
        output_tps = (output_tokens - 1) / generation_time
    else:
        tpot = None
        output_tps = None

    return {
        "experiment_id": experiment_id,
        "experiment": EXPERIMENT_NAME,
        "batch": batch_number,
        "request": request_number,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "ttft_sec": round(ttft, 4),
        "tpot_sec": round(tpot, 5) if tpot is not None else "",
        "total_time_sec": round(total_time, 4),
        "output_tokens_per_sec": (
            round(output_tps, 3) if output_tps is not None else ""
        ),
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "concurrency": CONCURRENCY,
    }


def append_to_csv(file_path, rows):
    if not rows:
        return

    file_exists = file_path.exists()

    with file_path.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)


def run_batch(prompt, batch_number, experiment_id, processes):
    print(f"\n========== BATCH {batch_number}/{N_BATCHES} ==========")

    rss_before = get_rss_mb(processes)

    stop_event, monitor_thread, rss_values = (
        start_memory_monitor(processes)
    )

    barrier = threading.Barrier(CONCURRENCY)
    batch_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = [
                executor.submit(
                    run_single_request,
                    prompt,
                    batch_number,
                    i + 1,
                    experiment_id,
                    barrier,
                )
                for i in range(CONCURRENCY)
            ]

            results = [future.result() for future in futures]

    finally:
        batch_end = time.perf_counter()
        stop_event.set()
        monitor_thread.join()

    batch_time = batch_end - batch_start
    total_output_tokens = sum(
        row["output_tokens"] for row in results
    )

    aggregate_tps = total_output_tokens / batch_time

    rss_after = get_rss_mb(processes)
    rss_peak = max(max(rss_values), rss_after)

    for row in results:
        print(
            f"Request {row['request']}: "
            f"TTFT={row['ttft_sec']} s, "
            f"total={row['total_time_sec']} s, "
            f"output TPS={row['output_tokens_per_sec']}"
        )

    print(f"Batch wall time: {batch_time:.3f} s")
    print(f"Aggregate throughput: {aggregate_tps:.3f} tokens/s")
    print(f"RSS before: {rss_before:.2f} MB")
    print(f"RSS after: {rss_after:.2f} MB")
    print(f"RSS peak: {rss_peak:.2f} MB")

    batch_summary = {
        "experiment_id": experiment_id,
        "experiment": EXPERIMENT_NAME,
        "batch": batch_number,
        "concurrency": CONCURRENCY,
        "batch_time_sec": round(batch_time, 4),
        "total_output_tokens": total_output_tokens,
        "aggregate_tokens_per_sec": round(aggregate_tps, 3),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "rss_peak_mb": round(rss_peak, 2),
    }

    return results, batch_summary


def create_summary(all_results, batch_summaries, experiment_id):
    latencies = [
        row["total_time_sec"]
        for row in all_results
    ]

    ttfts = [
        row["ttft_sec"]
        for row in all_results
    ]

    tpots = [
        row["tpot_sec"]
        for row in all_results
        if row["tpot_sec"] != ""
    ]

    individual_tps = [
        row["output_tokens_per_sec"]
        for row in all_results
        if row["output_tokens_per_sec"] != ""
    ]

    aggregate_values = [
        row["aggregate_tokens_per_sec"]
        for row in batch_summaries
    ]

    sorted_latencies = sorted(latencies)

    p50 = statistics.median(sorted_latencies)

    # Nearest-rank percentile
    p95_index = max(
        0,
        int(0.95 * len(sorted_latencies) + 0.999999) - 1
    )
    p95 = sorted_latencies[p95_index]

    summary = {
        "experiment_id": experiment_id,
        "experiment": EXPERIMENT_NAME,
        "batches": N_BATCHES,
        "total_requests": len(all_results),
        "concurrency": CONCURRENCY,

        "latency_mean_sec": round(
            statistics.mean(latencies), 4
        ),
        "latency_median_sec": round(
            statistics.median(latencies), 4
        ),
        "latency_p50_sec": round(p50, 4),
        "latency_p95_sec": round(p95, 4),

        "ttft_mean_sec": round(
            statistics.mean(ttfts), 4
        ),
        "tpot_mean_sec": round(
            statistics.mean(tpots), 5
        ) if tpots else "",

        "individual_tps_mean": round(
            statistics.mean(individual_tps), 3
        ) if individual_tps else "",

        "aggregate_tps_mean": round(
            statistics.mean(aggregate_values), 3
        ),
        "aggregate_tps_median": round(
            statistics.median(aggregate_values), 3
        ),
    }

    append_to_csv(SUMMARY_FILE, [summary])

    print("\n========== FINAL SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

def main():
    experiment_id = (
        EXPERIMENT_NAME
        + "_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:6]
    )

    print("Building prompt...")
    prompt = build_prompt()

    print("Prompt text tokens:", count_tokens(prompt))
    print("Experiment:", experiment_id)
    print("Concurrency:", CONCURRENCY)
    print("Batches:", N_BATCHES)
    print("Max output tokens:", MAX_TOKENS)

    processes = find_server_processes()

    all_results = []
    batch_summaries = []

    for batch_number in range(1, N_BATCHES + 1):
        results, batch_summary = run_batch(
            prompt,
            batch_number,
            experiment_id,
            processes,
        )

        all_results.extend(results)
        batch_summaries.append(batch_summary)

        # Сохраняем результаты каждого отдельного запроса
        append_to_csv(RAW_FILE, results)

        # Сохраняем сводку по пакету
        append_to_csv(BATCH_FILE, [batch_summary])

    create_summary(
        all_results,
        batch_summaries,
        experiment_id,
    )

    print("\nRaw results saved to:", RAW_FILE)
    print("Batch results saved to:", BATCH_FILE)
    print("Summary saved to:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
