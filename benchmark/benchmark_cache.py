import csv
import json
import time
import uuid
import threading
import statistics
import urllib.request
from pathlib import Path
from datetime import datetime

import psutil


BASE_URL = "http://127.0.0.1:8080"

N_REPEATS = 3
MAX_TOKENS = 128
TEMPERATURE = 0
SEED = 42


TARGET_TEXT_TOKENS = 1970

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "results" / "raw"
SUMMARY_DIR = ROOT / "results" / "summary"

RAW_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / "prompt_cache_results.csv"
SUMMARY_FILE = SUMMARY_DIR / "prompt_cache_summary.csv"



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
        raise RuntimeError(
            "llama-server process not found. "
            "Check that the server is running."
        )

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


def run_single_request(prompt, repeat_number, experiment_id):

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

    request_body = json.dumps(
        request_data,
        ensure_ascii=False
    ).encode("utf-8")

    request = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    processes = find_server_processes()

    rss_before = get_rss_mb(processes)

    stop_event, monitor_thread, rss_values = (
        start_memory_monitor(processes)
    )

    start = time.perf_counter()
    first_token_time = None
    answer_parts = []
    usage_info = None

    try:
        with urllib.request.urlopen(
            request, timeout=600
        ) as response:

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

    finally:
        end = time.perf_counter()
        stop_event.set()
        monitor_thread.join()

    if first_token_time is None:
        raise RuntimeError("No generated text received.")

    if usage_info is None:
        raise RuntimeError("API did not return usage information.")

    answer = "".join(answer_parts)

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

    rss_after = get_rss_mb(processes)
    rss_peak = max(max(rss_values), rss_after)

    result = {
        "experiment_id": experiment_id,
        "experiment": "CACHE_LONG_f16",
        "repeat": repeat_number,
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
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "concurrency": 1,
    }

    print(f"\n--- Repeat {repeat_number}/{N_REPEATS} ---")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nGenerated answer preview:")
    print(answer[:250])

    return result


def append_to_csv(file_path, rows):
    file_exists = file_path.exists()

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)


def create_summary(results, experiment_id):

    metrics = [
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

    summary = {
        "experiment_id": experiment_id,
        "experiment": "CACHE_LONG_f16",
        "repeats": len(results),
    }

    for metric in metrics:
        values = [
            float(row[metric])
            for row in results
            if row[metric] != ""
        ]

        if values:
            summary[metric + "_mean"] = round(
                statistics.mean(values), 5
            )

            summary[metric + "_median"] = round(
                statistics.median(values), 5
            )

    append_to_csv(SUMMARY_FILE, [summary])

    print("\n========== SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

def main():

    experiment_id = (
        "CACHE_LONG_f16" + datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )

    print("Building prompt...")
    prompt = build_prompt()

    print("Prompt text tokens:", count_tokens(prompt))
    print("Experiment:", experiment_id)
    print("Starting baseline benchmark...")

    results = []

    for repeat in range(1, N_REPEATS + 1):

        result = run_single_request(
            prompt,
            repeat,
            experiment_id
        )

        results.append(result)

        append_to_csv(RAW_FILE, [result])

    create_summary(results, experiment_id)

    print("\nRaw results saved to:", RAW_FILE)
    print("Summary saved to:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
