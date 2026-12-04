"""Benchmark zeninfer M6 OpenAI-compatible SSE server and Prefix KV Cache TTFT reduction."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

SHARED_SYSTEM_PROMPT = (
    "You are DataPilot, an enterprise data warehouse SQL assistant operating on a 32-table game analytics warehouse. "
    "Follow these strict rules on every query: "
    "1. Always generate read-only SQLite SELECT queries using verified tables (ods_user_register_log, ods_user_login_log, "
    "ods_payment_order_log, ods_refund_log, dwd_user_profile, dwd_payment_detail, dwd_channel_attribution, "
    "dws_user_daily_metrics, dws_retention_cohort_base, ads_kpi_daily_overview, ads_channel_ltv_report). "
    "2. Net revenue must subtract actual refunds (use dwd_payment_detail.net or subtract ods_refund_log.refund). "
    "3. Retention cohorts must filter out immature cohorts using d1 IS NOT NULL or d7 IS NOT NULL. "
    "4. Always protect division with 1.0 * numerator / NULLIF(denominator, 0) and avoid integer division truncation. "
    "5. Prefer concise, accurate answers explaining which layer (ODS/DWD/DWS/ADS) and join keys are used. "
    "6. Never emit DDL, DML, PRAGMA, ATTACH, or multi-statement SQL; keep answers deterministic and verifiable."
)

USER_TURNS = [
    "Explain in one sentence what KV cache does.",
    "Explain in one sentence what Q4_0 quantization saves.",
    "Explain in one sentence what ARPU measures.",
    "Explain in one sentence what a JOIN key does.",
    "Explain in one sentence why prefix caching lowers TTFT.",
]


def wait_health(base_url: str, timeout_s: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {base_url}")


def post_chat(base_url: str, user_msg: str, *, stream: bool, max_tokens: int = 16) -> dict:
    payload = json.dumps({
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "text": data["choices"][0]["message"]["content"],
                "ttft_ms": float(data["timings"]["ttft_ms"]),
                "tpot_ms": float(data["timings"]["tpot_ms"]),
                "prefix_cached_tokens": int(data["timings"]["prefix_cached_tokens"]),
                "prompt_tokens": int(data["usage"]["prompt_tokens"]),
                "completion_tokens": int(data["usage"]["completion_tokens"]),
                "client_total_ms": (time.perf_counter() - t0) * 1000.0,
            }

    first_delta_ms = None
    pieces: list[str] = []
    timings: dict = {}
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            delta = chunk["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                if first_delta_ms is None:
                    first_delta_ms = (time.perf_counter() - t0) * 1000.0
                pieces.append(delta["content"])
            if "timings" in chunk:
                timings = chunk["timings"]
    return {
        "text": "".join(pieces),
        "ttft_ms": float(timings.get("ttft_ms", first_delta_ms or 0.0)),
        "client_ttft_ms": first_delta_ms or 0.0,
        "tpot_ms": float(timings.get("tpot_ms", 0.0)),
        "prefix_cached_tokens": int(timings.get("prefix_cached_tokens", 0)),
        "prompt_tokens": int(timings.get("prompt_tokens", 0)),
        "completion_tokens": int(timings.get("completion_tokens", 0)),
        "client_total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_mode(exe: Path, model: Path, threads: int, port: int, prefix_cache: bool) -> dict:
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(exe), "serve", str(model),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--threads", str(threads),
            "--ctx", "1024",
            "--prefix-cache", "on" if prefix_cache else "off",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = wait_health(base_url)
        # Verify stream == non-stream deterministic parity on turn 0
        non_stream = post_chat(base_url, USER_TURNS[0], stream=False, max_tokens=12)
        stream_same = post_chat(base_url, USER_TURNS[0], stream=True, max_tokens=12)
        parity_ok = non_stream["text"] == stream_same["text"]

        turns = []
        for idx, msg in enumerate(USER_TURNS):
            res = post_chat(base_url, msg, stream=True, max_tokens=12)
            turns.append({"turn": idx + 1, **res})
        health_after = wait_health(base_url)
        warm_turns = turns[1:]  # turns 2..5 share the long system prompt prefix
        avg_warm_ttft = sum(t["ttft_ms"] for t in warm_turns) / len(warm_turns)
        avg_cached = sum(t["prefix_cached_tokens"] for t in warm_turns) / len(warm_turns)
        return {
            "prefix_cache": prefix_cache,
            "stream_nonstream_parity": parity_ok,
            "avg_warm_ttft_ms": round(avg_warm_ttft, 2),
            "avg_prefix_cached_tokens": round(avg_cached, 1),
            "prompt_tokens": turns[0]["prompt_tokens"],
            "turns": turns,
            "health_start": health,
            "health_end": health_after,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zeninfer SSE server & Prefix KV Cache")
    parser.add_argument("--exe", default="build/zeninfer.exe")
    parser.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_0.gguf")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--out", default="docs/M6-server-bench.json")
    args = parser.parse_args()

    exe = Path(args.exe)
    model = Path(args.model)

    off_res = run_mode(exe, model, args.threads, args.port, prefix_cache=False)
    on_res = run_mode(exe, model, args.threads, args.port + 1, prefix_cache=True)

    assert off_res["stream_nonstream_parity"], "Stream != non-stream with prefix_cache=off!"
    assert on_res["stream_nonstream_parity"], "Stream != non-stream with prefix_cache=on!"
    assert on_res["avg_prefix_cached_tokens"] > 100, "Prefix cache did not hit!"

    speedup = off_res["avg_warm_ttft_ms"] / max(0.01, on_res["avg_warm_ttft_ms"])
    reduction_pct = (1.0 - on_res["avg_warm_ttft_ms"] / max(0.01, off_res["avg_warm_ttft_ms"])) * 100.0
    report = {
        "model": model.name,
        "threads": args.threads,
        "prefix_cache_off": off_res,
        "prefix_cache_on": on_res,
        "warm_ttft_speedup": round(speedup, 2),
        "warm_ttft_reduction_pct": round(reduction_pct, 1),
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"# zeninfer M6 SSE Server & Prefix KV Cache Benchmark ({model.name}, {args.threads}T)")
    print(f"- Stream vs Non-Stream Parity (temp=0): PASS")
    print(f"- Shared Prompt Length: {on_res['prompt_tokens']} tokens (avg cached prefix: {on_res['avg_prefix_cached_tokens']:.0f} tokens)")
    print(f"- Prefix Cache OFF warm TTFT: {off_res['avg_warm_ttft_ms']:.2f} ms")
    print(f"- Prefix Cache ON  warm TTFT: {on_res['avg_warm_ttft_ms']:.2f} ms")
    print(f"- Warm TTFT Speedup: {speedup:.2f}x (-{reduction_pct:.1f}%)")


if __name__ == "__main__":
    main()
