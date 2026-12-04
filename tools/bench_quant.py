"""Cross-precision (F32 vs Q8_0 vs Q4_0), kernel (scalar / avx2 / avx2-int8), PPL & optional llama.cpp benchmark."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run_cmd(args: list[str]) -> str:
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(args)}\n{proc.stderr}")
    return proc.stdout


def bench_generate(exe: Path, model: Path, prompt: Path, *, weights: str, impl: str, threads: int, max_new: int) -> dict:
    cmd = [
        str(exe), "generate", str(model),
        "--text-file", str(prompt),
        "--max-new", str(max_new),
        "--weights", weights,
        "--impl", impl,
        "--threads", str(threads),
        "--json",
    ]
    out = run_cmd(cmd).strip().splitlines()[-1]
    data = json.loads(out)
    dec_tok = max(1, int(data["decode_tokens"]))
    dec_ms = float(data["decode_ms"])
    pre_tok = max(1, int(data["prompt_tokens"]))
    pre_ms = float(data["prefill_ms"])
    eff_bytes = int(data.get("effective_weight_bytes", 0))
    decode_tok_s = 1000.0 * dec_tok / dec_ms if dec_ms > 0 else 0.0
    prefill_tok_s = 1000.0 * pre_tok / pre_ms if pre_ms > 0 else 0.0
    eff_gb_s = (eff_bytes * decode_tok_s) / 1e9 if eff_bytes > 0 else 0.0
    return {
        "model": model.name,
        "weights": weights,
        "impl": impl,
        "threads": threads,
        "prefill_ms_per_tok": round(pre_ms / pre_tok, 2),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_ms_per_tok": round(dec_ms / dec_tok, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "heap_weight_mib": round(int(data.get("heap_weight_bytes", 0)) / 1048576.0, 2),
        "mmap_weight_mib": round(int(data.get("mmap_weight_bytes", 0)) / 1048576.0, 2),
        "effective_bw_gb_s": round(eff_gb_s, 2),
    }


def bench_ppl(exe: Path, model: Path, corpus: Path, *, weights: str, impl: str, threads: int, max_tokens: int) -> dict:
    cmd = [
        str(exe), "perplexity", str(model),
        "--text-file", str(corpus),
        "--max-tokens", str(max_tokens),
        "--weights", weights,
        "--impl", impl,
        "--threads", str(threads),
        "--json",
    ]
    out = run_cmd(cmd).strip().splitlines()[-1]
    return json.loads(out)


def try_llamacpp_bench(llama_bench: Path | None, model: Path, threads: int) -> dict | None:
    if llama_bench is None or not llama_bench.exists():
        return None
    proc = subprocess.run(
        [str(llama_bench), "-m", str(model), "-t", str(threads), "-p", "32", "-n", "32", "-o", "json"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        return None
    try:
        items = json.loads(proc.stdout)
        tg = next((x for x in items if x.get("n_gen", 0) > 0), None)
        if tg:
            return {"model": model.name, "threads": threads, "decode_tok_s": round(float(tg["avg_ts"]), 2)}
    except Exception:
        m = re.search(r"tg\d+.*?\|\s*([\d.]+)", proc.stdout)
        if m:
            return {"model": model.name, "threads": threads, "decode_tok_s": float(m.group(1))}
    return None


def render_markdown(results: dict) -> str:
    lines = [
        "# M5 量化融合内核与跨精度实测报告",
        "",
        "## 1. 解码吞吐、内存占用与有效带宽对比",
        "",
        "| 模型 | 权重模式 | 内核 | 线程 | Decode (ms/tok) | Decode (tok/s) | Prefill (tok/s) | 堆权重 (MiB) | mmap 权重 (MiB) | 有效带宽 (GB/s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["throughput"]:
        lines.append(
            f"| {r['model']} | {r['weights']} | {r['impl']} | {r['threads']} | "
            f"{r['decode_ms_per_tok']:.2f} | **{r['decode_tok_s']:.2f}** | {r['prefill_tok_s']:.2f} | "
            f"{r['heap_weight_mib']:.1f} | {r['mmap_weight_mib']:.1f} | {r['effective_bw_gb_s']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. 跨精度困惑度（Perplexity）退化实测",
        "",
        "| 模型 | 权重模式 | 内核 | 评测 Token 数 | Mean NLL | Perplexity (↓) | 峰值 RSS (MiB) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for p in results["perplexity"]:
        lines.append(
            f"| {Path(p['model']).name} | {p['weights_mode']} | {p['impl']} | "
            f"{p['tokens_evaluated']} | {p['mean_nll']:.4f} | **{p['perplexity']:.4f}** | {p['peak_rss_mib']:.1f} |"
        )

    if results.get("llamacpp"):
        lines.extend(["", "## 3. 同机 `llama.cpp` 对比", ""])
        for item in results["llamacpp"]:
            lines.append(f"- `{item['model']}` ({item['threads']}T): llama.cpp = **{item['decode_tok_s']} tok/s**")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zeninfer M5 quantized kernels & perplexity")
    parser.add_argument("--exe", default="build/zeninfer.exe")
    parser.add_argument("--prompt", default="examples/prompt.txt")
    parser.add_argument("--corpus", default="examples/ppl_corpus.txt")
    parser.add_argument("--quick", action="store_true", help="Faster run with fewer threads/tokens")
    parser.add_argument("--full", action="store_true", help="Full sweep across 1/2/4/8 threads")
    parser.add_argument("--llamacpp-bench", default=None)
    parser.add_argument("--out-json", default="docs/M5-bench-results.json")
    parser.add_argument("--out-md", default="docs/M5-report.md")
    args = parser.parse_args()

    exe = Path(args.exe)
    prompt = Path(args.prompt)
    corpus = Path(args.corpus)
    m_fp16 = Path("models/qwen2.5-0.5b-instruct-fp16.gguf")
    m_q8 = Path("models/qwen2.5-0.5b-instruct-q8_0.gguf")
    m_q4 = Path("models/qwen2.5-0.5b-instruct-q4_0.gguf")

    max_new = 16 if args.quick else 32
    ppl_tokens = 256 if args.quick else 512

    configs: list[tuple[Path, str, str, int]] = []
    if args.full:
        configs = [
            (m_q8, "f32", "avx2", 4),
            (m_q8, "native", "avx2", 4),
            (m_q8, "native", "avx2-int8", 1),
            (m_q8, "native", "avx2-int8", 2),
            (m_q8, "native", "avx2-int8", 4),
            (m_q8, "native", "avx2-int8", 8),
            (m_q4, "native", "avx2", 4),
            (m_q4, "native", "avx2-int8", 1),
            (m_q4, "native", "avx2-int8", 2),
            (m_q4, "native", "avx2-int8", 4),
            (m_q4, "native", "avx2-int8", 8),
        ]
    else:
        configs = [
            (m_q8, "f32", "avx2", 4),
            (m_q8, "native", "avx2", 4),
            (m_q8, "native", "avx2-int8", 4),
            (m_q4, "native", "avx2", 4),
            (m_q4, "native", "avx2-int8", 4),
            (m_q4, "native", "avx2-int8", 8),
        ]

    throughput = []
    for model, wmode, impl, th in configs:
        if not model.exists():
            continue
        print(f"[bench] {model.name} weights={wmode} impl={impl} threads={th} ...", file=sys.stderr)
        throughput.append(bench_generate(exe, model, prompt, weights=wmode, impl=impl, threads=th, max_new=max_new))

    ppl_configs = [
        (m_fp16, "f32", "avx2", 4),
        (m_q8, "native", "avx2", 4),
        (m_q8, "native", "avx2-int8", 4),
        (m_q4, "native", "avx2", 4),
        (m_q4, "native", "avx2-int8", 4),
    ]
    perplexity = []
    for model, wmode, impl, th in ppl_configs:
        if not model.exists():
            continue
        print(f"[ppl]   {model.name} weights={wmode} impl={impl} ...", file=sys.stderr)
        perplexity.append(bench_ppl(exe, model, corpus, weights=wmode, impl=impl, threads=th, max_tokens=ppl_tokens))

    llamacpp = []
    lb_path = Path(args.llamacpp_bench) if args.llamacpp_bench else None
    for m in (m_q8, m_q4):
        if m.exists():
            res = try_llamacpp_bench(lb_path, m, 4)
            if res:
                llamacpp.append(res)

    payload = {"throughput": throughput, "perplexity": perplexity, "llamacpp": llamacpp}
    Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(payload)
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
