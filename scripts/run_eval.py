"""
命令行入口：读 prompts/eval_prompts.json，跑批量推理，写 results/eval_results.csv。

用法：
    # CPU mock（Windows / 无 GPU 也能跑通链路）
    uv run python scripts/run_eval.py --backend mock

    # 真实 vLLM（Linux + NVIDIA GPU）
    uv run python scripts/run_eval.py --backend vllm
    uv run python scripts/run_eval.py --backend vllm --model Qwen/Qwen2.5-7B-Instruct --max-tokens 128
"""

import argparse
import csv
import json
from pathlib import Path

from vllm_eval.core import build_backend, run_batch
from vllm_eval.params import GenParams
from vllm_eval.records import EvalRecord

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
PROMPTS_PATH = Path("prompts/eval_prompts.json")
OUTPUT_PATH = Path("results/eval_results.csv")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "mock"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--prompts", default=str(PROMPTS_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    return parser.parse_args()


def main():
    args = parse_args()

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))

    backend = build_backend(
        args.backend,
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    params = GenParams(temperature=args.temperature, max_tokens=args.max_tokens)

    records = run_batch(backend, prompts, params)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(EvalRecord.__dataclass_fields__.keys())
        )
        writer.writeheader()
        for r in records:
            writer.writerow(r.__dict__)

    # 打印一个极简汇总，方便不打开 CSV 也能看到关键数字
    print(f"\nbackend: {getattr(backend, 'name', '?')}")
    print(f"wrote {len(records)} rows -> {output}")
    print(f"batch latency: {records[0].batch_latency_s:.2f}s "
          f"({records[0].per_item_latency_s:.2f}s/item approx)")
    print(f"peak allocated: {records[0].peak_allocated_gib:.2f} GiB")
    print(f"peak reserved:  {records[0].peak_reserved_gib:.2f} GiB")


if __name__ == "__main__":
    main()
