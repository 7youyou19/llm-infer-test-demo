"""
vLLM 离线批量推理 + 指标采集的核心模块（后端无关）。

设计原则：
- 不包含任何 CLI 逻辑，只负责“选择后端 → 批量推理 → 返回结构化记录”
- 通过 GenerationBackend 抽象，同一套 run_batch 可跑真实 vLLM 或 CPU mock
- 时延 / 显存口径由后端提供，run_batch 负责统一的 per_item 计算与记录拼装
"""

from __future__ import annotations

import importlib.util
import time
from typing import Optional

from .backends.base import GenOutput, GenerationBackend  # noqa: F401 (re-export)
from .params import GenParams
from .records import EvalRecord

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"


def vllm_available() -> bool:
    """当前环境是否安装了 vLLM（不做真实导入，避免 Windows 上触发 CUDA 报错）。"""
    return importlib.util.find_spec("vllm") is not None


def build_backend(
    kind: str = "auto",
    model: str = DEFAULT_MODEL,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
) -> GenerationBackend:
    """按 kind 构建后端。

    kind:
      - "auto": 装了 vllm 用真实后端，否则回退 mock
      - "vllm": 强制真实 vLLM（Linux + GPU）
      - "mock": 强制 CPU mock
    """
    if kind == "auto":
        kind = "vllm" if vllm_available() else "mock"
    if kind == "mock":
        from .backends.mock_backend import MockBackend

        return MockBackend()
    if kind == "vllm":
        if not vllm_available():
            raise RuntimeError(
                "backend 'vllm' 需要 cuda extra（Linux + NVIDIA GPU）。"
                "请用 `uv sync --extra cuda` 安装，或在 CPU/Windows 上用 `--backend mock`。"
            )
        from .backends.vllm_backend import VLLMBackend

        return VLLMBackend(
            model=model,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
    raise ValueError(f"unknown backend kind: {kind!r} (expected auto|vllm|mock)")


def build_llm(
    model: str = DEFAULT_MODEL,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
) -> GenerationBackend:
    """兼容旧调用名：等价于 build_backend('vllm', ...)。"""
    return build_backend(
        "vllm",
        model=model,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )


def run_batch(
    backend: GenerationBackend,
    prompts: list[dict],
    params: GenParams,
) -> list[EvalRecord]:
    """
    对一组 prompt 执行批量推理，返回每条 prompt 的 EvalRecord。

    关键顺序：reset_peak_memory() 必须在推理开始之前调用（真实后端内部
    会先 torch.cuda.reset_peak_memory_stats() 再 synchronize）。模型权重
    在 build 阶段已加载完成，所以这里测到的是“推理阶段”的峰值。
    """
    backend.reset_peak_memory()

    texts = [p["text"] for p in prompts]

    start = time.perf_counter()
    outputs: list[GenOutput] = backend.generate(texts, params)
    batch_elapsed = time.perf_counter() - start

    peak_allocated, peak_reserved = backend.peak_memory_gib()
    per_item = batch_elapsed / len(prompts) if prompts else 0.0

    records: list[EvalRecord] = []
    for prompt, output in zip(prompts, outputs):
        records.append(
            EvalRecord(
                prompt_id=prompt["id"],
                category=prompt["category"],
                prompt_text=prompt["text"],
                output_text=output.text,
                prompt_tokens=output.prompt_tokens,
                output_tokens=output.output_tokens,
                batch_latency_s=batch_elapsed,
                per_item_latency_s=per_item,
                peak_allocated_gib=peak_allocated,
                peak_reserved_gib=peak_reserved,
            )
        )
    return records
