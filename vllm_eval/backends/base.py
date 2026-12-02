"""后端抽象：让 run_batch 与具体推理实现解耦。

- 真实实现见 vllm_backend.VLLMBackend（Linux + NVIDIA GPU）
- 无 GPU 的 CPU 实现见 mock_backend.MockBackend（Windows / CI 可跑）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class GenOutput:
    """单条 prompt 的原始生成结果（后端返回，尚未拼装成 EvalRecord）。"""
    text: str
    prompt_tokens: int
    output_tokens: int


@runtime_checkable
class GenerationBackend(Protocol):
    """所有后端需要实现的最小接口。"""

    name: str

    def reset_peak_memory(self) -> None:
        """在推理开始前重置峰值显存统计。"""
        ...

    def generate(self, texts: list[str], params: Any) -> list[GenOutput]:
        """批量生成，返回与 texts 等长的结果列表。"""
        ...

    def peak_memory_gib(self) -> tuple[float, float]:
        """返回 (peak_allocated_gib, peak_reserved_gib)。"""
        ...
