"""CPU 版 mock 后端：不依赖 vLLM / CUDA / torch。

用途：
- 在 Windows 或任意无 GPU 环境跑通「批量推理 → 指标采集 → CSV」链路
- 让同一套 pytest 在本地 / CI 上有一个确定性的绿勾

注意：这里输出的时延与显存都是**模拟值**，只用于验证 harness 逻辑，
不能当作真实硬件性能。真实指标请用 --backend vllm 在 Linux GPU 上跑。
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from ..params import GenParams
from .base import GenOutput


def _stable_hash(s: str) -> int:
    """跨进程稳定的哈希（不用 Python 内置 hash，避免 PYTHONHASHSEED 影响）。"""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


class MockBackend:
    name = "mock"

    def __init__(self, base_allocated_gib: float = 4.6, simulate_latency: bool = True) -> None:
        self._base = base_allocated_gib
        self._simulate = simulate_latency
        self._alloc = 0.0
        self._reserved = 0.0

    def reset_peak_memory(self) -> None:
        self._alloc = 0.0
        self._reserved = 0.0

    def _unpack(self, params: Any) -> tuple[float, int]:
        if isinstance(params, GenParams):
            return params.temperature, params.max_tokens
        if isinstance(params, dict):
            return float(params.get("temperature", 0.0)), int(params.get("max_tokens", 256))
        return float(getattr(params, "temperature", 0.0)), int(getattr(params, "max_tokens", 256))

    def generate(self, texts: list[str], params: Any) -> list[GenOutput]:
        _temperature, max_tokens = self._unpack(params)
        max_tokens = max(1, max_tokens)

        outputs: list[GenOutput] = []
        total_tokens = 0
        for text in texts:
            seed = _stable_hash(text)
            prompt_tokens = max(1, len(text) // 2 + 5)
            # 输出长度确定性地落在 [1, max_tokens] 区间
            cap = max(1, min(64, max_tokens))
            output_tokens = max(1, min(max_tokens, 8 + seed % cap))
            total_tokens += prompt_tokens + output_tokens
            body = (
                f"[mock:{seed % 1000:03d}] 这是 mock 后端为「{text[:24]}」"
                f"生成的占位回答，用于验证评测链路。"
            )
            outputs.append(
                GenOutput(text=body, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
            )

        if self._simulate:
            # 极小的模拟时延，让 per_item_latency 有非零值，同时不拖慢测试
            time.sleep(min(0.05, 0.0005 * total_tokens))

        # 模拟峰值显存：随 batch 大小与 token 数轻微增长，始终远低于 24 GiB
        self._alloc = self._base + 0.02 * len(texts) + 1e-6 * total_tokens
        self._reserved = self._alloc + 0.8
        return outputs

    def peak_memory_gib(self) -> tuple[float, float]:
        return self._alloc, self._reserved
