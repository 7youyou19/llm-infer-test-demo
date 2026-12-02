"""真实 vLLM 后端（Linux + NVIDIA GPU）。

逻辑与最初版本的 core.py 保持一致：
- 加载 LLM，gpu_memory_utilization 默认 0.90
- reset_peak_memory 必须在模型加载完成之后、推理开始之前调用
- 峰值显存以 max_memory_allocated 为主指标（见 README 设计说明）
"""

from __future__ import annotations

from typing import Any, Optional

from ..params import GenParams
from .base import GenOutput


class VLLMBackend:
    name = "vllm"

    def __init__(
        self,
        model: str,
        gpu_memory_utilization: float = 0.90,
        max_model_len: Optional[int] = None,
    ) -> None:
        import torch  # 延迟导入：只有真正走 vllm 时才需要 CUDA 版 torch
        from vllm import LLM

        self._torch = torch
        kwargs = dict(
            model=model,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,   # 默认走 CUDA graph，推理更快；调试可临时设 True
        )
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        self.model = model
        self.llm = LLM(**kwargs)

    def reset_peak_memory(self) -> None:
        torch = self._torch
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()  # 确保 reset 之前的所有 CUDA 操作已完成

    def generate(self, texts: list[str], params: Any) -> list[GenOutput]:
        from vllm import SamplingParams

        if isinstance(params, GenParams):
            sp = SamplingParams(temperature=params.temperature, max_tokens=params.max_tokens)
        else:
            sp = params  # 允许直接传 vllm.SamplingParams

        outputs = self.llm.generate(texts, sp)
        result: list[GenOutput] = []
        for output in outputs:
            result.append(
                GenOutput(
                    text=output.outputs[0].text,
                    prompt_tokens=len(output.prompt_token_ids),
                    output_tokens=len(output.outputs[0].token_ids),
                )
            )
        return result

    def peak_memory_gib(self) -> tuple[float, float]:
        torch = self._torch
        allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        return allocated, reserved
