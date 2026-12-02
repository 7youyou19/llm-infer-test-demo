"""后端无关的生成参数。真实 vLLM 与 CPU mock 后端都接受它。"""

from dataclasses import dataclass


@dataclass
class GenParams:
    temperature: float = 0.0   # 评测默认贪心解码，保证可复现
    max_tokens: int = 256
