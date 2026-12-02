"""共享的评测记录数据结构。字段顺序即 CSV 列顺序。"""

from dataclasses import dataclass


@dataclass
class EvalRecord:
    """单条 prompt 的评测记录。字段顺序即 CSV 列顺序。"""
    prompt_id: str
    category: str
    prompt_text: str
    output_text: str
    prompt_tokens: int
    output_tokens: int
    batch_latency_s: float          # 整个 batch 的端到端时延
    per_item_latency_s: float        # batch_latency_s / batch_size，近似单条时延
    peak_allocated_gib: float        # torch 分配器活跃张量的峰值（推荐主指标）
    peak_reserved_gib: float         # torch 分配器保留的峰值（参考指标）
