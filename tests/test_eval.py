"""
pytest 自动化测试（同一套代码，两条后端轨道通用）。

后端由环境变量 VLLM_EVAL_BACKEND 决定：
    uv run pytest tests/ -v                     # auto：无 GPU 自动走 mock
    VLLM_EVAL_BACKEND=mock uv run pytest -v     # 强制 CPU mock
    VLLM_EVAL_BACKEND=vllm uv run pytest -v     # 真实 vLLM（Linux + GPU）

断言策略：不断言具体输出文本（即使 temperature=0，不同 vLLM 版本/
不同 GPU 架构之间仍可能有细微数值差异）。断言结构性质：
- 输出非空
- output_tokens > 0
- 时延在合理阈值内
- 峰值显存不超过预算
这才是评测脚本应该做的回归检查：抓住“坏了”，而不是“每一句话都一模一样”。
"""

import pytest

from vllm_eval.core import run_batch


# 用 parametrize 把 prompt 作为测试 ID 暴露出来，
# pytest -k short_001 可以只跑这一条，调试非常方便。
PARAM_PROMPTS = [
    pytest.param(
        {"id": "short_001", "category": "short",
         "text": "用一句话解释什么是 Transformer。"},
        id="short_001",
    ),
    pytest.param(
        {"id": "mid_001", "category": "mid",
         "text": "请分三点说明为什么 KV Cache 随上下文长度增长。"},
        id="mid_001",
    ),
]


@pytest.mark.parametrize("prompt", PARAM_PROMPTS)
def test_generation_non_empty(llm, sampling_params, prompt):
    """最基本的正确性检查：模型确实生成了非空内容。"""
    records = run_batch(llm, [prompt], sampling_params)
    assert len(records) == 1
    r = records[0]
    assert r.output_text.strip(), f"{r.prompt_id}: output is empty"
    assert r.output_tokens > 0, f"{r.prompt_id}: zero output tokens"
    assert r.prompt_tokens > 0, f"{r.prompt_id}: zero prompt tokens"


def test_latency_reasonable(llm, sampling_params, prompts):
    """
    时延回归检查。阈值 30s 是一个宽松的上界：
    7B 模型 max_tokens=256，即使在较慢的卡上，单条端到端时延也远低于此。
    如果这条挂了，通常意味着模型没加载对、走了 CPU fallback，或者 swap 了。
    """
    records = run_batch(llm, prompts[:3], sampling_params)
    for r in records:
        assert r.per_item_latency_s < 30, (
            f"{r.prompt_id}: per-item latency {r.per_item_latency_s:.2f}s "
            f"exceeds 30s threshold"
        )


def test_peak_memory_within_budget(llm, sampling_params, prompts):
    """
    显存预算检查。24 GiB 是 4090 / A10 的容量；
    如果你用 8 GB 卡，把这个阈值改成 8 或 7.5。
    使用 allocated 而非 reserved 作为主指标，理由见 README 设计说明。
    """
    records = run_batch(llm, prompts[:3], sampling_params)
    peak = max(r.peak_allocated_gib for r in records)
    assert peak < 24, f"peak allocated {peak:.2f} GiB exceeds 24 GiB budget"
