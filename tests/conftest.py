"""
pytest 共享 fixture。

后端选择：读环境变量 VLLM_EVAL_BACKEND，默认 auto。
- auto: 装了 vllm 用真实后端，否则用 CPU mock
- mock: 强制 CPU mock（Windows / 无 GPU / CI）
- vllm: 强制真实 vLLM（Linux + GPU）

llm fixture 的 scope="session"：vLLM 加载模型（下载权重 + 初始化 CUDA graph
+ warmup）通常需要几十秒到几分钟。每个测试函数重载会非常慢且反复 OOM，
session 级保证整个测试会话只构建一次引擎。mock 后端同样是 session 级，
保持两条轨道行为一致。
"""

import json
import os
from pathlib import Path

import pytest

from vllm_eval.core import build_backend
from vllm_eval.params import GenParams

PROMPTS_PATH = Path("prompts/eval_prompts.json")


@pytest.fixture(scope="session")
def prompts():
    """加载固定 prompt 数据集，session 级避免重复读盘。"""
    return json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def backend_kind():
    return os.environ.get("VLLM_EVAL_BACKEND", "auto")


@pytest.fixture(scope="session")
def llm(backend_kind):
    """整个测试会话只构建一次后端（真实 vLLM 或 CPU mock）。"""
    return build_backend(backend_kind)


@pytest.fixture(scope="session")
def sampling_params():
    """评测默认用贪心解码，保证输出可复现。"""
    return GenParams(temperature=0.0, max_tokens=256)
