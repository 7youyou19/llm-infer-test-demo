# llm-infer-test-demo
vLLM 推理自动化评测 Demo，面向大模型推理引擎测试方向

## 项目说明
vLLM原生不支持Windows，NCCL扩展在WSL环境编译报错，因此本项目设计两套执行链路：
1. GPU真实推理链路：Linux + NVIDIA GPU环境，对接vLLM服务，完成时延、输出一致性评测
2. Mock演示链路：CPU即可运行，模拟vLLM接口返回，完整保留测试用例、断言、报告生成逻辑，用于本地演示

## 技术栈
Python, pytest, vLLM, FastAPI(Mock Server)

## 测试场景
- 正常prompt输出校验
- 边界输入、超长文本输入
- 推理时延统计
- 输出内容一致性回归测试


Minimal **vLLM + pytest** eval harness: batch a fixed prompt set, record latency and VRAM.

同一套评测代码，内置两条轨道：

| Track | 作用 | 依赖 | 适用环境 |
|-------|------|------|----------|
| **vllm** | 真实 7B 推理评测，产出真实时延/显存 | `vllm>=0.8.0` + CUDA | Linux + NVIDIA GPU |
| **mock** | CPU 占位后端，跑通「批量推理→指标→CSV→pytest」链路 | 仅 `pytest` | Windows / 无 GPU / CI |

两条轨道共用 `vllm_eval/core.py` 的 `run_batch` 和**同一份** `tests/test_eval.py`，靠 `--backend` / `VLLM_EVAL_BACKEND` 切换。

---

## Quickstart（CPU mock，任意平台）

```bash
git clone https://github.com/<you>/vllm-eval.git
cd vllm-eval
uv sync                 # 只装 pytest 与项目本身，不装 vLLM

# 跑评测，产出 results/eval_results.csv（mock 数值）
uv run python scripts/run_eval.py --backend mock

# 跑同一套 pytest（无 GPU 自动走 mock）
uv run pytest tests/ -v
```

mock 的时延/显存是**模拟值**，只用于验证 harness 逻辑，不代表真实硬件性能。

## Quickstart（真实 vLLM，Linux + NVIDIA GPU）

```bash
uv sync --extra cuda                    # 安装 vLLM（含匹配 CUDA 的 torch）
export HF_ENDPOINT=https://hf-mirror.com # 国内网络建议走镜像（可选）

# 8 GB 卡务必限制上下文，避免默认 32K KV Cache 直接 OOM
uv run python scripts/run_eval.py --backend vllm --max-model-len 4096

# 用真实后端跑测试
VLLM_EVAL_BACKEND=vllm uv run pytest tests/ -v
```

也可以不用 uv，直接用 pip：

```bash
pip install -r requirements-cuda.txt
python scripts/run_eval.py --backend vllm --max-model-len 4096
```

### Docker（Linux GPU 一键复现）

```bash
docker build -t vllm-eval .
docker run --gpus all --rm \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  vllm-eval
```

---

## 输出

`results/eval_results.csv`，列顺序即 `EvalRecord` 字段顺序：

```csv
prompt_id,category,prompt_text,output_text,prompt_tokens,output_tokens,batch_latency_s,per_item_latency_s,peak_allocated_gib,peak_reserved_gib
short_001,short,用一句话解释什么是 Transformer。,Transformer 是一种...,18,42,3.21,0.40,5.12,6.03
```

常用参数：

```bash
uv run python scripts/run_eval.py \
  --backend vllm \
  --model Qwen/Qwen2.5-7B-Instruct-AWQ \
  --max-tokens 128 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
```

---

## 平台说明（重要）

- **vLLM 官方只支持 Linux**。PyPI 上的 `vllm` 只有 `manylinux_2_28_x86_64` / `aarch64` 轮子，原生 Windows **无法安装**（实测 `uv sync` 会卡在 `nccl-extensions` 无 Windows wheel）。
- 因此在 Windows 上：用 `--backend mock` 验证链路与测试；真实指标请在 Linux（或 WSL2、云 GPU、Docker）上跑 `--backend vllm`。
- 8 GB 消费级卡（4060/3070）用 `Qwen2.5-7B-Instruct-AWQ` + `--max-model-len 4096`；24 GB 卡可换 `Qwen/Qwen2.5-7B-Instruct`（FP16）。

---

## 设计说明

- **后端抽象**：`build_backend()` 通过 `GenerationBackend` 协议隔离真实 vLLM 与 mock；`run_batch` 只依赖 `reset_peak_memory()` / `generate()` / `peak_memory_gib()` 三个方法，因此两条轨道共用同一套计时与记录逻辑。
- **Session 级 fixture**：模型整个测试会话只加载一次，而不是每个测试函数一次。vLLM 初始化（下载权重 + CUDA graph + warmup）很贵，重复加载会让测试慢到不可用，还容易反复 OOM。
- **时延口径**：`per_item_latency_s = batch_latency_s / batch_size`，是诚实的端到端近似，不是精确的 TTFT/TPOT 分解。精确到 token 的指标需要 vLLM 的 per-request metrics，本 demo 有意不做。
- **显存口径**：主指标是 `peak_allocated_gib`（`torch.cuda.max_memory_allocated()`）；`peak_reserved_gib` 仅参考。`reset_peak_memory_stats()` 后 reserved 计数不会自动下降（除非 `empty_cache()`），拿它当“推理峰值”会偏高。
- **固定 prompt 集**：`prompts/eval_prompts.json` 固定 8 条（短/中/长）。固定才能让不同模型、vLLM 版本、硬件之间的数字可比。
- **阈值宽松**：pytest 断言的是“没坏”（非空、时延 < 30s、显存 < 24 GiB），不是精确性能回归。精确对比请固定硬件跑 `run_eval.py` 比 CSV。

## 目录

```
vllm_eval/
  core.py            # build_backend / run_batch（后端无关）
  records.py         # EvalRecord（CSV 列定义）
  params.py          # GenParams
  backends/
    base.py          # GenerationBackend 协议 + GenOutput
    vllm_backend.py  # 真实 vLLM（Linux + GPU）
    mock_backend.py  # CPU mock（Windows / CI）
scripts/run_eval.py  # CLI 入口
tests/               # 同一套 pytest，两条轨道通用
prompts/             # 固定 prompt 集
Dockerfile           # Linux GPU 一键复现
```
