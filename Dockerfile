# 真实 vLLM 评测镜像：基于官方 vLLM 运行时（已含 CUDA + vLLM + Python）
#
# 运行前提：安装 NVIDIA 驱动 + NVIDIA Container Toolkit，然后：
#   docker build -t vllm-eval .
#   docker run --gpus all --rm \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     -e HF_ENDPOINT=https://hf-mirror.com \
#     vllm-eval
#
# 想在容器里跑 pytest：
#   docker run --gpus all --rm -e HF_ENDPOINT=https://hf-mirror.com \
#     vllm-eval pytest tests/ -v
FROM vllm/vllm-openai:latest

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    VLLM_EVAL_BACKEND=vllm

RUN pip install --no-cache-dir pytest

WORKDIR /app
COPY prompts ./prompts
COPY vllm_eval ./vllm_eval
COPY scripts ./scripts
COPY tests ./tests
COPY pyproject.toml ./

# 覆盖官方镜像默认的 OpenAI server 入口，改用离线评测脚本
ENTRYPOINT []
CMD ["python", "scripts/run_eval.py", "--backend", "vllm"]
