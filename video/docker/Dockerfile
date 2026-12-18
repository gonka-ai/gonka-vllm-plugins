# syntax=docker/dockerfile:1.4
# MLNode for video models: the released MLNode image plus a second model engine (vLLM-Omni) with the
# gonka_video plugin. MLNode itself is unchanged; it starts the engine named by MLNODE_VLLM_MODULE.
#
#   docker build -t mlnode-video:dev -f docker/Dockerfile .
#
# TORCH_BACKEND=cu126 runs on drivers that support CUDA 12 only (the PyPI vLLM wheel is built for
# CUDA 13, hence the cu13 runtime on LD_LIBRARY_PATH and --diffusion-attention-backend TORCH_SDPA).
ARG MLNODE_IMAGE=ghcr.io/gonka-ai/mlnode:4.0.0-sigma5-cu12@sha256:9c4604e5c52c4c32f490c601141bbbb336aee8ecd3431c40666082cf7237cf01
FROM ${MLNODE_IMAGE}
ARG TORCH_BACKEND=cu126
ARG VLLM_VERSION=0.34.0
ARG VLLM_OMNI_VERSION=0.34.0

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv venv /opt/gonka-video/venv --python /usr/bin/python3.12 \
    && VIRTUAL_ENV=/opt/gonka-video/venv uv pip install --no-cache --prerelease=allow \
        "vllm==${VLLM_VERSION}" "vllm-omni==${VLLM_OMNI_VERSION}" imageio imageio-ffmpeg \
        --torch-backend=${TORCH_BACKEND}

COPY pyproject.toml /opt/gonka-video/src/pyproject.toml
COPY videoval /opt/gonka-video/src/videoval
COPY gonka_video /opt/gonka-video/src/gonka_video
RUN VIRTUAL_ENV=/opt/gonka-video/venv uv pip install --no-cache --no-deps /opt/gonka-video/src \
    && /opt/gonka-video/venv/bin/python -c "import videoval.poc, gonka_video.omni_wan"
COPY thresholds /opt/gonka-video/thresholds

ENV MLNODE_VLLM_MODULE=gonka_video.serve \
    VLLM_PYTHON_PATH=/opt/gonka-video/venv/bin/python \
    MLNODE_HANG_GRACE_SEC=0 \
    GONKA_VIDEO_STORE=/var/lib/gonka-video/store \
    GONKA_VIDEO_THRESHOLDS=/opt/gonka-video/thresholds/wan2.1-t2v-1.3b.json \
    LD_LIBRARY_PATH=/opt/gonka-video/venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH}
