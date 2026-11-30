#!/usr/bin/env bash
# The validation session (tools/pod_session.sh) on your own RTX 50 GPU, inside an NVIDIA CUDA container.
# Needs Docker with GPU support (Docker Desktop with the WSL 2 backend on Windows, or the NVIDIA Container
# Toolkit on Linux). From PowerShell (results land in %USERPROFILE%\nvfp4_results):
#
#   docker run --rm -it --gpus all --shm-size=8g -v "$env:USERPROFILE\nvfp4_results:/results" `
#     nvidia/cuda:13.0.2-devel-ubuntu24.04 bash -c "apt-get update -qq && apt-get install -y -qq git >/dev/null `
#     && git clone -q https://github.com/Shengboj0324/nvfp4-train-sm120 /workspace/nvfp4-train-sm120 `
#     && bash /workspace/nvfp4-train-sm120/tools/docker_session.sh"
#
# (bash on Linux: the same with `\` line continuations and -v "$HOME/nvfp4_results:/results".) The CUDA 13.0
# image needs an NVIDIA driver that supports CUDA 13.0 (nvidia-smi on the host shows "CUDA Version: 13.0" or
# higher); with an older driver use nvidia/cuda:12.8.1-devel-ubuntu24.04.
#
# Environment: PHASES (default "env build tests bench gpt"), GPT_STEPS (3000), SOAK_MINUTES (5), MAX_JOBS (8).
# Takes about 1-1.5 hours with the defaults on an RTX 5090 Laptop; PHASES="env build tests" about 15 minutes. Everything ends
# up in /results/session (session.log, one log / json per step) and /results/session.tar.gz; the TinyStories
# tokens are kept in /results/data, so a second run skips the download.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
export DEBIAN_FRONTEND=noninteractive
echo "== installing Python and build tools"
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-dev git wget ca-certificates build-essential ninja-build \
  >/dev/null
python3 -m venv /opt/venv
# shellcheck disable=SC1091
. /opt/venv/bin/activate
pip install -q --upgrade pip
export OUT=${OUT:-/results/session} REPO=${REPO:-$here} NVFP4_DATA=${NVFP4_DATA:-/results/data}
mkdir -p "$OUT" "$NVFP4_DATA"
rc=0
bash "$REPO/tools/pod_session.sh" || rc=$?
echo "== results: $OUT and $OUT.tar.gz (in the host folder mounted at /results)"
exit $rc
