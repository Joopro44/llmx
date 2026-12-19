#!/usr/bin/env bash
# Build the llmx ROCm backend for gfx906 inside a ROCm 10.1 container.
#
# Usage:
#   build-in-container.sh [SOURCE_DIR] [BUILD_DIR] [IMAGE]
#
# Defaults:
#   SOURCE_DIR=/home/ai/llmx/src
#   BUILD_DIR=/home/ai/llmx/build-gfx906
#   IMAGE=audio906/rocm-gfx906:10.1-build
#
# The container runs as root, so the build directory is root-owned. Remove it
# from inside a container if it has to be recreated:
#   docker run --rm -v /home/ai/llmx:/work "$IMAGE" rm -rf /work/build-gfx906

set -euo pipefail

SOURCE_DIR="${1:-/home/ai/llmx/src}"
BUILD_DIR="${2:-/home/ai/llmx/build-gfx906}"
IMAGE="${3:-audio906/rocm-gfx906:10.1-build}"

# Mount the source at /src and its parent at /work, so the build directory is
# /work/<build name> and CMake's cached source path stays /src across runs.
HOST_WORK="$(dirname "$BUILD_DIR")"
BUILD_NAME="$(basename "$BUILD_DIR")"

docker run --rm \
  -v "${SOURCE_DIR}:/src" \
  -v "${HOST_WORK}:/work" \
  -e CXX=/opt/rocm/lib/llvm/bin/clang++ \
  -e CC=/opt/rocm/lib/llvm/bin/clang \
  -w /src \
  "$IMAGE" bash -lc "
    set -euo pipefail
    cmake -S /src -B \"/work/${BUILD_NAME}\" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLMX_HAS_BACKEND_ROCM=ON \
      -DLLMX_ROCM_ARCHS=gfx906 \
      -DBUILD_TESTING=OFF
    cmake --build \"/work/${BUILD_NAME}\" --parallel \"\$(nproc)\"
  "
echo "built ${BUILD_DIR}/llmx"
