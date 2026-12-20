#!/usr/bin/env bash
# Build the fork's gfx906 ROCm binary in a build container and pack it into a
# self-contained runtime image (ROCm 10.2 runtime + the binary, entrypoint
# `llmx`), using upstream's docker/release/Dockerfile rocm10 target.
#
# Usage: build-image.sh [SOURCE_DIR] [BUILD_DIR] [IMAGE_TAG] [BUILD_IMAGE]
# Defaults:
#   SOURCE_DIR=/home/ai/llmx/src
#   BUILD_DIR=/home/ai/llmx/build-gfx906
#   IMAGE_TAG=llmx-gfx906:local
#   BUILD_IMAGE=audio906/rocm-gfx906:10.1-build

set -euo pipefail

SOURCE_DIR="${1:-/home/ai/llmx/src}"
BUILD_DIR="${2:-/home/ai/llmx/build-gfx906}"
TAG="${3:-llmx-gfx906:local}"
BUILD_IMAGE="${4:-audio906/rocm-gfx906:10.1-build}"

"${SOURCE_DIR}/contrib/gfx906-qwen38-iq4-xs/build-in-container.sh" "$SOURCE_DIR" "$BUILD_DIR" "$BUILD_IMAGE"

CONTEXT="$(dirname "$BUILD_DIR")/image-ctx"
mkdir -p "$CONTEXT"
cp "${BUILD_DIR}/llmx" "${CONTEXT}/llmx"
docker build --target rocm10 -f "${SOURCE_DIR}/docker/release/Dockerfile" -t "$TAG" "$CONTEXT"
echo "built ${TAG}"
