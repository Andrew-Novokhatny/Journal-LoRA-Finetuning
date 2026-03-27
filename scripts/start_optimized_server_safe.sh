#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Conservative defaults to keep the UI responsive on Apple Silicon.
export MLX_SYSTEM_RESERVE_GB="${MLX_SYSTEM_RESERVE_GB:-10}"
export MLX_MEMORY_LIMIT_GB="${MLX_MEMORY_LIMIT_GB:-12}"
export MLX_THREAD_RESERVE="${MLX_THREAD_RESERVE:-4}"
export MLX_MMAP_DISABLE="${MLX_MMAP_DISABLE:-0}"

exec "${script_dir}/start_optimized_server.sh" "$@"
