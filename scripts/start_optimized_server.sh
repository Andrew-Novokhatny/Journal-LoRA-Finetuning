#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_file="${repo_root}/server_command_history.log"
timestamp="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
cwd="$(pwd)"

cmd=(python3 "${repo_root}/src/mlx_model_server_optimized.py" "$@")

env_snapshot=""
for key in MLX_MEMORY_LIMIT_GB MLX_SYSTEM_RESERVE_GB MLX_THREAD_RESERVE MLX_NUM_THREADS MLX_MMAP_DISABLE HF_HUB_OFFLINE; do
    if [[ -n "${!key-}" ]]; then
        env_snapshot+="${key}=${!key} "
    fi
done
env_snapshot="${env_snapshot% }"

if [[ -n "${env_snapshot}" ]]; then
    printf '%s\tcwd=%s\tcmd=%s\tenv=%s\n' "${timestamp}" "${cwd}" "${cmd[*]}" "${env_snapshot}" >> "${log_file}"
else
    printf '%s\tcwd=%s\tcmd=%s\n' "${timestamp}" "${cwd}" "${cmd[*]}" >> "${log_file}"
fi
exec "${cmd[@]}"
