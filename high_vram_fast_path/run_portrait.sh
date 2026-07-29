#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${VIVID_PYTHON:-python}"
input_dir="${1:?Usage: high_vram_fast_path/run_portrait.sh INPUT_DIR OUTPUT_DIR}"
output_dir="${2:?Usage: high_vram_fast_path/run_portrait.sh INPUT_DIR OUTPUT_DIR}"
checkpoint_dir="${VIVID_CHECKPOINT_DIR:-${repo_root}/ckpts}"
caption_cache="${VIVID_CAPTION_CACHE:-${repo_root}/.cache/captions}"
inductor_cache="${VIVID_INDUCTOR_CACHE:-${repo_root}/.cache/torchinductor}"
steps="${VIVID_STEPS:-30}"
guidance="${VIVID_GUIDANCE_SCALE:-6}"
restoration_guidance="${VIVID_RESTORATION_GUIDANCE:-1}"
profile="${VIVID_PROFILE:-1}"
extra_args=()

if [[ "${profile}" -eq 1 ]]; then
  extra_args+=(--profile_cuda)
fi

required_paths=(
  "${checkpoint_dir}/CogVideoX1.5-5B"
  "${checkpoint_dir}/cogvlm2-llama3-caption"
  "${checkpoint_dir}/Vivid-VR"
)

for path in "${required_paths[@]}"; do
  if [[ ! -e "${path}" ]]; then
    printf 'Missing required checkpoint path: %s\n' "${path}" >&2
    exit 1
  fi
done

if [[ ! -d "${input_dir}" ]]; then
  printf 'Input directory does not exist: %s\n' "${input_dir}" >&2
  exit 1
fi

mkdir -p "${output_dir}" "${caption_cache}" "${inductor_cache}"

export PYTHONPATH="${repo_root}/src"
export TORCHINDUCTOR_CACHE_DIR="${inductor_cache}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

command=(
  "${python}"
  "${repo_root}/high_vram_fast_path/inference.py"
  "--ckpt_dir=${checkpoint_dir}"
  "--cogvideox_ckpt_path=${checkpoint_dir}/CogVideoX1.5-5B"
  "--cogvlm2_ckpt_path=${checkpoint_dir}/cogvlm2-llama3-caption"
  "--input_dir=${input_dir}"
  "--output_dir=${output_dir}"
  "--caption_cache_dir=${caption_cache}"
  "--upscale=1.0"
  "--tile_height=128"
  "--tile_width=0"
  "--tile_overlap_height=16"
  "--tile_overlap_width=0"
  "--tile_blend=cosine"
  "--vae_tile_height=480"
  "--vae_tile_width=720"
  "--num_temporal_process_frames=121"
  "--num_inference_steps=${steps}"
  "--guidance_scale=${guidance}"
  "--restoration_guidance_scale=${restoration_guidance}"
  "--device=cuda"
  "--seed=42"
  "--resident_models"
  "--compile_repeated_blocks"
  "${extra_args[@]}"
)

printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'

if [[ -x /usr/bin/time ]]; then
  /usr/bin/time -v "${command[@]}" 2>&1 | tee "${output_dir}/inference.log"
else
  "${command[@]}" 2>&1 | tee "${output_dir}/inference.log"
fi
