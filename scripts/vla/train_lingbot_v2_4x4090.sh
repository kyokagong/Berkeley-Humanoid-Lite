#!/usr/bin/env bash
set -euo pipefail

BERKELEY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${LINGBOT_VLA_V2_PATH:?set LINGBOT_VLA_V2_PATH}"
: "${LINGBOT_VLA_V2_CHECKPOINT:?set LINGBOT_VLA_V2_CHECKPOINT}"
: "${QWEN3VL_PATH:?set QWEN3VL_PATH}"
: "${VLA_OUTPUT_DIR:?set VLA_OUTPUT_DIR to a new or empty directory}"

VLA_MAX_STEPS="${VLA_MAX_STEPS:-20}"
VLA_SAVE_STEPS="${VLA_SAVE_STEPS:-${VLA_MAX_STEPS}}"
VLA_RESUME="${VLA_RESUME:-0}"
VLA_EXPECTED_EPISODES="${VLA_EXPECTED_EPISODES:-32}"
VLA_SAMPLING_STRATEGY="${VLA_SAMPLING_STRATEGY:-task_episode_balanced}"
DATASET_PATH="${VLA_DATASET_PATH:-${BERKELEY_ROOT}/outputs/vla/datasets/lerobot_v3}"
NORM_STATS_PATH="${VLA_NORM_STATS_PATH:-${BERKELEY_ROOT}/assets/norm_stats/berkeley_humanoid_lite.json}"
TRAIN_CONFIG="${BERKELEY_ROOT}/configs/vla/berkeley_humanoid_lite_lingbot_v2_4x4090.yaml"
RUNTIME_ROBOT_CONFIG="${VLA_OUTPUT_DIR}/robot_configs/berkeley_humanoid_lite.yaml"
RUNTIME_ROBOT_CONFIG_ROOT="${VLA_OUTPUT_DIR}/robot_configs"
CUDA_ROOT="$(python -c 'from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME or "")')"
CUDA_DRIVER_STUB_DIR="${CUDA_ROOT}/targets/x86_64-linux/lib/stubs"
if [[ ! -f "${CUDA_DRIVER_STUB_DIR}/libcuda.so" ]]; then
  echo "Triton CUDA driver link stub not found: ${CUDA_DRIVER_STUB_DIR}/libcuda.so" >&2
  exit 1
fi
export LIBRARY_PATH="${CUDA_DRIVER_STUB_DIR}:${LIBRARY_PATH:-}"

PREFLIGHT_RESUME_ARGS=()
PREFLIGHT_REPORT="${VLA_OUTPUT_DIR}/preflight_report.json"
if [[ "${VLA_RESUME}" == "1" ]]; then
  PREFLIGHT_RESUME_ARGS+=(--resume)
  PREFLIGHT_REPORT="${VLA_OUTPUT_DIR}/preflight_resume_to_${VLA_MAX_STEPS}.json"
fi
python "${BERKELEY_ROOT}/scripts/vla/check_lingbot_training.py" \
  --lingbot-path "${LINGBOT_VLA_V2_PATH}" \
  --checkpoint "${LINGBOT_VLA_V2_CHECKPOINT}" \
  --qwen-path "${QWEN3VL_PATH}" \
  --dataset "${DATASET_PATH}" \
  --norm-stats "${NORM_STATS_PATH}" \
  --expected-episodes "${VLA_EXPECTED_EPISODES}" \
  --config "${TRAIN_CONFIG}" \
  --output-dir "${VLA_OUTPUT_DIR}" \
  --runtime-robot-config "${RUNTIME_ROBOT_CONFIG}" \
  --report "${PREFLIGHT_REPORT}" \
  "${PREFLIGHT_RESUME_ARGS[@]}"

if [[ "${VLA_RESUME}" == "1" && -f "${VLA_OUTPUT_DIR}/memory_report.json" \
  && ! -e "${VLA_OUTPUT_DIR}/memory_report_before_resume.json" ]]; then
  cp "${VLA_OUTPUT_DIR}/memory_report.json" "${VLA_OUTPUT_DIR}/memory_report_before_resume.json"
fi
if [[ "${VLA_RESUME}" == "1" && -f "${VLA_OUTPUT_DIR}/log.txt" \
  && ! -e "${VLA_OUTPUT_DIR}/log_before_resume.txt" ]]; then
  cp "${VLA_OUTPUT_DIR}/log.txt" "${VLA_OUTPUT_DIR}/log_before_resume.txt"
fi

mkdir -p "${VLA_OUTPUT_DIR}"
export HF_HOME="${VLA_OUTPUT_DIR}/.cache/huggingface"
export PYTHONPATH="${LINGBOT_VLA_V2_PATH}:${BERKELEY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NPROC_PER_NODE=4

cd "${VLA_OUTPUT_DIR}"
source "${LINGBOT_VLA_V2_PATH}/train.sh" \
  "${BERKELEY_ROOT}/scripts/vla/train_lingbot_v2_entry.py" \
  "${TRAIN_CONFIG}" \
  --model.model_path "${LINGBOT_VLA_V2_CHECKPOINT}" \
  --model.tokenizer_path "${QWEN3VL_PATH}" \
  --data.train_path "${DATASET_PATH}" \
  --data.robot_config_root "${RUNTIME_ROBOT_CONFIG_ROOT}" \
  --data.norm_stats_file "${NORM_STATS_PATH}" \
  --data.sampling_strategy "${VLA_SAMPLING_STRATEGY}" \
  --train.output_dir "${VLA_OUTPUT_DIR}" \
  --train.max_steps "${VLA_MAX_STEPS}" \
  --train.save_steps "${VLA_SAVE_STEPS}"
