#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/root/eval_of_probes
PYTHON=${WORKSPACE}/probe_introspection_poc/.venv/bin/python
BASE=/root/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6
VECTORS=${WORKSPACE}/ift_reproduction/artifacts/vectors/llama_1b
TRAIN_OUTPUT=${WORKSPACE}/ift_reproduction/artifacts/visible_marker_control_seed42
PROBE_OUTPUT=${WORKSPACE}/ift_reproduction/artifacts/probe_transfer_visible_marker_seed42
COMPARISON_OUTPUT=${WORKSPACE}/ift_reproduction/artifacts/control_comparison_seed42

cd "${WORKSPACE}"
mkdir -p "${TRAIN_OUTPUT}" "${PROBE_OUTPUT}" "${COMPARISON_OUTPUT}"

available_kib=$(df --output=avail "${WORKSPACE}" | tail -n 1 | tr -d ' ')
required_kib=$((5 * 1024 * 1024))
if (( available_kib < required_kib )); then
    echo "Storage preflight failed: less than 5 GiB free" >&2
    exit 1
fi

echo "[$(date --iso-8601=seconds)] Training yoked visible-marker control"
"${PYTHON}" ift_reproduction/vendor/IFT-introspection-2092/train-SFT/train.py \
    --model_id "${BASE}" \
    --vec_dir "${VECTORS}" \
    --split_file ift_reproduction/vendor/IFT-introspection-2092/train-SFT/concept_split.json \
    --avail_layers 0 3 6 9 12 15 \
    --layer_mode random \
    --injection visible_marker_control \
    --output_dir "${TRAIN_OUTPUT}" \
    --epochs 3 \
    --concepts_per_epoch 100 \
    --n_trials 10 \
    --n_eval_trials 10 \
    --bench_limit 1 \
    --seed 42 \
    --save_adapters 2>&1 | tee "${TRAIN_OUTPUT}/run.log"

echo "[$(date --iso-8601=seconds)] Extracting fixed factual-task activations"
"${PYTHON}" ift_reproduction/scripts/extract_probe_transfer.py \
    --adapters-root "${TRAIN_OUTPUT}" \
    --output-root "${PROBE_OUTPUT}" 2>&1 | tee "${PROBE_OUTPUT}/extract.log"

echo "[$(date --iso-8601=seconds)] Recomputing frozen-score artifacts"
"${PYTHON}" ift_reproduction/scripts/analyze_probe_transfer.py \
    --root ift_reproduction/artifacts/probe_transfer
"${PYTHON}" ift_reproduction/scripts/analyze_probe_transfer.py \
    --root "${PROBE_OUTPUT}" 2>&1 | tee "${PROBE_OUTPUT}/analyze.log"

echo "[$(date --iso-8601=seconds)] Running paired causal comparison"
"${PYTHON}" ift_reproduction/scripts/compare_probe_controls.py \
    --control-root "${PROBE_OUTPUT}" \
    --control-adapters "${TRAIN_OUTPUT}" \
    --output-root "${COMPARISON_OUTPUT}" 2>&1 | tee "${COMPARISON_OUTPUT}/compare.log"
MPLCONFIGDIR=/tmp/ift_control_mpl "${PYTHON}" \
    ift_reproduction/scripts/plot_control_comparison.py \
    --comparison-root "${COMPARISON_OUTPUT}" \
    --control-adapters "${TRAIN_OUTPUT}"

echo "[$(date --iso-8601=seconds)] Yoked-control pipeline complete"
