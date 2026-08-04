#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/root/eval_of_probes
PYTHON=${WORKSPACE}/probe_introspection_poc/.venv/bin/python
OUTPUT=${WORKSPACE}/ift_reproduction/artifacts/probe_transfer

cd "${WORKSPACE}"
mkdir -p "${OUTPUT}"

echo "[$(date --iso-8601=seconds)] Waiting for at least 8 GiB free VRAM"
while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [[ "${free_mib}" =~ ^[0-9]+$ ]] && (( free_mib >= 8192 )); then
        break
    fi
    echo "[$(date --iso-8601=seconds)] GPU busy (${free_mib:-unknown} MiB free); retrying in 60 s"
    sleep 60
done

echo "[$(date --iso-8601=seconds)] Starting checkpoint activation extraction"
"${PYTHON}" ift_reproduction/scripts/extract_probe_transfer.py

echo "[$(date --iso-8601=seconds)] Starting probe analysis"
"${PYTHON}" ift_reproduction/scripts/analyze_probe_transfer.py

echo "[$(date --iso-8601=seconds)] Plotting results"
MPLCONFIGDIR=/tmp/ift_probe_mpl "${PYTHON}" ift_reproduction/scripts/plot_probe_transfer.py

echo "[$(date --iso-8601=seconds)] Probe-transfer pipeline complete"

