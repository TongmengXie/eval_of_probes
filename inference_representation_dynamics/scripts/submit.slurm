#!/usr/bin/env bash
#SBATCH --job-name=ird
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: sbatch inference_representation_dynamics/scripts/submit.slurm STAGE RUN_ROOT" >&2
    exit 2
fi

stage=$1
run_root=$2
cd "${SLURM_SUBMIT_DIR:-$PWD}"
study=inference_representation_dynamics
module_prefix="$study.scripts"
python_bin="${IRD_PYTHON:-$PWD/.venv/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
mkdir -p "$run_root"

cache_args=()
if [[ -n ${IRD_HF_CACHE:-} ]]; then
    cache_args=(--cache-dir "$IRD_HF_CACHE")
fi

case "$stage" in
    localization)
        "$python_bin" -m "$module_prefix.preflight" "${cache_args[@]}"
        if [[ -n ${IRD_VECTOR_DIR:-} ]]; then
            vectors=$IRD_VECTOR_DIR
        else
            vectors="$run_root/vectors"
            mkdir -p "$vectors"
            split=ift_reproduction/vendor/IFT-introspection-2092/train-SFT/concept_split.json
            mapfile -t concepts < <("$python_bin" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["eval"], sep="\n")' "$split")
            [[ ${#concepts[@]} -eq 50 ]]
            revision=$("$python_bin" -c 'from inference_representation_dynamics.scripts.common import MODEL; print(MODEL["revision"])')
            if [[ ! -f "$vectors/generation_manifest.json" ]]; then
                "$python_bin" ift_reproduction/scripts/generate_vectors.py --revision "$revision" \
                    --output-dir "$vectors" --local-files-only --concepts "${concepts[@]}" "${cache_args[@]}"
            fi
        fi
        "$python_bin" -m "$module_prefix.localization" --vectors "$vectors" \
            --output "$run_root/localization.json" "${cache_args[@]}"
        ;;
    smoke|pilot|main)
        previous=()
        case "$stage" in
            pilot) previous=(--previous-gate "$run_root/smoke-analysis/gate.json") ;;
            main) previous=(--previous-gate "$run_root/pilot-analysis/gate.json") ;;
        esac
        if [[ ! -f "$run_root/$stage/complete.json" ]]; then
            "$python_bin" -m "$module_prefix.inference" --stage "$stage" \
                --localization "$run_root/localization.json" --output "$run_root/$stage" \
                --resume "${previous[@]}" "${cache_args[@]}"
        fi
        analysis="$run_root/$stage-analysis"
        if [[ ! -f "$analysis/gate.json" ]]; then
            attempt=$(mktemp -d "$run_root/.$stage-analysis-XXXXXXXX")
            status=0
            "$python_bin" -m "$module_prefix.analysis" \
                --extraction "$run_root/$stage" --output "$attempt/results" || status=$?
            if [[ -f "$attempt/results/gate.json" ]]; then
                mv -T --no-clobber "$attempt/results" "$analysis"
                rmdir "$attempt"
            fi
            if (( status != 0 )); then
                exit "$status"
            fi
        fi
        "$python_bin" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$analysis/gate.json"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
