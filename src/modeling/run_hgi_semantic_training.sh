#!/usr/bin/env bash
# Build (or reuse) the semantic feature lookup table, build (or reuse) HGI' state graphs,
# profile, train the shared encoder, and run the Matryoshka comparison -- the HGI'
# (semantic-POI companion to HGI) counterpart of run_hgi_training.sh. Archive this job's
# log and outputs even if a stage fails. Never touches HGI's own graphs/checkpoint/runs.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
REPO_ROOT="$(cd "$HERE/../.." && pwd)" || exit 1
cd "$REPO_ROOT" || exit 1

PYTHON=".venv/bin/python"
SEMANTIC_FEATURES_DIR="data/processed/poi_semantic_features"
SEMANTIC_RAW_CACHE="data/raw/overture_poi/places_conus_semantic.parquet"
GRAPHS="data/processed/hgi_semantic_graphs"
TRACTS="data/processed/ACS/acs_tracts_filtered.parquet"
SPLIT="data/processed/splits/splits.parquet"
RUNS="data/runs"
# train_hgi.py's own defaults. A different --width can never resume a checkpoint (the
# saved weights are shaped for the old width); --pool-chunk is a pure memory/performance
# knob that doesn't change the model, but train_hgi.py still records it in the checkpoint
# config, so resuming with a different value is also refused there, not just here.
WIDTH=64
POOL_CHUNK=131072
EPOCHS=100
SEMANTIC_DIM=128
WARMUP_STEPS=40
states_arg=""
resume_id=""

usage() {
    echo "Usage: bash src/modeling/run_hgi_semantic_training.sh [--resume JOB_ID] [--width N]" >&2
    echo "       [--pool-chunk N] [--epochs N] [--semantic-dim N] [--warmup-steps N]" >&2
    echo "       [--states FIPS,FIPS,...]" >&2
    echo "" >&2
    echo "--states is for a pilot (build_hgi_graphs.py --states): graphs and the job" >&2
    echo "directory both get a _pilot suffix so a pilot never collides with the full" >&2
    echo "national build. Defaults to 20 epochs instead of 100 when --states is given," >&2
    echo "unless --epochs overrides it." >&2
    echo "" >&2
    echo "--warmup-steps also auto-scales for a pilot, unless explicitly given: warmup is" >&2
    echo "defined in steps (one state processed = one step), so the same warmup_steps" >&2
    echo "value reaches full LR within epoch 1 on the full 49-state run but takes" >&2
    echo "proportionally longer (more epochs) on a pilot with fewer states -- scaled so a" >&2
    echo "pilot's warmup finishes at the same point in training, not the same step count." >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            [[ $# -ge 2 ]] || usage
            resume_id="$2"; shift 2 ;;
        --width)
            [[ $# -ge 2 && $2 =~ ^[0-9]+$ ]] || usage
            WIDTH="$2"; shift 2 ;;
        --pool-chunk)
            [[ $# -ge 2 && $2 =~ ^[0-9]+$ ]] || usage
            POOL_CHUNK="$2"; shift 2 ;;
        --epochs)
            [[ $# -ge 2 && $2 =~ ^[0-9]+$ ]] || usage
            EPOCHS="$2"; shift 2 ;;
        --semantic-dim)
            [[ $# -ge 2 && $2 =~ ^[0-9]+$ ]] || usage
            SEMANTIC_DIM="$2"; shift 2 ;;
        --warmup-steps)
            [[ $# -ge 2 && $2 =~ ^[0-9]+$ ]] || usage
            WARMUP_STEPS="$2"; shift 2 ;;
        --states)
            [[ $# -ge 2 ]] || usage
            states_arg="$2"; shift 2 ;;
        *)
            usage ;;
    esac
done

pilot=""
if [[ -n "$states_arg" ]]; then
    pilot="_pilot"
    GRAPHS="${GRAPHS}${pilot}"
    if [[ "$EPOCHS" == 100 ]]; then
        EPOCHS=20
    fi
    if [[ "$WARMUP_STEPS" == 40 ]]; then
        # warmup is in steps (one state = one step), so the same warmup_steps value
        # reaches full LR within epoch 1 on the 49-state full run but takes
        # proportionally longer (more epochs) with fewer states -- scale down so a
        # pilot's warmup still finishes within about one epoch, matching the full
        # run's actual warmup-to-training-length ratio instead of its raw step count.
        n_states=$(( $(tr -cd ',' <<< "$states_arg" | wc -c) + 1 ))
        WARMUP_STEPS=$(( 40 * n_states / 49 ))
        (( WARMUP_STEPS < 1 )) && WARMUP_STEPS=1
    fi
fi

job_infix="hgisemantic${pilot}"
if [[ -n "$resume_id" ]]; then
    [[ $resume_id =~ ^[0-9]{8}-[0-9]{6}-${job_infix}-[[:alnum:]]{6}$ ]] || usage
    job_dir="$RUNS/$resume_id"
    if [[ ! -d "$job_dir" ]]; then
        echo "Job directory not found: $job_dir" >&2
        exit 1
    fi
else
    mkdir -p "$RUNS" || exit 1
    timestamp="$(date -u +%Y%m%d-%H%M%S)" || exit 1
    job_dir="$(mktemp -d "$RUNS/${timestamp}-${job_infix}-XXXXXX")" || exit 1
fi

embeddings="$job_dir/embeddings"
s3_uri="s3://cs-230-data/runs/${job_dir##*/}/"

run_job() {
    local train_args=(--graphs "$GRAPHS" --out-dir "$embeddings" --epochs "$EPOCHS"
                      --width "$WIDTH" --pool-chunk "$POOL_CHUNK" --warmup-steps "$WARMUP_STEPS")
    echo "HGI-semantic job directory: $job_dir (width $WIDTH, pool-chunk $POOL_CHUNK," \
        "epochs $EPOCHS, warmup-steps $WARMUP_STEPS)"
    "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"; print(torch.cuda.get_device_name(0))' || return

    if [[ -f "$SEMANTIC_FEATURES_DIR/poi_semantic_features.npz" ]]; then
        echo "Reusing existing semantic feature lookup table in $SEMANTIC_FEATURES_DIR"
    else
        echo "Building the national semantic feature lookup table (names + taxonomy, "
        echo "paraphrase-multilingual-MiniLM-L12-v2, PCA to $SEMANTIC_DIM-d)"
        "$PYTHON" src/modeling/build_poi_semantic_features.py \
            --raw-cache "$SEMANTIC_RAW_CACHE" --out-dir "$SEMANTIC_FEATURES_DIR" \
            --semantic-dim "$SEMANTIC_DIM" || return
    fi

    if [[ -f "$GRAPHS/manifest.json" ]]; then
        echo "Checking existing graphs in $GRAPHS"
        "$PYTHON" - "$GRAPHS" "$TRACTS" "$states_arg" <<'PY' || return
import json
from pathlib import Path
import sys

import pandas as pd

graphs = Path(sys.argv[1])
states = set(json.loads((graphs / "manifest.json").read_text())["states"])
tracts = pd.read_parquet(sys.argv[2], columns=["GEOID"])
expected = set(tracts.GEOID.astype(str).str.zfill(11).str[:2])
states_arg = sys.argv[3]
if states_arg:
    expected &= {s.strip().zfill(2) for s in states_arg.split(",")}
if states != expected or any(not (graphs / f"{state}.npz").is_file() for state in states):
    sys.exit(f"{graphs} does not contain the expected graph build for this tract file.")
PY
    else
        echo "Building HGI-semantic graphs${pilot:+ (pilot: $states_arg)}"
        local build_args=(--places "$SEMANTIC_RAW_CACHE"
                          --semantic-features "$SEMANTIC_FEATURES_DIR/poi_semantic_features.npz"
                          --out-dir "$GRAPHS")
        [[ -n "$states_arg" ]] && build_args+=(--states "$states_arg")
        "$PYTHON" src/modeling/build_hgi_graphs.py "${build_args[@]}" || return
    fi

    local profile_state
    profile_state="$(python3 -c "import json; print(json.load(open('$GRAPHS/manifest.json'))['states'][0])")"
    "$PYTHON" src/modeling/train_hgi.py --graphs "$GRAPHS" --width "$WIDTH" \
        --pool-chunk "$POOL_CHUNK" --out-dir "$embeddings" --profile-state "$profile_state" || return

    if [[ -f "$embeddings/hgi_checkpoint.pt" ]]; then
        train_args+=(--resume)
    fi
    "$PYTHON" src/modeling/train_hgi.py "${train_args[@]}" || return

    if [[ -n "$states_arg" ]]; then
        echo "Pilot run (--states $states_arg): skipping the run_mlp.py probe -- it scores"
        echo "against splits.parquet, which covers all ~82,708 nationally-filtered tracts,"
        echo "not just this pilot's states; data.py's embedding-coverage check correctly"
        echo "refuses a cache with partial coverage (by design, not a bug to work around)."
        echo "A pilot validates that training runs and the loss curve looks sane, not a"
        echo "scored result -- that's what the full run is for."
    else
        "$PYTHON" src/modeling/run_mlp.py --input-kind hgi \
            --cache "$embeddings/hgi_cache.npz" --split-file "$SPLIT" \
            --out-root "$job_dir/matryoshka" \
            --hidden 512,512 --dropout 0.3 --weight-decay 0.01 --lr 0.001
    fi
}

run_job 2>&1 | tee -a "$job_dir/job.log"
status=$?

# Wait for tee to finish before uploading the log. Copy this job only, including
# any completed checkpoint, and leave the reusable input graphs on EC2.
echo "Training workflow exit status: $status. Uploading $job_dir to $s3_uri" | tee -a "$job_dir/job.log"
aws s3 cp "$job_dir/" "$s3_uri" --recursive --only-show-errors
upload_status=$?
if (( upload_status != 0 )); then
    echo "Upload failed (exit $upload_status). Outputs remain at $job_dir." >&2
    exit "$upload_status"
fi
echo "HGI-semantic job archived at $s3_uri"
exit "$status"
