#!/usr/bin/env bash
# Training with a 16-epoch budget, 5 seeds x 2 models, one run after the other.
# Run from the root of the project folder:
#     bash run_budget16.sh --first-only   # only the first run (check)
#     bash run_budget16.sh                # all the remaining runs
# Runs that already have a metrics.json are skipped, so the script can be
# relaunched after an interruption and goes on from where it stopped.

set -u
cd "$(dirname "$0")"

# Write the training output to the log file as it is produced
export PYTHONUNBUFFERED=1

FIRST_ONLY=0
[ "${1:-}" = "--first-only" ] && FIRST_ONLY=1

LOG=outputs/logs/budget16
mkdir -p "$LOG"

# Minimum free disk space before starting a run: during training the
# Trainer keeps two checkpoints with their optimizer state (about 3 GB,
# briefly more while saving).
MIN_FREE_GB=6

# GPU monitor for the whole batch, one sample every 10 s
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,power.draw,clocks.sm,memory.used \
    --format=csv -l 10 >> "$LOG/gpu_monitor.csv" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

# Before each run, wait until the GPU is below 55 °C (at most 15 minutes)
cooldown() {
    for _ in $(seq 1 60); do
        t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
        [ "$t" -lt 55 ] && return
        sleep 15
    done
}

# After a completed run, keep only the best checkpoint (the one used for the
# evaluation) and drop its optimizer state, which is needed only to resume
# training. What remains is about 0.5 GB per run.
cleanup_run() {
    local run="$1"
    local best
    best=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best_checkpoint_path'])" \
        "outputs/runs/$run/metrics.json" 2>/dev/null) || return
    [ -n "$best" ] || return
    for c in outputs/runs/"$run"/checkpoint-*; do
        [ -d "$c" ] || continue
        [ "$(basename "$c")" = "$(basename "$best")" ] || rm -rf "$c"
    done
    rm -f outputs/runs/"$run"/checkpoint-*/optimizer.pt
}

# Order by seed, alternating the two models: if the batch stops halfway,
# the completed runs are still balanced between the two models. SecureBERT
# comes first, so the first run of all is SecureBERT seed 42, the one to
# compare with the pilot run.
for s in 42 123 456 789 1024; do
    for spec in "ehsanaghaei/SecureBERT:securebert" "roberta-base:roberta"; do
        model="${spec%%:*}"
        short="${spec##*:}"
        run="${short}_seed${s}_e16"

        if [ -f "outputs/runs/$run/metrics.json" ]; then
            echo "skip $run (already done)" | tee -a "$LOG/batch.log"
            continue
        fi

        free_gb=$(( $(df --output=avail -k . | tail -1) / 1024 / 1024 ))
        if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
            echo "$(date '+%F %T')  STOP: only ${free_gb} GB free, at least ${MIN_FREE_GB} needed" \
                | tee -a "$LOG/batch.log"
            exit 1
        fi

        cooldown
        echo "$(date '+%F %T')  start $run  (free disk: ${free_gb} GB)" | tee -a "$LOG/batch.log"
        python -m src.training.train --model-name "$model" --seed "$s" \
            --num-epochs 16 --run-name "$run" > "$LOG/train_$run.log" 2>&1
        rc=$?
        echo "$(date '+%F %T')  end   $run  exit=$rc" | tee -a "$LOG/batch.log"

        cleanup_run "$run"

        if [ "$FIRST_ONLY" -eq 1 ]; then
            echo "first run done (--first-only): stopping here" | tee -a "$LOG/batch.log"
            exit 0
        fi
    done
done

echo "$(date '+%F %T')  batch finished" | tee -a "$LOG/batch.log"
