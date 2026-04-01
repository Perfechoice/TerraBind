#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/xlz/TerraBind/terrabind_chembert"
MODEL_ROOT="/home/xlz/models"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
SESSION="terrabind"
NOHUP_DIR="$ROOT/nohup"
LOG_DIR="$ROOT/logs"
CONDA_SH="$HOME/anaconda3/etc/profile.d/conda.sh"
CONDA_ENV="terrabind"
GPU_ENV="terrabind-5090"

BINDINGDB_TRAIN_CSV="/mnt/disk/xlz/terrabind/splits/bindingdb_train.csv"
BINDINGDB_VAL_CSV="/mnt/disk/xlz/terrabind/splits/bindingdb_val.csv"
BINDINGDB_OUTPUT_DIR="$ROOT/checkpoints/bindingdb_gpu"
BINDINGDB_LOG_BASENAME="bindingdb_gpu"
PROTEIN_MODEL_PATH="/mnt/disk/xlz/models/esm2_t36_3B_UR50D"
LIGAND_MODEL_PATH="/mnt/disk/xlz/models/ChemBERTa-zinc-base-v1"
DEFAULT_GPU_ID="${CUDA_VISIBLE_DEVICES:-1}"
DEFAULT_MAX_PROTEIN_LENGTH="512"
DEFAULT_MAX_LIGAND_LENGTH="128"

activate_env() {
  if [[ -f "$CONDA_SH" ]]; then
    # conda.sh may reference unset shell vars in non-interactive shells.
    set +u
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    set -u
    conda activate "$CONDA_ENV" >/dev/null 2>&1 || true
  fi
}

run_in_env() {
  if [[ ! -f "$CONDA_SH" ]]; then
    echo "conda.sh not found at $CONDA_SH" >&2
    exit 1
  fi
  set +u
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  set -u
  conda run --no-capture-output -n "$CONDA_ENV" "$@"
}

enter_root() {
  mkdir -p "$NOHUP_DIR" "$LOG_DIR"
  cd "$ROOT"
  export MODEL_ROOT="$MODEL_ROOT"
  export HF_HOME="$HF_HOME"
  export TRANSFORMERS_CACHE="$HF_HOME"
}

usage() {
  cat <<'USAGE'
Usage: terrabind_agent.sh <command> [args...]

Commands:
  shell                    Open an interactive shell in the TerraBind workspace
  run <cmd> [args...]      Run one command in the TerraBind workspace
  nohup <name> <cmd...>    Run a command in background and log to nohup/
  train-bindingdb          Start standard GPU BindingDB training in background
  tail-log [name]          Tail the latest log or one log file in logs/
  status                   Show workspace/env state and recent logs
  models                   List /home/xlz/models
  tmux-start               Start a dedicated tmux session rooted at TerraBind
  tmux-attach              Attach to the dedicated tmux session
  setup                    Create or update the terrabind conda environment
  smoke                    Run a lightweight import/sanity check
  pwd                      Print the enforced workspace root
USAGE
}

start_tmux() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    return 0
  fi

  local bootstrap
  bootstrap=$(cat <<EOF
source "$CONDA_SH" >/dev/null 2>&1 || true
conda activate "$CONDA_ENV" >/dev/null 2>&1 || true
export MODEL_ROOT="$MODEL_ROOT"
export HF_HOME="$HF_HOME"
export TRANSFORMERS_CACHE="$HF_HOME"
cd "$ROOT"
exec bash -i
EOF
)

  tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$bootstrap")"
}

latest_logs() {
  shopt -s nullglob
  local logs=("$LOG_DIR"/*.log "$NOHUP_DIR"/*.log)
  if [[ ${#logs[@]} -eq 0 ]]; then
    echo "(no nohup logs yet)"
    return 0
  fi
  ls -1t "${logs[@]}" | head -n 5
}

run_nohup_job() {
  local env_name="$1"
  local logfile="$2"
  shift 2
  enter_root
  nohup env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEFAULT_GPU_ID}" \
    bash -lc "set +u; source \"$CONDA_SH\"; set -u; cd \"$ROOT\"; conda run --no-capture-output -n \"$env_name\" $(printf '%q ' "$@")" \
    >"$logfile" 2>&1 < /dev/null &
  echo "started pid=$!"
  echo "log=$logfile"
}

start_bindingdb_training() {
  local timestamp logfile
  timestamp=$(date +%Y%m%d_%H%M%S)
  logfile="$LOG_DIR/${timestamp}_${BINDINGDB_LOG_BASENAME}.log"
  mkdir -p "$BINDINGDB_OUTPUT_DIR"
  run_nohup_job "$GPU_ENV" "$logfile" \
    python scripts/train_bindingdb.py \
      --train-csv "$BINDINGDB_TRAIN_CSV" \
      --val-csv "$BINDINGDB_VAL_CSV" \
      --output-dir "$BINDINGDB_OUTPUT_DIR" \
      --batch-size 1 \
      --epochs 1 \
      --max-protein-length "$DEFAULT_MAX_PROTEIN_LENGTH" \
      --max-ligand-length "$DEFAULT_MAX_LIGAND_LENGTH" \
      --device cuda \
      --protein-model-name "$PROTEIN_MODEL_PATH" \
      --ligand-model-name "$LIGAND_MODEL_PATH"
}

setup_env() {
  if [[ ! -f "$CONDA_SH" ]]; then
    echo "conda.sh not found at $CONDA_SH" >&2
    exit 1
  fi
  set +u
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  set -u
  cd "$ROOT"
  conda env update -n "$CONDA_ENV" -f environment.yml --prune
  conda run -n "$CONDA_ENV" pip install -e .
}

smoke_test() {
  enter_root
  run_in_env python - <<'PY'
from terrabind_chembert import TerraBindChemBERTConfig

config = TerraBindChemBERTConfig()
print("config_ok", config.protein_model_name, config.ligand_model_name)
PY
}

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  usage
  exit 1
fi
shift || true

case "$cmd" in
  shell)
    activate_env
    enter_root
    export PS1="(terrabind) ${PS1:-}"
    exec bash -i
    ;;
  run)
    if [[ $# -eq 0 ]]; then
      echo "run requires a command" >&2
      exit 1
    fi
    enter_root
    run_in_env "$@"
    exit $?
    ;;
  nohup)
    if [[ $# -lt 2 ]]; then
      echo "nohup requires a name and command" >&2
      exit 1
    fi
    job_name="$1"
    shift
    safe_name=$(printf "%s" "$job_name" | tr -cs 'A-Za-z0-9._-' '_')
    timestamp=$(date +%Y%m%d_%H%M%S)
    logfile="$NOHUP_DIR/${timestamp}_${safe_name}.log"
    run_nohup_job "$CONDA_ENV" "$logfile" "$@"
    ;;
  train-bindingdb)
    start_bindingdb_training
    ;;
  tail-log)
    enter_root
    if [[ $# -eq 0 ]]; then
      latest=$(latest_logs | head -n 1)
      if [[ -z "$latest" || "$latest" == "(no nohup logs yet)" ]]; then
        echo "no log files found" >&2
        exit 1
      fi
      exec tail -f "$latest"
    fi
    exec tail -f "$LOG_DIR/$1"
    ;;
  status)
    echo "workspace=$ROOT"
    echo "model_root=$MODEL_ROOT"
    echo "hf_home=$HF_HOME"
    echo "conda_env=$CONDA_ENV"
    echo "gpu_env=$GPU_ENV"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "tmux=$SESSION (running)"
    else
      echo "tmux=$SESSION (not running)"
    fi
    echo "recent_logs:"
    latest_logs
    ;;
  models)
    ls -la "$MODEL_ROOT"
    ;;
  tmux-start)
    start_tmux
    echo "tmux=$SESSION ready"
    ;;
  tmux-attach)
    start_tmux
    exec tmux attach -t "$SESSION"
    ;;
  setup)
    setup_env
    ;;
  smoke)
    smoke_test
    ;;
  pwd)
    echo "$ROOT"
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
