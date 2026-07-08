#!/usr/bin/env bash
# LingBot-Video container entrypoint.
#   1. (optionally) auto-download the model into the /models volume
#   2. dispatch: idle | download | t2i/t2v/ti2v | <raw command>
set -euo pipefail

: "${MODELS_DIR:=/models}"
: "${MODEL_REPO:=robbyant/lingbot-video-moe-30b-a3b}"
: "${MODEL_DIR:=/models/lingbot-video-moe-30b-a3b}"
: "${AUTO_DOWNLOAD:=1}"
: "${FORCE_DOWNLOAD:=0}"
: "${HF_XET_HIGH_PERFORMANCE:=1}"
export HF_XET_HIGH_PERFORMANCE

log() { echo "[entrypoint] $*"; }

hf_bin() {
  if command -v hf >/dev/null 2>&1; then echo hf
  else echo huggingface-cli; fi
}

download_model() {
  local sentinel="$MODEL_DIR/.download_complete"
  mkdir -p "$MODEL_DIR"

  if [[ -f "$sentinel" && "$FORCE_DOWNLOAD" != "1" ]]; then
    log "model already present at $MODEL_DIR (set FORCE_DOWNLOAD=1 to re-verify)"
    return 0
  fi
  if [[ -f "$MODEL_DIR/model_index.json" && "$FORCE_DOWNLOAD" != "1" ]]; then
    log "found existing model_index.json — verifying/resuming download"
  fi

  local auth=()
  [[ -n "${HF_TOKEN:-}" ]] && auth=(--token "$HF_TOKEN")

  log "downloading '$MODEL_REPO' -> $MODEL_DIR"
  log "NOTE: this repo is ~130GB; the first run can take a long time."
  "$(hf_bin)" download "$MODEL_REPO" --local-dir "$MODEL_DIR" "${auth[@]}"
  touch "$sentinel"
  log "download complete."
}

if [[ "$AUTO_DOWNLOAD" == "1" ]]; then
  download_model
else
  log "AUTO_DOWNLOAD=0 — skipping model download (expecting weights already in $MODEL_DIR)"
fi

cmd="${1:-idle}"
case "$cmd" in
  ui)
    log "starting Gradio web UI on port ${GRADIO_SERVER_PORT:-7860} (model loads on first generation)"
    exec python /opt/ui/app.py
    ;;
  idle)
    log "READY. model_dir=$MODEL_DIR  outputs=$OUTPUT_DIR"
    log "generate with, e.g.:"
    log "  docker exec -it lingbot-video lingbot t2v \\"
    log "     --prompt_json /work/prompt.json --output /work/outputs/clip.mp4"
    log "or run the shipped example:  docker exec -it lingbot-video lingbot t2v"
    exec sleep infinity
    ;;
  download)
    log "download-only complete."
    exit 0
    ;;
  t2i|t2v|ti2v)
    exec lingbot "$cmd" "${@:2}"
    ;;
  lingbot)
    exec lingbot "${@:2}"
    ;;
  *)
    exec "$@"
    ;;
esac
