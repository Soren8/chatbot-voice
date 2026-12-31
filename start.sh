#!/usr/bin/env bash
# Startup script for the voice service.
# Downloads models to the persistent cache volume on first run,
# then launches uvicorn.  Subsequent starts skip downloading entirely.
set -euo pipefail

export VOICE_MODE="${VOICE_MODE:-lightweight}"
PARAKEET_MODEL="${STT_MODEL_ID:-nvidia/parakeet-tdt-0.6b-v2}"
export TTS_PROVIDER="${TTS_PROVIDER:-kokoro}"
if [ "$VOICE_MODE" = "lightweight" ]; then
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

echo "[start] voice_mode=${VOICE_MODE}"
echo "[start] tts_provider=${TTS_PROVIDER}"
echo "[start] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

if [ "$TTS_PROVIDER" = "kokoro" ]; then
    echo "[start] ensuring Kokoro TTS model cached"
    python3 - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
snapshot_download("hexgrad/Kokoro-82M", cache_dir=os.environ.get("HF_HOME", "/app/model_cache"))
print("[start] Kokoro model cache ready.", flush=True)
PYEOF
fi

if [ "$VOICE_MODE" != "lightweight" ]; then
echo "[start] ensuring STT model cached: ${PARAKEET_MODEL}"
python3 - <<PYEOF
import os, nemo.collections.asr as nemo_asr
# from_pretrained downloads to NEMO_CACHE_DIR on cache miss; no-op on hit
model = nemo_asr.models.ASRModel.from_pretrained("${PARAKEET_MODEL}")
del model   # free memory before uvicorn takes over
print("[start] STT model cache ready.", flush=True)
PYEOF
fi

echo "[start] starting uvicorn"
exec uvicorn src.main:app --host 0.0.0.0 --port 5100
