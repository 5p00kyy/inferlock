#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-}"
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
LLAMA_BACKEND="${LLAMA_BACKEND:-http://127.0.0.1:8082}"
VLLM_BACKEND="${VLLM_BACKEND:-http://127.0.0.1:8090}"
if [[ -z "${VLLM_STOP_SET:-}" ]]; then
  VLLM_STOP_SET=0
  if [[ -v VLLM_STOP ]]; then VLLM_STOP_SET=1; fi
fi
VLLM_STOP="${VLLM_STOP:-/opt/vllm/stop.sh}"
INFERENCE_GPU_LOCK="${INFERENCE_GPU_LOCK:-/run/inference-gpu.lock}"
INFERENCE_GPU_LOCK_TIMEOUT="${INFERENCE_GPU_LOCK_TIMEOUT:-300}"
LLAMA_UNLOAD_CMD="${LLAMA_UNLOAD_CMD:-}"
LLAMA_UNLOAD_TIMEOUT="${LLAMA_UNLOAD_TIMEOUT:-180}"
VLLM_STOP_TIMEOUT="${VLLM_STOP_TIMEOUT:-120}"

if [[ -n "${LLAMA_API_KEY_FILE:-}" && -r "${LLAMA_API_KEY_FILE}" ]]; then
  LLAMA_API_KEY="$(<"${LLAMA_API_KEY_FILE}")"
else
  LLAMA_API_KEY="${LLAMA_API_KEY:-}"
fi
export LLAMA_BACKEND VLLM_BACKEND VLLM_STOP VLLM_STOP_SET INFERENCE_GPU_LOCK INFERENCE_GPU_LOCK_TIMEOUT LLAMA_UNLOAD_CMD LLAMA_API_KEY LLAMA_UNLOAD_TIMEOUT VLLM_STOP_TIMEOUT

with_gpu_lock() {
  local unlocked_action="$1"
  if [[ "${INFERENCE_GPU_LOCK_HELD:-0}" == "1" ]]; then
    "$SCRIPT_PATH" "$unlocked_action"
  else
    env INFERENCE_GPU_LOCK_HELD=1 flock -x --timeout "$INFERENCE_GPU_LOCK_TIMEOUT" "$INFERENCE_GPU_LOCK" "$SCRIPT_PATH" "$unlocked_action"
  fi
}

require_gpu_lock_held() {
  if ! : 2>/dev/null >>"$INFERENCE_GPU_LOCK"; then
    echo "refusing $ACTION: cannot open GPU lock $INFERENCE_GPU_LOCK" >&2
    exit 1
  fi
  if flock -n "$INFERENCE_GPU_LOCK" true 2>/dev/null; then
    echo "refusing $ACTION: GPU lock $INFERENCE_GPU_LOCK is not held; use prepare-vllm or prepare-llama, or call from a holder of the lock" >&2
    exit 1
  fi
}

unload_llama() {
  if [[ -n "$LLAMA_UNLOAD_CMD" ]]; then
    bash -c "$LLAMA_UNLOAD_CMD"
    return
  fi

  python3 - <<'PY'
import json, os, time, urllib.request, urllib.error
base = os.environ.get('LLAMA_BACKEND', 'http://127.0.0.1:8082')
key = os.environ.get('LLAMA_API_KEY', '')
timeout = float(os.environ.get('LLAMA_UNLOAD_TIMEOUT', '180'))
headers = {'Authorization': f'Bearer {key}'} if key else {}

def req(path, data=None, timeout=10):
    body = None
    h = dict(headers)
    if data is not None:
        body = json.dumps(data).encode()
        h['Content-Type'] = 'application/json'
    return urllib.request.urlopen(urllib.request.Request(base + path, data=body, headers=h), timeout=timeout)

def loaded_models():
    try:
        with req('/v1/models', timeout=10) as r:
            payload = json.load(r)
        data = payload.get('data') if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return None
    except urllib.error.URLError as e:
        # Nobody listens on the port: llama.cpp is not running, so it holds no GPU memory.
        return [] if isinstance(e.reason, ConnectionRefusedError) else None
    except Exception:
        return None
    for m in data:
        if not isinstance(m, dict):
            return None
        status = m.get('status')
        if not isinstance(status, dict) or not isinstance(status.get('value'), str):
            return None
    return [m.get('id') for m in data if m['status']['value'] != 'unloaded']

for model in [m for m in (loaded_models() or []) if m]:
    try:
        with req('/models/unload', {'model': model}, timeout=30) as r:
            r.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors='replace').lower()
        already_unloaded = e.code == 400 and 'model' in body and 'not found' in body
        if e.code not in (404, 409) and not already_unloaded:
            raise

deadline = time.time() + timeout
while time.time() < deadline:
    loaded = loaded_models()
    if loaded is not None and not loaded:
        print('llama_unloaded')
        break
    time.sleep(2)
else:
    raise SystemExit('timed out waiting for llama models to unload')
PY
}

stop_vllm() {
  if [[ "$VLLM_STOP_SET" == "1" ]]; then
    if [[ -n "$VLLM_STOP" && ! -x "$VLLM_STOP" ]]; then
      echo "refusing $ACTION: VLLM_STOP $VLLM_STOP is not executable" >&2
      exit 1
    fi
    if [[ -n "$VLLM_STOP" ]]; then
      "$VLLM_STOP" >/dev/null 2>&1
    fi
  elif [[ -x "$VLLM_STOP" ]]; then
    # Unset: a missing or unusable default script is skipped; the health
    # check below decides whether vLLM is actually gone.
    "$VLLM_STOP" >/dev/null 2>&1
  fi
  python3 - <<'PY'
import http.client, os, time, urllib.request, urllib.error
base = os.environ.get('VLLM_BACKEND', 'http://127.0.0.1:8090')
timeout = float(os.environ.get('VLLM_STOP_TIMEOUT', '120'))
deadline = time.time() + timeout
while time.time() < deadline:
    try:
        urllib.request.urlopen(base + '/health', timeout=2).read()
    except urllib.error.HTTPError:
        pass
    except urllib.error.URLError as e:
        # A clean close with no reply (RemoteDisconnected, a subclass of
        # ConnectionResetError) is not proof vLLM is gone: keep polling.
        if isinstance(getattr(e, 'reason', None), http.client.RemoteDisconnected):
            pass
        elif isinstance(getattr(e, 'reason', None), (ConnectionRefusedError, ConnectionResetError)):
            print('vllm_stopped')
            break
    except http.client.RemoteDisconnected:
        pass
    except (ConnectionRefusedError, ConnectionResetError):
        print('vllm_stopped')
        break
    except Exception:
        pass
    time.sleep(1)
else:
    raise SystemExit('timed out waiting for vLLM backend to stop')
PY
}

case "$ACTION" in
  prepare-vllm)
    with_gpu_lock prepare-vllm-unlocked
    ;;
  prepare-llama)
    with_gpu_lock prepare-llama-unlocked
    ;;
  prepare-vllm-unlocked)
    require_gpu_lock_held
    unload_llama
    ;;
  prepare-llama-unlocked)
    require_gpu_lock_held
    stop_vllm
    ;;
  status)
    status_failed=0
    if health=$(curl -fsS --max-time 5 "$LLAMA_BACKEND/health" 2>/dev/null); then
      printf '%s\n' "$health"
    else
      echo "llama backend unreachable: $LLAMA_BACKEND"
      status_failed=1
    fi
    if health=$(curl -fsS --max-time 5 "$VLLM_BACKEND/health" 2>/dev/null); then
      printf '%s\n' "$health"
    else
      echo "vllm backend unreachable: $VLLM_BACKEND"
      status_failed=1
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits || true
    else
      echo "nvidia-smi not found"
    fi
    exit "$status_failed"
    ;;
  *)
    echo "usage: $0 {prepare-vllm|prepare-llama|prepare-vllm-unlocked|prepare-llama-unlocked|status}" >&2
    exit 2
    ;;
esac
