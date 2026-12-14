#!/usr/bin/env bash
# Run the local Qwen3.6 chat UI against the forwarded vLLM API.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ui_dir="$script_dir/examples/applications/chatbot/qwen36"
ui_venv=${UI_VENV:-"$ui_dir/.venv"}
python="$ui_venv/bin/python"

if [[ ! -x "$python" ]]; then
    printf 'Create the Gradio environment with uv before running ui.sh.\n' >&2
    printf '  uv venv --python 3.12 %q\n' "$ui_venv" >&2
    printf '  uv pip install --python %q -r %q\n' "$python" "$ui_dir/requirements.txt" >&2
    exit 1
fi

# Use direct connections for the API forward and Gradio's local checks.
export NO_PROXY='*' no_proxy='*'
export GRADIO_ANALYTICS_ENABLED=False
export GRADIO_DEFAULT_CONCURRENCY_LIMIT="${GRADIO_DEFAULT_CONCURRENCY_LIMIT:-4}"

exec "$python" -I -B "$ui_dir/chat.py" "$@"
