# Qwen3.6 chat UI on EVB2

Run the vLLM server on EVB2 from the deployment directory. The EVB2 profile
enables per-request timing metrics.

```bash
./run-qwen36-evb2.sh --reasoning-parser qwen3
```

From the vLLM source root on your workstation, create the pinned Python 3.12
UI environment once and start the launcher.

```bash
ui_dir=examples/applications/chatbot/qwen36
uv venv --python 3.12 "$ui_dir/.venv"
uv pip install --python "$ui_dir/.venv/bin/python" -r "$ui_dir/requirements.txt"
./ui.sh
```

Use `uv --offline pip install` if the packages are already in the uv cache.

Open <http://127.0.0.1:7861>. The UI connects to `qwen36-bf16` at
`http://127.0.0.1:12021/v1` by default and allows four concurrent requests.
The launcher reuses an existing listener on port `12021` or starts a background
SSH forward to `evb2a:8000`. Configure the `evb2a` SSH alias for key-based login.
The launcher makes direct connections from the UI process, bypassing the
workstation proxy to reach the SSH forward.
The UI streams Qwen reasoning and answers separately. After each reply, the
performance panel shows prefill time from scheduling to the first token, decode
time from the first to the last token, decode token/s, and input and output token
counts. An older deployment profile can enable these timings at startup with
`--enable-per-request-metrics`.

Check the forwarded API from another terminal if the UI reports a connection
error.

```bash
curl --noproxy '*' --fail http://127.0.0.1:12021/v1/models
```

Run `./ui.sh --help` to see overrides for the model, API URL, host, and port.
When you pass `--model-url`, the UI uses that address directly.
Use `--no-qwen-thinking` to disable thinking for UI requests. Set `UI_VENV` to
reuse a separate environment with the dependencies from `requirements.txt`.
