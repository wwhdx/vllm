# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream Qwen3.6 reasoning, answers, and timing from a vLLM server."""

import argparse
import socket
import subprocess

import gradio as gr
from openai import APIConnectionError, OpenAI

THINKING_TITLE = "思考过程"
EVB2_FORWARD_PORT = 12021
EVB2_MODEL_URL = f"http://127.0.0.1:{EVB2_FORWARD_PORT}/v1"


def format_performance(metrics, usage):
    timings = metrics or {}
    prefill_ms = timings.get("time_to_first_token_ms")
    decode_ms = timings.get("generation_time_ms")
    mean_itl_ms = timings.get("mean_itl_ms")

    parts = []
    if prefill_ms is not None:
        parts.append(f"**Prefill** {prefill_ms / 1000:.3f} s")
    if decode_ms is not None:
        decode = f"**Decode** {decode_ms / 1000:.3f} s"
        if mean_itl_ms is not None and mean_itl_ms > 0:
            decode += f" ({1000 / mean_itl_ms:.2f} token/s)"
        parts.append(decode)
    if not parts:
        parts.append("vLLM 未返回阶段计时")
    if usage is not None:
        parts.append(
            f"输入 {usage.prompt_tokens} token，输出 {usage.completion_tokens} token"
        )

    return "**最近一次回复** · " + " · ".join(parts)


def chat_reply(thinking, answer, *, thinking_done):
    if not thinking.strip():
        return answer
    reply = [
        gr.ChatMessage(
            content=thinking,
            metadata={
                "title": THINKING_TITLE,
                "status": "done" if thinking_done else "pending",
            },
        )
    ]
    if answer.strip():
        reply.append(gr.ChatMessage(content=answer))
    return reply


def predict(message, history, client, model_name, temp, stop_token_ids, qwen_thinking):
    messages = [
        {"role": "system", "content": "You are a great AI assistant."},
        *(
            {"role": item["role"], "content": item["content"]}
            for item in history
            if (item.get("metadata") or {}).get("title") != THINKING_TITLE
        ),
        {"role": "user", "content": message},
    ]
    extra_body = {
        "repetition_penalty": 1,
        "stop_token_ids": [int(token_id) for token_id in stop_token_ids.split(",")]
        if stop_token_ids
        else [],
        "chat_template_kwargs": {"enable_thinking": qwen_thinking},
    }

    content = ""
    reasoning = ""
    thinking = ""
    answer = ""
    usage = None
    metrics = None
    with client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temp,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body,
    ) as stream:
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
                metrics = (chunk.model_extra or {}).get("metrics")
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning_delta = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if not (delta.content or reasoning_delta):
                continue
            content += delta.content or ""
            reasoning += reasoning_delta or ""

            if qwen_thinking and not reasoning:
                # Qwen puts the opening tag in the prompt when thinking is enabled.
                thinking, end_tag, answer = content.removeprefix("<think>").partition(
                    "</think>"
                )
                thinking_done = bool(end_tag)
            else:
                thinking, answer = reasoning, content
                thinking_done = bool(answer.strip())

            yield chat_reply(thinking, answer, thinking_done=thinking_done), ""

    yield (
        chat_reply(thinking, answer, thinking_done=True),
        format_performance(metrics, usage),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3.6 chat UI for EVB2 vLLM")
    parser.add_argument(
        "--model-url", help=f"API URL (default: forward evb2a to {EVB2_MODEL_URL})"
    )
    parser.add_argument("-m", "--model", default="qwen36-bf16")
    parser.add_argument("--temp", type=float, default=0)
    parser.add_argument(
        "--stop-token-ids", default="", help="Comma-separated token IDs"
    )
    parser.add_argument(
        "--qwen-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the Qwen thinking template (default: on)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    return parser.parse_args()


def ensure_evb2_forward():
    try:
        with socket.create_connection(("127.0.0.1", EVB2_FORWARD_PORT), timeout=1):
            return
    except ConnectionRefusedError:
        pass

    try:
        subprocess.run(
            [
                "ssh",
                "-fNT",
                "-S",
                "none",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
                "-L",
                f"127.0.0.1:{EVB2_FORWARD_PORT}:127.0.0.1:8000",
                "evb2a",
            ],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("无法建立 EVB2 的 SSH 转发。请检查 ssh evb2a。") from None


def build_gradio_interface(client, model_name, temp, stop_token_ids, qwen_thinking):
    def chat_predict(message, history):
        try:
            yield from predict(
                message,
                history,
                client,
                model_name,
                temp,
                stop_token_ids,
                qwen_thinking,
            )
        except APIConnectionError as exc:
            raise gr.Error(
                "无法连接 vLLM 后端。请检查板端服务、SSH 转发及 --model-url。",
                print_exception=False,
            ) from exc

    with gr.Blocks(title=model_name) as interface:
        performance = gr.Markdown(render=False)
        gr.ChatInterface(
            fn=chat_predict,
            title=model_name,
            additional_outputs=[performance],
        )
        performance.render()
    return interface


def main():
    args = parse_args()
    model_url = args.model_url
    if model_url is None:
        ensure_evb2_forward()
        model_url = EVB2_MODEL_URL
    with OpenAI(api_key="EMPTY", base_url=model_url) as client:
        interface = build_gradio_interface(
            client, args.model, args.temp, args.stop_token_ids, args.qwen_thinking
        )
        interface.queue().launch(
            server_name=args.host, server_port=args.port, share=False
        )


if __name__ == "__main__":
    main()
