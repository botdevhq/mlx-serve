"""Exercise a running Mistral 5 server on loopback with Python's standard library."""

import argparse
import base64
import http.client
import json
import re
import struct
import zlib


CONTROL = re.compile(
    r"\[/?(?:THINK|TOOL_CALLS|TOOL_RESULTS|ARGS|CALL_ID|MODEL_SETTINGS|"
    r"AVAILABLE_TOOLS|SYSTEM_PROMPT|INST|IMG|IMG_BREAK|IMG_END)\]"
)


def exchange(port, path, body=None, status=200):
    conn = http.client.HTTPConnection("localhost", port, timeout=300)
    try:
        headers = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
        data = json.dumps(body).encode() if body is not None else None
        conn.request("POST" if data else "GET", path, data, headers)
        reply = conn.getresponse()
        raw = reply.read().decode()
        assert reply.status == status, (path, reply.status, raw[:500])
        if body and body.get("stream"):
            assert reply.getheader("Content-Type", "").startswith("text/event-stream")
            return parse_stream(raw)
        return json.loads(raw)
    finally:
        conn.close()


def parse_stream(raw):
    events = []
    for frame in raw.replace("\r\n", "\n").strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        event = json.loads(fields["data"])
        assert fields["event"] == event["type"], fields
        if event["type"] != "ping":
            events.append(event)
    assert events[0]["type"] == "message_start"
    assert events[-2]["type"] == "message_delta" and events[-1]["type"] == "message_stop"
    blocks = []
    current = None
    for event in events[1:-2]:
        assert event["index"] == len(blocks), event
        if event["type"] == "content_block_start":
            assert current is None
            current = event["content_block"]
            args = ""
        elif event["type"] == "content_block_delta":
            delta = event["delta"]
            if current["type"] == "tool_use":
                assert delta["type"] == "input_json_delta"
                args += delta["partial_json"]
            elif delta["type"] == "signature_delta":
                assert current["type"] == "thinking"
                current["signature"] = current.get("signature", "") + delta["signature"]
            else:
                key = current["type"]
                assert key in ("thinking", "text") and delta["type"] == key + "_delta"
                current[key] += delta[key]
        else:
            assert event["type"] == "content_block_stop" and current is not None
            if current["type"] == "tool_use":
                current["input"] = json.loads(args)
            blocks.append(current)
            current = None
    assert blocks and current is None
    return {"content": blocks, "stop_reason": events[-2]["delta"]["stop_reason"],
            "usage": events[-2]["usage"]}


def red_image():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 128) * 128))
    png += chunk(b"IEND", b"")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11234)
    parser.add_argument("--model")
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    model = args.model or exchange(args.port, "/v1/models")["data"][0]["id"]
    seen = set()

    count_path = "/v1/messages/count_tokens?beta=true"
    error = exchange(args.port, count_path, {"model": model}, 400)
    assert error["type"] == "error" and error["error"]["type"] == "invalid_request_error", error

    def ask(messages, stream, reason, max_tokens=2048, **options):
        body = dict(model=model, messages=messages, stream=stream, temperature=0,
                    max_tokens=max_tokens, **options)
        count = exchange(args.port, count_path, dict(model=model, messages=messages, **options))
        assert set(count) == {"input_tokens"} and type(count["input_tokens"]) is int and count["input_tokens"] > 0, count
        reply = exchange(args.port, "/v1/messages", body)
        usage = reply["usage"]
        total = usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
        assert total == count["input_tokens"], (count, usage)
        if options.get("thinking", {}).get("type") == "disabled":
            assert all(b["type"] not in ("thinking", "redacted_thinking") for b in reply["content"]), reply
            assert usage["output_tokens_details"]["thinking_tokens"] == 0, usage
        assert reply["stop_reason"] == reason, reply
        assert not CONTROL.search(json.dumps(reply["content"])), reply
        return reply["content"]

    def direct_answer(blocks, expected):
        assert [b["type"] for b in blocks] == ["text"], blocks
        assert blocks[0]["text"].strip() == expected, blocks

    system = [{"type": "text", "text": "Be concise."}]
    tool = {"name": "lookup", "description": "Return a code for a fruit.",
            "input_schema": {"type": "object", "properties": {"fruit": {"type": "string"}},
                             "required": ["fruit"]}}
    history = [{"role": "user", "content": "Call lookup with fruit kiwi, then say only the returned code."}]
    for stream in (False, True):
        short = ask([{"role": "user", "content": "Reply OK"}], stream, "end_turn", max_tokens=256)
        assert any(b["type"] == "text" and b["text"].strip() for b in short), short
        direct = ask([{"role": "user", "content": "Reply OK"}], stream, "end_turn", max_tokens=256,
                     thinking={"type": "disabled"})
        direct_answer(direct, "OK")
        blocks = ask(history, stream, "tool_use", system=system, tools=[tool], thinking={"type": "disabled"},
                     tool_choice={"type": "tool", "name": "lookup", "disable_parallel_tool_use": True})
        call, = [b for b in blocks if b["type"] == "tool_use"]
        assert call["name"] == "lookup" and call["input"] == {"fruit": "kiwi"}, call
        assert re.fullmatch(r"toolu_[A-Za-z0-9_-]+", call["id"]) and call["id"] not in seen
        seen.add(call["id"])
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": "LIME47"}
        turns = history + [{"role": "assistant", "content": blocks}, {"role": "user", "content": [result]}]
        reply = ask(turns, stream, "end_turn", system=system, tools=[tool], thinking={"type": "enabled", "budget_tokens": 1024},
                    output_config={"effort": "high"})
        assert "LIME47" in "".join(b.get("text", "") for b in reply), reply
        if args.vision:
            content = [red_image(), {"type": "text", "text": "Name the color in this image in one English word."}]
            reply = ask([{"role": "user", "content": content}], stream, "end_turn", system=system, thinking={"type": "disabled"})
            direct_answer(reply, "Red")

    refused = exchange(args.port, "/v1/responses", {"model": model, "input": "Hello"}, 400)
    message = refused["error"]["message"]
    assert "/v1/messages" in message and "/v1/chat/completions" in message, refused
    print("PASS Mistral 5 Messages, count_tokens, disabled thinking, JSON and SSE, tool replay, Responses refusal, vision =", args.vision)


if __name__ == "__main__":
    main()
