#!/usr/bin/env python3
"""Check a running Cascade-3 server with its original template, single-token </think> and no settings overrides."""

import argparse
import http.client
import json


def request(port, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        data = json.dumps(body).encode() if body is not None else None
        connection.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        response = connection.getresponse()
        reply = json.load(response)
        if response.status != 200:
            raise RuntimeError((response.status, reply))
        return reply
    finally:
        connection.close()


def check(port):
    model = request(port, "/v1/models")["data"][0]["id"]

    def tokens(**options):
        body = dict(model=model, messages=[dict(role="user", content="What is 2+2?")],
                    temperature=0, max_tokens=1, **options)
        return request(port, "/v1/chat/completions", body)["usage"]["prompt_tokens"]

    # The official tokenizer encodes the closing tag as one extra token.
    on = tokens(enable_thinking=True)
    counts = [tokens(), tokens(enable_thinking=False), tokens(reasoning_effort="none"),
              tokens(reasoning_effort="off"), tokens(chat_template_kwargs={"enable_thinking": False})]
    if counts != [on] + [on + 1] * 4:
        raise AssertionError(f"thinking on used {on} tokens, default and four off requests used {counts}")
    print(f"Cascade-3 prompt tokens with thinking on or default {on}, disabled {on + 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11234)
    check(parser.parse_args().port)
