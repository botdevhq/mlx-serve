"""Measure a running loopback server. Restart it between MXFP8 dispatch arms."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import statistics
import time


def request(port, path, body=None):
    conn = http.client.HTTPConnection("localhost", port, timeout=600)
    try:
        data = json.dumps(body).encode() if body else None
        conn.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise RuntimeError(result)
        return result
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11234)
    parser.add_argument("--model")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    model = args.model or request(args.port, "/v1/models")["data"][0]["id"]

    def generate(index):
        prompt = f"Lesson {index + 1}. Write a 1500 word tutorial on compiler optimization with examples."
        body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                    max_tokens=256, seed=17, enable_mtp=args.mtp, enable_drafter=False, enable_pld=False)
        reply = request(args.port, "/v1/chat/completions", body)
        choice, = reply["choices"]
        timing = reply["timings"]
        if timing["predicted_n"] != 256 or choice["finish_reason"] != "length" or timing["cached_n"]:
            raise RuntimeError((choice["finish_reason"], timing))
        text = json.dumps(choice["message"], sort_keys=True).encode()
        return timing["predicted_per_second"], hashlib.sha256(text).hexdigest()

    for clients in (1, 4, 8):
        rates, wall = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
            for run in range(args.runs + 1):
                start = time.monotonic()
                batch = list(pool.map(generate, range(clients)))
                elapsed = time.monotonic() - start
                if run == 0:
                    continue
                decode, hashes = zip(*batch)
                rates.extend(decode)
                wall.append(clients * 256 / elapsed)
                print(json.dumps(dict(c=clients, mtp=args.mtp, run=run, seconds=elapsed,
                                      decode_tps=decode, message_sha256=hashes)), flush=True)
        print(json.dumps(dict(c=clients, mtp=args.mtp, median_stream_decode_tps=statistics.median(rates),
                              median_batch_wall_tps=statistics.median(wall))), flush=True)


if __name__ == "__main__":
    main()
