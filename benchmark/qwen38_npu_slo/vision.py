"""Find the highest verified concurrency for a 10K image + text prompt."""

import argparse
import base64
import csv
import io
import json
import random
import statistics
from pathlib import Path

from PIL import Image

from bench import LIMIT, Case, payload, show_limits

INPUT = 10240
OUTPUT = 300
TTFT_LIMIT = 1000
REPEATS = 3
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def jpeg(rng):
    # Use a different synthetic image per request, encoded before the barrier.
    image = Image.frombytes("RGB", (1024, 1024), rng.randbytes(1024 * 1024 * 3))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class VisionCase(Case):
    def body(self, rank, seed, size, stream):
        rng = random.Random(seed)
        # Space-prefixed letters are single tokens in the Qwen tokenizer.
        # Vary the text before the image as well as the tail.
        letters = rng.choices("abcdefghijklmnopqrstuvwxyz", k=self.words)
        text = " ".join(letters[:64]) + IMAGE + " ".join(letters[64:])
        body = json.loads(payload([], rank, size, stream))
        del body["input_ids"]
        if self.replicas == 1:
            del body["routed_dp_rank"]
        body.update(text=text, image_data=[jpeg(rng)])
        return json.dumps(body, separators=(",", ":")).encode()

    def validate_response(self, meta, size, rank):
        super().validate_response(meta, size, rank)
        if meta.get("image_tokens") != self.image_tokens:
            raise ValueError(f"DP{rank}: missing or inconsistent image token count")
        return {"image_tokens": self.image_tokens}

    def warmup(self):
        self.flush()
        self.words = 512
        with self.post(self.body(0, -1, 1, False)) as response:
            meta = json.load(response)["meta_info"]
        self.image_tokens = meta.get("image_tokens", 0)
        if not 0 < self.image_tokens < meta["prompt_tokens"]:
            raise ValueError("Expected image_tokens from a vision-enabled Qwen server")
        self.words += INPUT - meta["prompt_tokens"]
        if self.words <= 64:
            raise ValueError("Image leaves too little room for the text prompt")
        for rank in range(self.replicas):
            with self.post(self.body(rank, -2 - rank, 16, False)) as response:
                self.validate_response(json.load(response)["meta_info"], 16, rank)
        print(
            f"Verified DP={self.replicas}: input={INPUT} image_tokens={self.image_tokens} "
            f"other_tokens={INPUT - self.image_tokens} cached=0"
        )

    def bodies(self, concurrency, size, repeat):
        return [
            self.body(
                i % self.replicas, (concurrency * 10 + repeat) * 100 + i, size, True
            )
            for i in range(concurrency)
        ]


def search(case, cap, budget, fixed=None):
    waves = []

    def measure(c, repeat):
        print(f"Wave {len(waves) + 1}/{budget} C={c} r={repeat}")
        row = case.wave(c, OUTPUT, repeat)
        passed = row["ttft_ms"] < TTFT_LIMIT and row["tpot_ms"] < LIMIT
        row = dict(row, status="PASS" if passed else "FAIL")
        waves.append(row)
        with (case.out / "waves.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if len(waves) == 1:
                writer.writeheader()
            writer.writerow(row)
        return passed

    # Probe with repeat 1. Reserve three new consecutive waves for confirmation.
    low, high = 0, cap + 1
    if fixed is None:
        while high - low > 1 and len(waves) < budget - REPEATS:
            if high == cap + 1:
                c = min(cap, max(1, 2 * low))
            else:
                c = (low + high) // 2
            if measure(c, 1):
                low = c
            else:
                high = c

    result = dict(
        input=INPUT,
        output=OUTPUT,
        image_tokens=case.image_tokens,
        cached_tokens=0,
        ttft_limit_ms=TTFT_LIMIT,
        tpot_limit_ms=LIMIT,
        status="NO_CONFIRMED_POINT",
        max_confirmed_c=None,
        cap=cap,
    )
    candidate = fixed or low
    while candidate and len(waves) + REPEATS <= budget:
        offset = 0 if fixed else 1
        checks = [measure(candidate, offset + i) for i in range(1, REPEATS + 1)]
        if all(checks):
            final = waves[-REPEATS:]
            result.update(
                status="PASS",
                max_confirmed_c=candidate,
                worst_wave_ttft_ms=max(r["ttft_ms"] for r in final),
                worst_wave_tpot_ms=max(r["tpot_ms"] for r in final),
            )
            for key in ("ttft_ms", "tpot_ms", "per_card_tok_s", "accept_length"):
                if final[0][key] is not None:
                    result[key] = statistics.mean(r[key] for r in final)
            break
        if fixed:
            break
        candidate -= 1
    result["waves"] = len(waves)
    result["tested_c"] = " ".join(map(str, sorted({r["concurrency"] for r in waves})))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:39761")
    parser.add_argument("--tp2", action="store_true", help="Use a single TP2 replica")
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--max-waves", type=int, default=10)
    parser.add_argument("--fixed", type=int, help="Only verify this total concurrency")
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.cap <= 96 or (
        args.fixed is not None and not 1 <= args.fixed <= args.cap
    ):
        parser.error("Require 1 <= fixed <= cap <= 96")
    if args.max_waves < (3 if args.fixed else 4):
        parser.error("Allow three confirmation waves and at least one search probe")
    if args.validate_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    show_limits(args.url)
    replicas = 1 if args.tp2 else 2
    case = VisionCase(args.url, INPUT, args.out, mtp=not args.no_mtp, replicas=replicas)
    print(f"Vision benchmark: TP={2 // replicas} DP={replicas}")
    case.warmup()
    if args.check_only:
        return
    result = search(case, args.cap, args.max_waves, args.fixed)
    result.update(tp_size=2 // replicas, dp_size=replicas)
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    print("RESULT", json.dumps(result))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
