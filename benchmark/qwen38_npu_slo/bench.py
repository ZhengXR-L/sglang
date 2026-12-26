"""Measure TP1 x DP2 output throughput under a strict per-wave TPOT limit."""

import argparse
import csv
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

OUTPUT = 2048
LIMIT = 20.0
START = {2048: 16, 4096: 16, 16384: 16, 65536: 8, 131072: 4}


def tokens(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(1000, 5096) for _ in range(n)]


def payload(ids, rank, size, stream):
    return json.dumps(
        {
            "input_ids": ids,
            "routed_dp_rank": rank,
            "stream": stream,
            "return_logprob": False,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": size,
                "ignore_eos": True,
            },
        },
        separators=(",", ":"),
    ).encode()


def validate(meta, length, size, cached, rank):
    for key, expected in (
        ("prompt_tokens", length),
        ("completion_tokens", size),
        ("cached_tokens", cached),
        ("dp_rank", rank),
    ):
        if key == "dp_rank" and meta.get(key) is None:
            continue
        if meta.get(key) != expected:
            raise ValueError(
                f"DP{rank}: expected {key}={expected}, got {meta.get(key)}"
            )


class Case:
    def __init__(self, url, length, out, *, mtp=True, replicas=2):
        self.replicas = replicas
        self.mtp = mtp
        self.url = url.rstrip("/")
        self.length = length
        self.cached = round(length * 0.90 / 128) * 128 if length >= 16384 else 0
        self.prefix = tokens(length, self.cached)
        self.out = out

    def post(self, data, path="/generate"):
        req = Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            return build_opener(ProxyHandler({})).open(req, timeout=900)
        except HTTPError as exc:
            with exc:
                detail = exc.read(4096).decode("utf-8", errors="replace")
            body = json.loads(data)
            raise RuntimeError(
                f"HTTP {exc.code} {path} case={self.length} "
                f"rank={body.get('routed_dp_rank')} input={len(body.get('input_ids', []))} "
                f"max_new_tokens={body.get('sampling_params', {}).get('max_new_tokens')}: "
                f"{detail or exc.reason}"
            ) from None

    def flush(self):
        with self.post(b"{}", "/flush_cache?timeout=30") as response:
            if b"Cache flushed" not in response.read():
                raise RuntimeError("Failed to flush the dedicated server cache")

    def warmup(self):
        self.flush()

        def warm(ids, rank, size, cached):
            with self.post(payload(ids, rank, size, False)) as response:
                meta = json.load(response)["meta_info"]
            validate(meta, len(ids), size, cached, rank)

        for rank in range(self.replicas):
            if self.cached:
                warm(self.prefix + [5200], rank, 1, 0)
                suffix = tokens(self.length + 13, self.length - self.cached - 1)
                warm(self.prefix + [5300] + suffix, rank, 1, self.cached)
            else:
                ids = [5800 + rank] + tokens(self.length + rank, self.length - 1)
                warm(ids, rank, 16, 0)
        print(f"Verified both replicas: input={self.length} cached={self.cached}")

    def validate_response(self, meta, size, rank):
        validate(meta, self.length, size, self.cached, rank)
        return {}

    def read(self, data, rank, size, gate):
        gate.wait(timeout=60)
        start = time.perf_counter()
        first = None
        with self.post(data) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                event = json.loads(raw)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                meta = event.get("meta_info") or {}
                count = meta.get("completion_tokens", 0)
                if not count:
                    continue
                now = time.perf_counter()
                if first is None:
                    if count != 1:
                        raise ValueError(f"First stream event had {count} tokens")
                    first = now
                if count == size:
                    extra = self.validate_response(meta, size, rank)
                    verifies = meta.get("spec_verify_ct") or 0
                    accepted = meta.get("spec_accept_length") or 0
                    if self.mtp and not (verifies > 0 and accepted > 0):
                        raise ValueError("Missing MTP verification or acceptance data")
                    if not self.mtp and (verifies or accepted):
                        raise ValueError("Received speculative metrics with --no-mtp")
                    return dict(
                        rank=rank,
                        **extra,
                        start=start,
                        end=now,
                        ttft_ms=1000 * (first - start),
                        tpot_ms=1000 * (now - first) / (size - 1),
                        prompt_tokens=meta["prompt_tokens"],
                        completion_tokens=meta["completion_tokens"],
                        cached_tokens=meta["cached_tokens"],
                        spec_verify_ct=verifies if self.mtp else None,
                        spec_accept_length=accepted if self.mtp else None,
                    )
        raise RuntimeError(f"DP{rank}: incomplete output, expected {size} tokens")

    def bodies(self, concurrency, size, repeat):
        bodies = []
        for i in range(concurrency):
            key = (4 * concurrency + repeat - 1) * 128 + i
            marker = 6000 + key + (100000 if size != OUTPUT else 0)
            tail = tokens(self.length * 31 + key, self.length - self.cached - 1)
            bodies.append(payload(self.prefix + [marker] + tail, i % self.replicas, size, True))

        return bodies

    def wave(self, concurrency, size, repeat):
        bodies = self.bodies(concurrency, size, repeat)
        gate = threading.Barrier(concurrency)
        print(f"Start input={self.length} C={concurrency} output={size} r={repeat}")
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            tasks = [
                pool.submit(self.read, b, i % self.replicas, size, gate)
                for i, b in enumerate(bodies)
            ]
            rows = [task.result() for task in tasks]
        wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        row = {
            "input": self.length,
            "output": size,
            "concurrency": concurrency,
            "repeat": repeat,
            "hit_pct": 100 * self.cached / self.length,
            "tpot_ms": statistics.mean(r["tpot_ms"] for r in rows),
            "p95_ms": sorted(r["tpot_ms"] for r in rows)[
                math.ceil(0.95 * concurrency) - 1
            ],
            "ttft_ms": statistics.mean(r["ttft_ms"] for r in rows),
            "accept_length": (
                statistics.mean(r["spec_accept_length"] for r in rows)
                if self.mtp
                else None
            ),
            "per_card_tok_s": concurrency * size / wall / 2,
            "wall_s": wall,
        }
        path = self.out / f"{self.length}-c{concurrency}-o{size}-r{repeat}.json"
        with path.open("x") as f:
            json.dump(dict(row, requests=rows), f, indent=2)
        print(json.dumps(row))
        return row


def search(case, args):
    measured = {}
    used = 0
    reserve = args.confirm - 1
    pilot_limit = min(args.max_waves // 3, args.max_waves - args.confirm)
    search_limit = args.max_waves - reserve

    def run(c, size, repeat):
        nonlocal used
        used += 1
        print(f"Wave {used}/{args.max_waves} for input={case.length}")
        return case.wave(c, size, repeat)

    def test(c, size):
        nonlocal search_limit
        rows = measured.get((c, size))
        if not rows:
            if used >= (search_limit if size == OUTPUT else pilot_limit):
                return None
            rows = measured[c, size] = [run(c, size, 1)]
            # Keep room for a second candidate if the fastest fails confirmation.
            if size == OUTPUT and not args.grid and rows[0]["tpot_ms"] < LIMIT:
                search_limit = args.max_waves - 2 * reserve
        return all(r["tpot_ms"] < LIMIT for r in rows)

    def bracket(c, size, factor):
        low, high = 0, args.cap + 1
        while True:
            passed = test(c, size)
            if passed is None:
                return low or (c if size != OUTPUT else 0)
            if passed:
                low = c
                if low == args.cap or high <= args.cap:
                    break
                c = min(args.cap, max(c + 2, int(c * factor)))
            else:
                high = c
                if low or c == 1:
                    break
                c = max(1, min(c - 2, int(c / factor)))
        while high - low > max(2, high // 12):
            mid = (high + low) // 2
            if mid > low + 1:
                mid -= mid % 2
            passed = test(mid, size)
            if passed is None:
                break
            if passed:
                low = mid
            else:
                high = mid
        return low

    if args.grid:
        for c in sorted(set(args.grid)):
            test(c, OUTPUT)
    else:
        start = min(args.cap, START[case.length])
        if args.pilot < OUTPUT:
            start = bracket(start, args.pilot, 2) or 2
            start = min(args.cap, max(2, start))
        low = bracket(start, OUTPUT, 1.35)
        # A lower concurrency can have better throughput despite a lower batch size.
        for c in (low * 3 // 4, low // 2):
            if c > 0:
                test(max(1, c - c % 2), OUTPUT)

    points = {c: rows for (c, size), rows in measured.items() if size == OUTPUT}
    passing = [c for c in points if test(c, OUTPUT)]
    order = sorted(passing, key=lambda c: points[c][0]["per_card_tok_s"], reverse=True)
    # Confirm the fastest candidates, and separately check the highest concurrency.
    confirmed = set()
    for seq, count in ((order, 2), (sorted(passing, reverse=True), 1)):
        for c in seq:
            rows = points[c]
            while len(rows) < args.confirm and test(c, OUTPUT):
                if used >= args.max_waves:
                    break
                rows.append(run(c, OUTPUT, len(rows) + 1))
            if len(rows) >= args.confirm and test(c, OUTPUT):
                confirmed.add(c)
                count -= 1
                if count == 0:
                    break
    result = summarize(case.length, points, confirmed)
    result.update(waves=used, max_waves=args.max_waves)
    return result


def summarize(length, points, confirmed):
    def avg(c, key):
        if key == "accept_length" and points[c][0][key] is None:
            return None
        return statistics.mean(r[key] for r in points[c])

    result = {
        "input": length,
        "status": "NO_CONFIRMED_POINT",
        "max_confirmed_c": None,
        "tested_c": " ".join(map(str, sorted(points))),
    }
    if not confirmed:
        return result
    best = max(confirmed, key=lambda c: avg(c, "per_card_tok_s"))
    peak_c = max(confirmed)
    result.update(
        status="PASS",
        max_confirmed_c=peak_c,
        tok_s_per_card_at_max_c=avg(peak_c, "per_card_tok_s"),
        best_c=best,
        repeats=len(points[best]),
        worst_wave_tpot_ms=max(r["tpot_ms"] for r in points[best]),
    )
    for key in (
        "output",
        "hit_pct",
        "tpot_ms",
        "ttft_ms",
        "accept_length",
        "per_card_tok_s",
    ):
        result[key] = avg(best, key)
    return result


def show_limits(url):
    try:
        with build_opener(ProxyHandler({})).open(
            url.rstrip("/") + "/server_info", timeout=15
        ) as response:
            info = json.load(response)
    except (URLError, TimeoutError, ValueError) as exc:
        print(f"Could not read /server_info: {exc}")
        return
    fields = (
        "context_length",
        "max_total_num_tokens",
        "max_req_len",
        "max_req_input_len",
    )
    print("Server limits:", {k: info[k] for k in fields if k in info})


def acceptance_plan(parser, args):
    if args.check_only or any(
        getattr(args, k) is not None
        for k in ("grid", "lengths", "confirm", "max_waves", "pilot", "cap")
    ):
        parser.error("--accept cannot be combined with search options or --check-only")
    plan = {}
    for raw_length, raw_c, raw_base in args.accept:
        try:
            length, c, baseline = int(raw_length), int(raw_c), float(raw_base)
        except ValueError:
            parser.error("--accept expects INPUT_TOKENS CONCURRENCY BASELINE")
        if length not in START or length in plan:
            parser.error(f"Choose a unique input length from {list(START)}")
        if not 1 <= c <= 96 or not math.isfinite(baseline) or baseline <= 0:
            parser.error("Require concurrency 1..96 and a finite positive baseline")
        plan[length] = (c, baseline)
    return plan


def accept(case, concurrency, baseline):
    rows = []
    with (case.out / "acceptance.csv").open("a", newline="") as f:
        for repeat in range(1, 4):
            row = case.wave(concurrency, OUTPUT, repeat)
            tpot_ok = row["tpot_ms"] < LIMIT
            throughput_ok = row["per_card_tok_s"] > baseline
            verdict = dict(
                **row,
                tpot_limit_ms=LIMIT,
                baseline_per_card_tok_s=baseline,
                tpot_ok=tpot_ok,
                throughput_ok=throughput_ok,
                status="PASS" if tpot_ok and throughput_ok else "FAIL",
            )
            if repeat == 1:
                writer = csv.DictWriter(f, fieldnames=list(verdict))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(verdict)
            f.flush()
            rows.append(verdict)
            print("ACCEPT", json.dumps(verdict))

    failed = [str(r["repeat"]) for r in rows if r["status"] == "FAIL"]
    return dict(
        input=case.length,
        output=OUTPUT,
        concurrency=concurrency,
        status="FAIL" if failed else "PASS",
        failed_rounds=" ".join(failed),
        repeats=len(rows),
        hit_pct=rows[0]["hit_pct"],
        tpot_limit_ms=LIMIT,
        baseline_per_card_tok_s=baseline,
        worst_wave_tpot_ms=max(r["tpot_ms"] for r in rows),
        min_per_card_tok_s=min(r["per_card_tok_s"] for r in rows),
        tpot_ms=statistics.mean(r["tpot_ms"] for r in rows),
        per_card_tok_s=statistics.mean(r["per_card_tok_s"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--no-mtp", action="store_true", help="Benchmark a server without MTP"
    )
    parser.add_argument(
        "--accept",
        action="append",
        nargs=3,
        metavar=("INPUT_TOKENS", "CONCURRENCY", "BASELINE"),
        help="Run three fixed waves above BASELINE tokens/s/card. Repeat per length.",
    )
    parser.add_argument("--validate-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--url", default="http://127.0.0.1:39761")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, choices=START)
    parser.add_argument("--cap", type=int)
    parser.add_argument(
        "--max-waves",
        type=int,
        help="Maximum timed waves per input length, including pilots and repeats (default: 10)",
    )
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--grid", nargs="+", type=int)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify prompt/cache handling on both replicas without timing waves",
    )
    parser.add_argument("--confirm", type=int, choices=[2, 3, 4])
    args = parser.parse_args()
    plan = acceptance_plan(parser, args) if args.accept else {}
    for key, default in dict(cap=96, pilot=512, max_waves=10, confirm=2).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.max_waves < args.confirm:
        parser.error("--max-waves must be at least --confirm")
    if args.grid and len(set(args.grid)) + args.confirm - 1 > args.max_waves:
        parser.error(
            "Increase --max-waves to fit the grid and confirm at least one point"
        )
    if not (1 <= args.cap <= 96 and 2 <= args.pilot <= OUTPUT):
        parser.error("Require 1 <= cap <= 96 and 2 <= pilot <= 2048")
    if any(not 1 <= c <= args.cap for c in args.grid or []):
        parser.error("Grid points must be in [1, cap]")
    if args.validate_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    show_limits(args.url)
    results = []
    for length in dict.fromkeys(plan or args.lengths or START):
        case = Case(args.url, length, args.out, mtp=not args.no_mtp)
        print(
            f"Checking input={length} cached={case.cached} required_total={length + OUTPUT}"
        )
        case.warmup()
        if args.check_only:
            continue
        results.append(accept(case, *plan[length]) if plan else search(case, args))
        print("RESULT", json.dumps(results[-1]))
        fields = list(dict.fromkeys(key for row in results for key in row))
        with (args.out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
    if plan and any(r["status"] != "PASS" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
