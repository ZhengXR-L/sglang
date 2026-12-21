import json
import os
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

env = os.environ
out = Path(sys.argv[1])
port = int(env["BASE_PORT"])
host = env["HOST"]
timeout = int(env["TIMEOUT"])
size = len(env["NPU_DEVICES"].split(",")) // 2
count = int(env["NEW_TOKENS"])
lengths = list(map(int, env["LENGTHS"].split(",")))
if count < 2 or min(lengths) < 1 or max(lengths) + count > 2048:
    raise ValueError("Invalid prompt or generation length")


def send(offset, room, length):
    payload = dict(
        input_ids=[101 + i % 80 for i in range(length)],
        bootstrap_host=host,
        bootstrap_port=port + 2,
        bootstrap_room=room,
        sampling_params=dict(
            temperature=0, max_new_tokens=count if offset else 1, ignore_eos=True
        ),
    )
    response = requests.post(
        f"http://{host}:{port + offset}/generate", json=payload, timeout=timeout
    )
    if not response.ok:
        raise RuntimeError(f"{offset}: {response.status_code} {response.text[:800]}")
    return response.json()


for role, expected in [("prefill", size if env["P_DWDP"] == "1" else None), ("decode", None)]:
    log = (out / f"{role}.log").read_text(errors="replace")
    if any(
        f"'{key}': {value!r}" not in log
        for key, value in dict(
            disaggregation_mode=role,
            disaggregation_transfer_backend="ascend",
            dense_dwdp_size=expected,
        ).items()
    ):
        raise RuntimeError(f"Unexpected {role} server_args")

    if expected:
        for group in ("KDA", "MLA", "shared experts", "latent projections"):
            for rank in range(size):
                if f"Dense DWDP {group}: group rank {rank} of {size}," not in log:
                    raise RuntimeError(f"Missing {group} on rank {rank}")
    elif "Dense DWDP: mapped" in log:
        raise RuntimeError(f"Unexpected DWDP mapping on {role}")

base = secrets.randbits(48) * size
reference = {}
if env["BASELINE"]:
    lines = Path(env["BASELINE"]).read_text().splitlines()
    for line in lines:
        row = json.loads(line)
        if not row["ok"] or reference.setdefault(row["length"], row["tokens"]) != row["tokens"]:
            raise ValueError("Invalid baseline")
    if not set(lengths).issubset(reference):
        raise ValueError("Missing baseline lengths")
ranks = [set(), set()]
with ThreadPoolExecutor(2) as pool, (out / "results.jsonl").open("w") as f:
    for index, length in enumerate(lengths * size):
        repeat, position = divmod(index, len(lengths))
        room = base + index * size + (position + repeat) % size
        start = time.monotonic()
        futures = [pool.submit(send, offset, room, length) for offset in (0, 20)]
        p, d = [future.result() for future in futures]
        print(room, p, d, flush=True)
        tokens = d["output_ids"]
        expected = reference.setdefault(length, tokens)
        dp = [res["meta_info"]["dp_rank"] for res in (p, d)]
        for seen, rank in zip(ranks, dp):
            seen.add(rank)
        ok = (
            len(tokens) == count
            and p["output_ids"] == tokens[:1]
            and tokens == expected
            and dp[0] == room % size
            and all(
                res["meta_info"]["prompt_tokens"] == length
                and res["meta_info"]["finish_reason"]["type"] == "length"
                for res in (p, d)
            )
        )
        row = dict(
            room=room,
            length=length,
            dp=dp,
            first=p["output_ids"],
            tokens=tokens,
            expected=expected,
            ok=ok,
            seconds=round(time.monotonic() - start, 3),
        )
        print(json.dumps(row), file=f, flush=True)
        if not ok:
            raise RuntimeError(f"Mismatch: {row}")
if any(seen != set(range(size)) for seen in ranks):
    raise RuntimeError(f"Incomplete DP coverage: {ranks}")
