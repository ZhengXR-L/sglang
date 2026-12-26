"""Accuracy tests using the same sgl-eval adapter as SGLang CI."""

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

DATASETS = ("gpqa", "aime26", "mmmu_pro")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def check_server(url):
    base = url.rstrip("/").removesuffix("/v1")
    with urlopen(f"{base}/server_info", timeout=30) as response:
        info = json.load(response)
    # SGLang resolves the NEXTN alias to EAGLE at startup.
    if (
        info.get("quantization") != "mxfp4"
        or info.get("speculative_algorithm") not in ("NEXTN", "EAGLE")
        or info.get("speculative_num_steps") != 3
        or info.get("speculative_draft_model_quantization") not in (None, "unquant")
    ):
        raise SystemExit("Expected MXFP4 with three-step unquantized MTP")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--limit", type=positive, help="Examples per dataset")
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--max-tokens", type=positive, default=32768)
    parser.add_argument("--url", default="http://127.0.0.1:39761")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--data-dir", type=Path, default=os.getenv("DATASET_DIR") or None
    )
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    datasets = list(dict.fromkeys(args.datasets))
    if args.check_data and not args.data_dir:
        parser.error("--check-data requires DATASET_DIR or --data-dir")
    if not args.check_data and not args.out:
        parser.error("--out is required for evaluation")
    if args.data_dir:
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        from offline_data import load_offline, verify_bundle

        print(f"Offline dataset directory: {args.data_dir}", flush=True)
        verify_bundle(args.data_dir, datasets, full=args.check_data)
        if args.check_data:
            return

    from sgl_eval.registry import get

    from sglang.test.sgl_eval_utils import run_sgl_eval

    for name in datasets:
        get(name)
    if args.preflight:
        return

    check_server(args.url)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "accuracy.csv").open("x", newline="") as stream:
        writer = None
        for name in datasets:
            print(f"Evaluating {name}", flush=True)
            metrics = run_sgl_eval(
                SimpleNamespace(
                    eval_name=name,
                    load_examples=(
                        partial(load_offline, args.data_dir, name)
                        if args.data_dir
                        else None
                    ),
                    base_url=args.url,
                    model=args.model,
                    num_examples=args.limit,
                    num_threads=args.threads,
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    repeat=1,
                    thinking_mode="qwen-3",
                    sgl_eval_out_dir=args.out,
                )
            )
            path = Path(metrics["sgl_eval_metrics_path"])
            report = json.loads(path.read_text())
            row = {
                "dataset": name,
                "examples": report["num_examples"],
                "accuracy": metrics["accuracy"],
                "invalid_rate": metrics["invalid"],
                "truncated_rate": metrics.get("truncated_rate"),
                "threads": args.threads,
                "max_tokens": args.max_tokens,
                "metrics": str(path.relative_to(args.out)),
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print("RESULT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
