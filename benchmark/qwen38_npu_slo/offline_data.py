"""Read the portable Qwen evaluation bundle with sgl-eval 0.1.3 formatters."""

import csv
import hashlib
import io
import json
import random
from itertools import islice

FILES = {
    "gpqa": ("gpqa_diamond.csv",),
    "aime26": ("aime26.jsonl",),
    "mmmu_pro": ("mmmu0.parquet", "mmmu1.parquet"),
}
IMAGE_KEYS = {f"image_{i}" for i in range(1, 8)}
COUNTS = {"gpqa": 198, "aime26": 30, "mmmu_pro": 1730}


def examples(root, name):
    from sgl_eval.evals._loader import _row_to_example

    if name == "aime26":
        with (root / "aime26.jsonl").open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield _row_to_example(json.loads(line), i, name)
    elif name == "gpqa":
        from sgl_eval._vendored.nemo_skills.dataset.gpqa.prepare import format_entry

        # Use the registry's Diamond seed, without changing the caller's RNG.
        with (root / "gpqa_diamond.csv").open(encoding="utf-8-sig", newline="") as f:
            state = random.getstate()
            try:
                random.seed(42)
                rows = [format_entry(row) for row in csv.DictReader(f)]
            finally:
                random.setstate(state)
        for i, row in enumerate(rows):
            yield _row_to_example(row, i, name)
    else:
        import pyarrow.parquet as pq
        from PIL import Image, ImageOps
        from sgl_eval.evals._mmmu_pro import _build_example

        i = 0
        for filename in FILES[name]:
            with pq.ParquetFile(root / filename) as shard:
                for batch in shard.iter_batches(batch_size=8):
                    for row in batch.to_pylist():
                        for key, value in row.items():
                            if key in IMAGE_KEYS and value:
                                with Image.open(io.BytesIO(value["bytes"])) as image:
                                    row[key] = ImageOps.exif_transpose(image)
                        yield _build_example(row, i)
                        i += 1


def load_offline(root, name, num_examples):
    return list(islice(examples(root, name), num_examples))


def verify_bundle(root, names, *, full=False):
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest}. Check DATASET_DIR and unpack the bundle.")
    hashes = {}
    for line in manifest.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        hashes[filename] = digest
    for name in names:
        for filename in FILES[name]:
            path = root / filename
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if hashes.get(filename) != digest:
                raise SystemExit(f"Checksum mismatch: {path}")
        count = images = 0
        for example in islice(examples(root, name), None if full else 1):
            if not example.inputs["problem"] or example.target is None:
                raise ValueError(f"Invalid {name} example {example.id}")
            images += len(example.media)
            count += 1
        if count != (COUNTS[name] if full else 1):
            raise ValueError(f"Unexpected {name} example count: {count}")
        if full and name == "mmmu_pro" and not images:
            raise ValueError("No MMMU-Pro images loaded")
        print(f"Offline {name}: checksum OK, decoded {count} examples, {images} images")
