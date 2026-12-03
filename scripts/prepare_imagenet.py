"""Write ImageFolder splits and UP manifests from the ILSVRC ImageNet-1K Parquet files."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq


def prepare_split(files, output, split, expected):
    rows = sum(pq.ParquetFile(path).metadata.num_rows for path in files)
    if rows != expected:
        raise ValueError(f"{split}: expected {expected} source images, found {rows}")
    folder = output / split
    classes = [folder / f"{label:04d}" for label in range(1000)]
    for path in classes:
        path.mkdir(parents=True, exist_ok=True)
    seen = set()
    meta = output / "meta" / f"{split}.txt"
    meta.parent.mkdir(exist_ok=True)
    draft = meta.with_suffix(".tmp")
    with draft.open("w", encoding="utf-8", newline="\n") as stream:
        for path in files:
            parquet = pq.ParquetFile(path)
            ordinal = 0
            for batch in parquet.iter_batches(
                batch_size=64, columns=["image", "label"]
            ):
                for row in batch.to_pylist():
                    ordinal += 1
                    label, raw = row["label"], row["image"]["bytes"]
                    if not raw or not 0 <= label < len(classes):
                        raise ValueError(f"Invalid record in {path.name} at {ordinal}")
                    seen.add(label)
                    # Preserve the source bytes and the historical ImageFolder sort order.
                    suffix = "png" if raw.startswith(b"\x89PNG") else "JPEG"
                    prefix = "validation" if split == "val" else "train"
                    name = f"{prefix}__{path.stem}__{ordinal:07d}.{suffix}"
                    dest = classes[label] / name
                    if dest.exists():
                        if dest.read_bytes() != raw:
                            raise ValueError(f"Existing image differs: {dest}")
                    else:
                        partial = dest.with_suffix(".part")
                        partial.write_bytes(raw)
                        partial.replace(dest)
                    stream.write(f"{dest.relative_to(folder).as_posix()} {label}\n")
    if len(seen) != len(classes):
        raise ValueError(f"{split}: expected 1000 populated classes, found {len(seen)}")
    draft.replace(meta)
    print(f"{split}: {rows} images, {len(seen)} classes, {meta}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for source, split, count in (
        ("train", "train", 1281167),
        ("validation", "val", 50000),
    ):
        prepare_split(
            sorted(args.shards.glob(f"{source}-*.parquet")), args.output, split, count
        )
