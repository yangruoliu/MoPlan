"""Validate the inputs and completed artifacts of a batch cache run."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from moplan.artifact_identity import checkpoint_identity, digest, file_digest, model_identity


def read_rows(manifest):
    with Path(manifest).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "first_frame_path", "caption"}
    if not rows or not required <= rows[0].keys():
        raise ValueError("manifest needs sample_id, first_frame_path and caption")
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not sid or Path(sid).name != sid or sid in (".", "..") for sid in ids):
        raise ValueError("sample IDs must be unique, nonempty filenames")
    if any(not row["caption"].strip() for row in rows):
        raise ValueError("empty captions are not supported")
    return rows


def missing_ids(folder, ids):
    return [sid for sid in ids if not (Path(folder) / f"{sid}.pt").is_file()]


def inputs(manifest, repo):
    rows = read_rows(manifest)
    masks = os.environ.get("MASKS_DIR")
    source = {str(p.relative_to(repo)): file_digest(p)
              for directory in ("moplan", "scripts", "launch")
              for p in sorted((repo / directory).rglob("*")) if p.suffix in (".py", ".sh")}
    return {
        "version": 1, "rows": rows,
        "images": {r["sample_id"]: file_digest(r["first_frame_path"]) for r in rows},
        "masks": {r["sample_id"]: file_digest(Path(masks) / (r["sample_id"] + ".pt")) for r in rows} if masks else None,
        "sam": None if masks else file_digest(os.environ["SAM2_CHECKPOINT"]),
        "checkpoint": checkpoint_identity(os.environ["STAGE1_CKPT"],
            ("backend_params.pt", "decoder.pt", "resolved_config.yaml", "prior_latent.pt")),
        "model": model_identity(os.environ["WAN_MODEL_DIR"]),
        "frames": int(os.environ["FRAMES"]), "fps": float(os.environ["FPS"]),
        "stage1_shards": len(os.environ["STAGE1_GPUS"].split()),
        "horizons": os.environ["QUERY_HORIZONS"], "source": digest(source),
    }


def artifacts(work, ids):
    return {folder: {sid: file_digest(work / folder / f"{sid}.pt") for sid in ids}
            for folder in ("stage1/flows", "cache_base", "cache_pred", "cache")}


def bind_work(work, identity):
    work = Path(work)
    receipt = work / "CACHE_INPUTS.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous != identity:
            raise ValueError("cache inputs/configuration changed; use a new WORK directory")
    else:
        if any(work.rglob("*.pt")) or any(work.rglob("*RECEIPT.json")):
            raise ValueError("existing caches have no input identity; use a new WORK directory")
        work.mkdir(parents=True, exist_ok=True)
        temporary = receipt.with_suffix(f".tmp-{os.getpid()}")
        temporary.write_text(json.dumps(identity, sort_keys=True) + "\n")
        temporary.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("begin", "complete", "check"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        ids = (args.work / "ids.txt").read_text().splitlines()
        raise SystemExit(bool(missing_ids(args.folder, ids)))
    repo = Path(__file__).resolve().parents[1]
    identity = inputs(args.manifest, repo)
    bind_work(args.work, identity)
    ids = [r["sample_id"] for r in identity["rows"]]
    (args.work / "ids.txt").write_text("".join(sid + "\n" for sid in ids))
    receipt = args.work / "CACHE_ARTIFACTS.json"
    if args.mode == "complete":
        current = artifacts(args.work, ids)
        temporary = receipt.with_suffix(f".tmp-{os.getpid()}")
        temporary.write_text(json.dumps(current, sort_keys=True) + "\n")
        temporary.replace(receipt)
    elif receipt.exists():
        try:
            unchanged = json.loads(receipt.read_text()) == artifacts(args.work, ids)
        except FileNotFoundError:
            unchanged = False
        if not unchanged:
            raise ValueError("completed cache files changed or disappeared; use a new WORK directory")


if __name__ == "__main__":
    main()
