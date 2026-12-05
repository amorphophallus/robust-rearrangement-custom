#!/usr/bin/env python3
"""Reconstruct exact annotated joint-training LMDBs from a clean base LMDB.

The sparse sidecar contains only audited front-RGB pixel deltas.  This tool
refuses a base or sidecar hash mismatch, leaves raw RGB-D/low-dimensional
payloads untouched, and writes outputs atomically with a reconstruction
receipt.  It is intended for the published joint-training release only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import zstandard as zstd

from src.dataset.lmdb import (EPISODE_INDEX_KEY, META_KEY, episode_data_key,
                              frame_key, json_dumps_bytes, json_loads_bytes,
                              open_lmdb_env, pack_frame, unpack_frame)

MAGIC = b"RRSPv1\0\0"
HEADER = struct.Struct("<8sQH")
COUNT = struct.Struct("<H")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-lmdb", type=Path, required=True)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    parser.add_argument("--source", required=True,
                        choices=("furniturebench", "maniskill", "automate"))
    parser.add_argument("--variants", nargs="+", metavar="VARIANT",
                        help="Subset to build (default: all sidecar variants)")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New directory containing all derived *.lmdb outputs")
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_exact(stream, size: int) -> bytes:
    chunks, remaining = [], size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("sparse sidecar ended early")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.sidecar_dir / "manifest.json").read_text())
    if manifest.get("schema") != "rr-sparse-image-annotation-sidecar-v1":
        raise ValueError("unsupported sidecar schema")
    source = manifest["sources"][args.source]
    if args.output_root.exists():
        raise FileExistsError(f"refusing existing output root: {args.output_root}")
    actual_base_sha = sha256_file(args.base_lmdb / "data.mdb")
    if actual_base_sha != source["base"]["data_mdb_sha256"]:
        raise ValueError(f"base LMDB SHA mismatch: {actual_base_sha}")
    patch_path = args.sidecar_dir / source["patch_file"]
    if sha256_file(patch_path) != source["patch_sha256"]:
        raise ValueError("sparse sidecar SHA mismatch")

    incoming = args.output_root.with_name(args.output_root.name + ".incoming")
    if incoming.exists():
        raise FileExistsError(f"refusing stale incoming output root: {incoming}")
    incoming.mkdir(parents=True)
    base_env, outputs = open_lmdb_env(args.base_lmdb, readonly=True), {}
    try:
        base_txn = base_env.begin(write=False)
        base_meta = json_loads_bytes(base_txn.get(META_KEY))
        raw_index = base_txn.get(EPISODE_INDEX_KEY)
        if raw_index is None:
            raise KeyError("base episode index is missing")
        base_attrs = base_meta["attrs"]
        base_provenance = base_attrs.get("provenance")
        if not isinstance(base_provenance, dict):
            base_provenance = {}
        annotation_source = (
            base_attrs.get("annotation_source")
            or base_provenance.get("annotation_source")
        )
        if annotation_source != "scripted":
            raise ValueError("base LMDB annotation_source must be scripted")
        if base_attrs.get("image_annotation_mode") != "none":
            raise ValueError("base LMDB must be the clean image-annotation variant")
        if base_attrs.get("source_image_annotation_mode", "none") != "none":
            raise ValueError("base LMDB source images must be unannotated")
        n_frames = int(base_meta["attrs"]["n_timesteps"])
        n_episodes = int(base_meta["attrs"]["n_episodes"])
        if (n_frames, n_episodes) != (source["n_frames"], source["n_episodes"]):
            raise ValueError("base counts do not match sidecar")
        all_variants = manifest["variant_order"]
        variants = args.variants or all_variants
        unknown = sorted(set(variants) - set(all_variants))
        if unknown:
            raise ValueError(f"unknown sidecar variants: {unknown}")
        if len(set(variants)) != len(variants):
            raise ValueError("--variants must not contain duplicates")
        missing_variants = sorted(set(variants) - set(source["variants"]))
        if missing_variants:
            raise ValueError(f"sidecar source is missing variants: {missing_variants}")
        for variant in variants:
            env = open_lmdb_env(incoming / f"{variant}.lmdb", readonly=False)
            env.set_mapsize(1 << 40)
            outputs[variant] = env
            with env.begin(write=True) as txn:
                for episode_idx in range(n_episodes):
                    payload = base_txn.get(episode_data_key(episode_idx))
                    if payload is None:
                        raise KeyError(f"missing base episode {episode_idx}")
                    txn.put(episode_data_key(episode_idx), payload)

        with patch_path.open("rb") as raw_stream:
            stream = zstd.ZstdDecompressor().stream_reader(raw_stream)
            try:
                magic, patch_frames, patch_variants = HEADER.unpack(read_exact(stream, HEADER.size))
                if magic != MAGIC or patch_frames != n_frames or patch_variants != len(all_variants):
                    raise ValueError("sparse sidecar header mismatch")
                batch, batch_start = {v: [] for v in variants}, 0
                for frame_idx in range(n_frames):
                    base_frame = unpack_frame(base_txn.get(frame_key(frame_idx)), base_meta["frame_specs"])
                    base_rgb = base_frame["color_image2"]
                    for variant in all_variants:
                        count = COUNT.unpack(read_exact(stream, COUNT.size))[0]
                        indices = np.frombuffer(read_exact(stream, count * 2), dtype="<u2").astype(np.int64, copy=False)
                        colors = np.frombuffer(read_exact(stream, count * 3), dtype=np.uint8).reshape(count, 3)
                        if variant not in outputs:
                            continue
                        target = dict(base_frame)
                        rgb = base_rgb.copy().reshape(-1, 3)
                        if count and int(indices.max()) >= len(rgb):
                            raise ValueError(
                                f"sidecar pixel index out of bounds at frame {frame_idx}: "
                                f"{int(indices.max())} >= {len(rgb)}"
                            )
                        rgb[indices] = colors
                        target["color_image2"] = rgb.reshape(base_rgb.shape)
                        batch[variant].append(pack_frame(target, base_meta["frame_specs"]))
                    if len(batch[variants[0]]) == 100 or frame_idx + 1 == n_frames:
                        for variant, env in outputs.items():
                            with env.begin(write=True) as txn:
                                for offset, payload in enumerate(batch[variant]):
                                    txn.put(frame_key(batch_start + offset), payload)
                            batch[variant].clear()
                        batch_start = frame_idx + 1
                    if (frame_idx + 1) % 1000 == 0 or frame_idx + 1 == n_frames:
                        print(f"frames={frame_idx + 1}/{n_frames}", flush=True)
                if stream.read(1):
                    raise ValueError("sparse sidecar has trailing decoded bytes")
            finally:
                stream.close()

        receipt = {"schema": "rr-sidecar-reconstruction-receipt-v1", "source": args.source,
                   "base_lmdb": str(args.base_lmdb.resolve()), "base_data_mdb_sha256": actual_base_sha,
                   "patch_sha256": source["patch_sha256"], "n_frames": n_frames,
                   "n_episodes": n_episodes, "outputs": {}}
        for variant, env in outputs.items():
            meta = copy.deepcopy(base_meta)
            attrs = meta["attrs"]
            timestamp = datetime.now().astimezone().isoformat()
            attrs.update({"image_annotation_mode": source["variants"][variant]["image_annotation_mode"],
                          "source_image_annotation_mode": "none", "suffix": variant,
                          "output_suffix": "derived-from-rgbd-skill-sidecar-v1",
                          "shard_path": str((args.output_root / f"{variant}.lmdb").resolve()),
                          "time_created": timestamp,
                          "time_finished": timestamp,
                          "provenance": {"derivation": "rgbd-skill plus rr-sparse-image-annotation-sidecar-v1",
                                         "base_data_mdb_sha256": actual_base_sha,
                                         "patch_sha256": source["patch_sha256"],
                                         "original_variant_data_mdb_sha256": source["variants"][variant]["original_data_mdb_sha256"],
                                         "annotation_source": "scripted"}})
            with env.begin(write=True) as txn:
                txn.put(META_KEY, json_dumps_bytes(meta)); txn.put(EPISODE_INDEX_KEY, raw_index)
            env.sync(); env.close()
            path = incoming / f"{variant}.lmdb" / "data.mdb"
            receipt["outputs"][variant] = {"bytes": path.stat().st_size, "sha256": sha256_file(path),
                "semantic_target_original_sha256": source["variants"][variant]["original_data_mdb_sha256"]}
        outputs.clear()
        (incoming / "reconstruction_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        incoming.replace(args.output_root)
        print(f"complete output={args.output_root}", flush=True)
    finally:
        for env in outputs.values(): env.close()
        base_env.close()


if __name__ == "__main__":
    main()
