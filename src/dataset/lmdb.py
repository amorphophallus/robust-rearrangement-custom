from __future__ import annotations

import json
import os
import struct
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from src.common.guidance import GRASP_AXES_LOWDIM_SHAPES
from src.dataset.base import EpisodeRef
from src.dataset.depth_stats import (
    DEPTH_CAMERA_KEYS,
    DEPTH_NORMALIZER_STATS_ATTR,
    LEGACY_DEPTH_NORMALIZER_STATS,
    deserialize_depth_moments,
    empty_depth_moments,
    finalize_depth_moments,
    merge_depth_moments,
    update_depth_moments,
)

try:
    import lmdb
except ImportError:  # pragma: no cover - exercised only when LMDB support is used.
    lmdb = None

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover - exercised only for compressed LMDB frames.
    zstd = None


NORMALIZER_STATS_ATTR = "normalizer_stats"
LMDB_FORMAT_VERSION = 2

META_KEY = b"__meta__"
EPISODE_INDEX_KEY = b"__episode_index__"
FRAME_PREFIX = b"__frame__/"
EPISODE_DATA_PREFIX = b"__episode_data__/"

IMAGE_KEYS = ("color_image1", "color_image2", "depth_image1", "depth_image2")
OPTIONAL_LOWDIM_DEFAULTS = {
    # v1 datasets predate sparse visual-anchor filtering and are dense by
    # definition, so every frame is a valid observation.
    "obs_valid": (np.dtype(np.bool_), (), True),
}
DEFAULT_FRAME_COMPRESSION = "zstd"
DEFAULT_FRAME_COMPRESSION_LEVEL = 1

_ZSTD_COMPRESSORS = {}
_ZSTD_DECOMPRESSOR = None


def require_lmdb():
    if lmdb is None:
        raise ImportError(
            "LMDB support requires the `lmdb` package. Install it with `pip install lmdb`."
        )
    return lmdb


def require_zstandard():
    if zstd is None:
        raise ImportError(
            "Zstd-compressed LMDB frames require the `zstandard` package. "
            "Install it with `pip install zstandard`."
        )
    return zstd


def dataset_tuple(path: Path) -> Tuple[str, str, str, str]:
    return path.with_name(path.stem).parts[-4:]


def _resolve_max_episodes(path: Path, max_episodes=None, max_ep_cnt=None):
    if max_ep_cnt is not None:
        f, s, r, o = dataset_tuple(path)
        return max_ep_cnt.get(f, {}).get(s, {}).get(r, {}).get(o, max_episodes)
    return max_episodes


def _coerce_scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return _coerce_scalar(value.tolist())
    if isinstance(value, list):
        if len(value) == 1:
            return _coerce_scalar(value[0])
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _coerce_optional_string(value) -> Optional[str]:
    if value is None:
        return None
    normalized = str(_coerce_scalar(value))
    return normalized if normalized.strip() else None


def _feature_min_max(array: np.ndarray):
    if array.ndim == 1:
        return np.min(array, axis=0), np.max(array, axis=0)
    return np.min(array, axis=0), np.max(array, axis=0)


def _deserialize_normalizer_stats(raw_stats) -> Dict[str, Dict[str, np.ndarray]]:
    if raw_stats is None:
        return {}

    return {
        key: {
            "min": np.asarray(value["min"], dtype=np.float32),
            "max": np.asarray(value["max"], dtype=np.float32),
        }
        for key, value in raw_stats.items()
    }


def _init_feature_stats(first_specs, stats_key_map: Dict[str, str]):
    local_stats = {}
    for stat_key, lmdb_key in stats_key_map.items():
        feature_shape = tuple(first_specs[lmdb_key]["shape"][1:])
        local_stats[stat_key] = {
            "min": np.full(feature_shape, np.inf, dtype=np.float64),
            "max": np.full(feature_shape, -np.inf, dtype=np.float64),
        }
    return local_stats


def _update_feature_stats(
    local_stats: Dict[str, Dict[str, np.ndarray]],
    stat_key: str,
    min_value: np.ndarray,
    max_value: np.ndarray,
):
    local_stats[stat_key]["min"] = np.minimum(local_stats[stat_key]["min"], min_value)
    local_stats[stat_key]["max"] = np.maximum(local_stats[stat_key]["max"], max_value)


def json_dumps_bytes(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def json_loads_bytes(value: bytes):
    return json.loads(value.decode("utf-8"))


def frame_key(frame_idx: int) -> bytes:
    return FRAME_PREFIX + f"{int(frame_idx):012d}".encode("ascii")


def episode_data_key(episode_idx: int) -> bytes:
    return EPISODE_DATA_PREFIX + f"{int(episode_idx):08d}".encode("ascii")


def build_frame_specs(example_arrays: Dict[str, np.ndarray]) -> Dict[str, dict]:
    specs = {}
    offset = 0
    ordered_keys = []

    for key in IMAGE_KEYS:
        if key not in example_arrays:
            continue
        array = np.ascontiguousarray(example_arrays[key])
        specs[key] = {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "offset": offset,
            "nbytes": int(array.nbytes),
        }
        ordered_keys.append(key)
        offset += int(array.nbytes)

    return {
        "ordered_keys": ordered_keys,
        "specs": specs,
        "total_nbytes": offset,
    }


def pack_frame(images: Dict[str, np.ndarray], frame_specs: Dict[str, dict]) -> bytes:
    parts = []
    for key in frame_specs["ordered_keys"]:
        array = np.ascontiguousarray(images[key])
        spec = frame_specs["specs"][key]
        if list(array.shape) != spec["shape"] or str(array.dtype) != spec["dtype"]:
            raise ValueError(
                f"Frame key {key} has shape/dtype {array.shape}/{array.dtype}, "
                f"expected {tuple(spec['shape'])}/{spec['dtype']}."
            )
        parts.append(array.tobytes(order="C"))
    payload = b"".join(parts)
    compression = frame_specs.get("compression")
    if compression is None:
        return payload

    codec = compression.get("codec") if isinstance(compression, dict) else compression
    if codec in {None, "none"}:
        return payload
    if codec != "zstd":
        raise ValueError(f"Unsupported LMDB frame compression codec: {codec!r}.")

    level = int(compression.get("level", 1)) if isinstance(compression, dict) else 1
    zstd_module = require_zstandard()
    compressor = _ZSTD_COMPRESSORS.get(level)
    if compressor is None:
        compressor = zstd_module.ZstdCompressor(
            level=level,
            write_checksum=True,
            write_content_size=True,
        )
        _ZSTD_COMPRESSORS[level] = compressor
    return compressor.compress(payload)


def unpack_frame(raw_value: bytes, frame_specs: Dict[str, dict], keys=None) -> Dict[str, np.ndarray]:
    compression = frame_specs.get("compression")
    codec = compression.get("codec") if isinstance(compression, dict) else compression
    if codec in {None, "none"}:
        payload_bytes = raw_value
    elif codec == "zstd":
        global _ZSTD_DECOMPRESSOR
        zstd_module = require_zstandard()
        if _ZSTD_DECOMPRESSOR is None:
            _ZSTD_DECOMPRESSOR = zstd_module.ZstdDecompressor()
        payload_bytes = _ZSTD_DECOMPRESSOR.decompress(
            raw_value,
            max_output_size=int(frame_specs["total_nbytes"]),
        )
    else:
        raise ValueError(f"Unsupported LMDB frame compression codec: {codec!r}.")

    expected_nbytes = int(frame_specs["total_nbytes"])
    if len(payload_bytes) != expected_nbytes:
        raise ValueError(
            "Corrupted LMDB frame payload: "
            f"decoded {len(payload_bytes)} bytes, expected {expected_nbytes}."
        )

    payload = memoryview(payload_bytes)
    specs = frame_specs["specs"]
    requested_keys = frame_specs["ordered_keys"] if keys is None else keys
    arrays = {}
    for key in requested_keys:
        spec = specs[key]
        start = int(spec["offset"])
        end = start + int(spec["nbytes"])
        arrays[key] = (
            np.frombuffer(payload[start:end], dtype=np.dtype(spec["dtype"]))
            .reshape(tuple(spec["shape"]))
            .copy()
        )
    return arrays


def pack_named_arrays(named_arrays: Dict[str, np.ndarray]) -> bytes:
    payload_parts = []
    header = {"specs": {}}
    offset = 0

    for key, array in named_arrays.items():
        array = np.ascontiguousarray(array)
        nbytes = int(array.nbytes)
        header["specs"][key] = {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "offset": offset,
            "nbytes": nbytes,
        }
        payload_parts.append(array.tobytes(order="C"))
        offset += nbytes

    header_bytes = json_dumps_bytes(header)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)


def unpack_named_arrays(raw_value: bytes) -> Dict[str, np.ndarray]:
    if len(raw_value) < 8:
        raise ValueError("Corrupted LMDB array payload: missing header length.")

    header_len = struct.unpack("<Q", raw_value[:8])[0]
    header_start = 8
    header_end = header_start + header_len
    header = json_loads_bytes(raw_value[header_start:header_end])
    payload = memoryview(raw_value)[header_end:]

    arrays = {}
    for key, spec in header["specs"].items():
        start = int(spec["offset"])
        end = start + int(spec["nbytes"])
        arrays[key] = (
            np.frombuffer(payload[start:end], dtype=np.dtype(spec["dtype"]))
            .reshape(tuple(spec["shape"]))
            .copy()
        )
    return arrays


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{name} must be a boolean value, got {raw_value!r}. "
        "Use one of: 1/0, true/false, yes/no, on/off."
    )


def _lmdb_subdir(path: Path, readonly: bool) -> bool:
    if path.exists():
        return path.is_dir()

    if readonly:
        return path.suffix == ".lmdb"

    return path.suffix == ".lmdb" or path.suffix == ""


def open_lmdb_env(path: Union[str, Path], readonly: bool = True):
    lmdb_module = require_lmdb()
    path = Path(path)
    subdir = _lmdb_subdir(path, readonly=readonly)
    if not readonly:
        path.mkdir(parents=True, exist_ok=True)

    # Training only reads finalized datasets. Disabling reader locks for read-only
    # opens avoids LMDB reader-table failures on shared/NAS filesystems and under
    # many DDP ranks. Writers still use locks.
    lock = True
    if readonly:
        lock = _env_bool("ROBUST_REARRANGEMENT_LMDB_READ_LOCK", False)

    return lmdb_module.open(
        str(path),
        subdir=subdir,
        readonly=readonly,
        create=not readonly,
        lock=lock,
        readahead=not readonly,
        meminit=not readonly,
        map_size=1 << 40,
        max_readers=2048,
        max_spare_txns=0,
    )


def read_lmdb_meta(path: Union[str, Path]) -> dict:
    env = open_lmdb_env(path, readonly=True)
    try:
        with env.begin(write=False) as txn:
            raw_meta = txn.get(META_KEY)
            if raw_meta is None:
                raise ValueError(f"Missing LMDB metadata in {path}.")
            return json_loads_bytes(raw_meta)
    finally:
        env.close()


def read_lmdb_episode_index(path: Union[str, Path]) -> List[dict]:
    env = open_lmdb_env(path, readonly=True)
    try:
        with env.begin(write=False) as txn:
            raw_index = txn.get(EPISODE_INDEX_KEY)
            if raw_index is None:
                raise ValueError(f"Missing episode index in {path}.")
            return json_loads_bytes(raw_index)
    finally:
        env.close()


def read_lmdb_attrs(path: Union[str, Path]) -> dict:
    return read_lmdb_meta(path)["attrs"]


def _metadata_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        try:
            return bool(np.isclose(float(actual), expected, atol=1e-6, rtol=0.0))
        except (TypeError, ValueError):
            return False
    return actual == expected


def validate_lmdb_metadata_contract(
    paths: Union[Sequence[Path], Path],
    *,
    required_attrs: Optional[Mapping[str, Any]] = None,
    required_attrs_by_domain: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, dict]:
    """Reject training inputs whose recorded provenance/config does not match."""

    if isinstance(paths, (str, Path)):
        paths = [paths]
    else:
        paths = list(paths)
    required_attrs = dict(required_attrs or {})
    required_attrs_by_domain = dict(required_attrs_by_domain or {})
    summaries = {}
    for raw_path in paths:
        path = Path(raw_path)
        meta = read_lmdb_meta(path)
        attrs = meta.get("attrs")
        if not isinstance(attrs, dict):
            raise ValueError(f"LMDB dataset {path} has no attrs metadata mapping.")
        domain = str(attrs.get("domain", ""))
        expectations = dict(required_attrs)
        expectations.update(dict(required_attrs_by_domain.get(domain, {}) or {}))
        mismatches = []
        for key, expected in expectations.items():
            actual = attrs.get(key)
            if not _metadata_value_matches(actual, expected):
                mismatches.append(f"{key}: expected {expected!r}, got {actual!r}")
        if mismatches:
            raise ValueError(
                f"LMDB metadata contract failed for {path}: " + "; ".join(mismatches)
            )
        summaries[str(path)] = {"domain": domain, "checked": expectations}
    return summaries


def validate_gp_skill_gripper_vector_source(
    paths: Union[Sequence[Path], Path]
) -> None:
    """Fail closed unless every input is the scripted, uncolored GP-skill LMDB."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for raw_path in paths:
        path = Path(raw_path)
        attrs = read_lmdb_attrs(path)
        provenance = attrs.get("provenance")
        actual = {
            "provenance.condition": (
                provenance.get("condition") if isinstance(provenance, dict) else None
            ),
            "annotation_source": attrs.get("annotation_source"),
            "image_annotation_mode": attrs.get("image_annotation_mode"),
        }
        expected = {
            "provenance.condition": "rgbd-gp-skill",
            "annotation_source": "scripted",
            "image_annotation_mode": "guidance-point",
        }
        mismatches = [
            f"{key}: expected {value!r}, got {actual[key]!r}"
            for key, value in expected.items()
            if actual[key] != value
        ]
        if mismatches:
            raise ValueError(
                f"gripper_action_vector GP-skill contract failed for {path}: "
                + "; ".join(mismatches)
            )


def validate_online_guidance_lmdb_datasets(
    paths: Union[Sequence[Path], Path],
    *,
    guidance_point_key: str = "guidance_point_2d",
    require_skill: bool = False,
    require_grasp_axes: bool = False,
) -> Dict[str, dict]:
    """Verify LMDBs are unannotated raw datasets with online guidance metadata."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    else:
        paths = list(paths)

    summaries = {}
    for raw_path in paths:
        path = Path(raw_path)
        meta = read_lmdb_meta(path)
        attrs = meta.get("attrs")
        if not isinstance(attrs, dict):
            raise ValueError(f"LMDB dataset {path} has no attrs metadata mapping.")
        image_annotation_mode = attrs.get("image_annotation_mode")
        if image_annotation_mode not in (None, "none"):
            raise ValueError(
                "Online guidance point annotation requires raw unannotated LMDB "
                f"datasets (image_annotation_mode='none'), but {path} has "
                f"image_annotation_mode={image_annotation_mode!r}."
            )

        lowdim_specs = meta.get("lowdim_specs") or {}
        if guidance_point_key not in lowdim_specs:
            raise ValueError(
                "Online guidance point annotation requires "
                f"{guidance_point_key!r} in LMDB lowdim_specs, but {path} "
                "does not contain it."
            )
        if require_skill and "skill" not in lowdim_specs:
            raise ValueError(
                "Colored online guidance point annotation requires 'skill' in "
                f"LMDB lowdim_specs, but {path} does not contain it."
            )

        if require_grasp_axes:
            for key, shape in GRASP_AXES_LOWDIM_SHAPES.items():
                stored_shape = tuple(lowdim_specs.get(key, {}).get("shape", ()))
                if stored_shape[1:] != shape:
                    raise ValueError(
                        f"Online grasp axes require {key} with per-frame shape "
                        f"{shape} in {path}; stored shape is {stored_shape}."
                    )

        summaries[str(path)] = {
            "image_annotation_mode": image_annotation_mode,
            "guidance_point_key": guidance_point_key,
            "require_skill": bool(require_skill),
        }
    return summaries

class LMDBImageStore:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.meta = read_lmdb_meta(self.path)
        self.frame_specs = self.meta["frame_specs"]
        self._env = None
        self._pid = None

    def _ensure_env(self):
        current_pid = os.getpid()
        if self._env is None or self._pid != current_pid:
            if self._env is not None:
                self._env.close()
            self._env = open_lmdb_env(self.path, readonly=True)
            self._pid = current_pid
        return self._env

    def get_frames(self, frame_indices, keys) -> Dict[str, np.ndarray]:
        frame_indices = [int(idx) for idx in frame_indices]
        if not frame_indices:
            specs = self.frame_specs["specs"]
            return {
                key: np.empty((0,) + tuple(specs[key]["shape"]), dtype=np.dtype(specs[key]["dtype"]))
                for key in keys
            }

        env = self._ensure_env()
        outputs = {key: [] for key in keys}
        with env.begin(write=False) as txn:
            for frame_idx in frame_indices:
                raw_value = txn.get(frame_key(frame_idx))
                if raw_value is None:
                    raise KeyError(
                        f"Missing frame {frame_idx} in LMDB dataset {self.path}."
                    )
                decoded = unpack_frame(raw_value, self.frame_specs, keys=keys)
                for key in keys:
                    outputs[key].append(decoded[key])

        return {key: np.stack(values, axis=0) for key, values in outputs.items()}

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
            self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_env"] = None
        state["_pid"] = None
        return state


def build_episode_manifest(
    lmdb_paths: Union[List[Path], Path],
    max_episodes=None,
    max_ep_cnt=None,
) -> List[EpisodeRef]:
    if not isinstance(lmdb_paths, list):
        lmdb_paths = [lmdb_paths]

    manifest: List[EpisodeRef] = []
    for path_idx, path in enumerate(lmdb_paths):
        meta = read_lmdb_meta(path)
        episode_index = read_lmdb_episode_index(path)
        max_ep = _resolve_max_episodes(path, max_episodes=max_episodes, max_ep_cnt=max_ep_cnt)
        if max_ep is not None:
            episode_index = episode_index[:max_ep]

        domain = str(meta["attrs"]["domain"])
        for episode_idx, episode_meta in enumerate(episode_index):
            manifest.append(
                EpisodeRef(
                    path_idx=path_idx,
                    episode_idx=episode_idx,
                    frame_start=int(episode_meta["frame_start"]),
                    frame_end=int(episode_meta["frame_end"]),
                    frame_count=int(episode_meta["frame_end"]) - int(episode_meta["frame_start"]),
                    task=str(_coerce_scalar(episode_meta["task"])),
                    success=int(_coerce_scalar(episode_meta["success"])),
                    domain=domain,
                    source=_coerce_optional_string(episode_meta.get("env")),
                )
            )

    return manifest


def _init_combined_data(first_meta, total_frames: int, total_episodes: int, keys):
    lowdim_specs = first_meta["lowdim_specs"]
    frame_specs = first_meta["frame_specs"]["specs"]
    combined_data = {
        "episode_ends": np.zeros(total_episodes, dtype=np.int64),
        "task": [],
        "env": [],
        "success": np.zeros(total_episodes, dtype=np.uint8),
        "domain": np.zeros(total_episodes, dtype=np.uint8),
        "zarr_idx": np.zeros(total_frames, dtype=np.int64),
        "within_zarr_idx": np.zeros(total_frames, dtype=np.int64),
        "failure_idx": np.full(total_episodes, -1, dtype=np.int64),
    }

    for key in keys:
        if key in lowdim_specs:
            spec = lowdim_specs[key]
        elif key in frame_specs:
            spec = frame_specs[key]
        elif key in OPTIONAL_LOWDIM_DEFAULTS:
            dtype, feature_shape, _ = OPTIONAL_LOWDIM_DEFAULTS[key]
            combined_data[key] = np.zeros(
                (total_frames,) + tuple(feature_shape), dtype=dtype
            )
            continue
        else:
            raise KeyError(f"Unknown LMDB key {key}.")

        combined_data[key] = np.zeros(
            (total_frames,) + tuple(spec["shape"][1:]),
            dtype=np.dtype(spec["dtype"]),
        )

    return combined_data


def _load_episode_arrays(
    txn,
    episode_idx: int,
    requested_keys,
) -> Dict[str, np.ndarray]:
    raw_value = txn.get(episode_data_key(episode_idx))
    if raw_value is None:
        raise KeyError(f"Missing episode data for episode {episode_idx}.")

    arrays = unpack_named_arrays(raw_value)
    return {key: arrays[key] for key in requested_keys}


def _load_frame_arrays(
    txn,
    frame_start: int,
    frame_end: int,
    frame_specs: Dict[str, dict],
    requested_keys,
) -> Dict[str, np.ndarray]:
    outputs = {key: [] for key in requested_keys}
    for frame_idx in range(frame_start, frame_end):
        raw_value = txn.get(frame_key(frame_idx))
        if raw_value is None:
            raise KeyError(f"Missing frame {frame_idx}.")
        decoded = unpack_frame(raw_value, frame_specs, keys=requested_keys)
        for key in requested_keys:
            outputs[key].append(decoded[key])
    return {key: np.stack(values, axis=0) for key, values in outputs.items()}


def combine_lmdb_episode_subset(
    lmdb_paths: Union[List[Path], Path],
    episode_refs: List[EpisodeRef],
    keys,
    progress_desc: Optional[str] = None,
    progress_position: int = 0,
    progress_disable: bool = False,
) -> Tuple[dict, dict]:
    if not isinstance(lmdb_paths, list):
        lmdb_paths = [lmdb_paths]
    if len(lmdb_paths) == 0:
        raise ValueError("combine_lmdb_episode_subset requires at least one LMDB path.")

    meta_by_path = {idx: read_lmdb_meta(path) for idx, path in enumerate(lmdb_paths)}
    episode_index_by_path = {
        idx: read_lmdb_episode_index(path) for idx, path in enumerate(lmdb_paths)
    }

    total_frames = sum(ref.frame_count for ref in episode_refs)
    total_episodes = len(episode_refs)
    first_meta = meta_by_path[0]
    combined_data = _init_combined_data(first_meta, total_frames, total_episodes, keys)
    metadata = {}
    per_path_episode_counts = defaultdict(int)
    per_path_frame_counts = defaultdict(int)
    domain_idx = dict(sim=0, real=1)

    requested_lowdim_keys = [
        key
        for key in keys
        if key in first_meta["lowdim_specs"] or key in OPTIONAL_LOWDIM_DEFAULTS
    ]
    requested_image_keys = [
        key for key in keys if key in first_meta["frame_specs"]["specs"]
    ]

    env_cache = {}
    frame_cursor = 0

    episode_iterator = tqdm(
        episode_refs,
        desc=progress_desc or "Loading LMDB episodes",
        position=progress_position,
        leave=False,
        disable=progress_disable,
        unit="episode",
    )
    for episode_cursor, ref in enumerate(episode_iterator):
        env = env_cache.get(ref.path_idx)
        if env is None:
            env = open_lmdb_env(lmdb_paths[ref.path_idx], readonly=True)
            env_cache[ref.path_idx] = env

        meta = meta_by_path[ref.path_idx]
        episode_meta = episode_index_by_path[ref.path_idx][ref.episode_idx]
        frame_start = ref.frame_start
        frame_end = ref.frame_end
        frame_count = ref.frame_count

        combined_data["episode_ends"][episode_cursor] = frame_cursor + frame_count
        combined_data["task"].append(ref.task)
        combined_data["env"].append(ref.source)
        combined_data["success"][episode_cursor] = ref.success
        combined_data["domain"][episode_cursor] = domain_idx[ref.domain]
        combined_data["zarr_idx"][frame_cursor : frame_cursor + frame_count] = ref.path_idx
        combined_data["within_zarr_idx"][frame_cursor : frame_cursor + frame_count] = np.arange(
            frame_start, frame_end
        )

        metadata_key = str(dataset_tuple(lmdb_paths[ref.path_idx]))
        per_path_episode_counts[metadata_key] += 1
        per_path_frame_counts[metadata_key] += frame_count
        metadata[metadata_key] = {
            "n_episodes_used": per_path_episode_counts[metadata_key],
            "n_frames_used": per_path_frame_counts[metadata_key],
            "attrs": meta["attrs"],
        }

        with env.begin(write=False) as txn:
            if requested_lowdim_keys:
                available_keys = [
                    key for key in requested_lowdim_keys if key in meta["lowdim_specs"]
                ]
                episode_arrays = _load_episode_arrays(
                    txn, ref.episode_idx, available_keys
                )
                for key in requested_lowdim_keys:
                    if key in episode_arrays:
                        continue
                    if key not in OPTIONAL_LOWDIM_DEFAULTS:
                        raise KeyError(
                            f"LMDB dataset {lmdb_paths[ref.path_idx]} is missing {key}."
                        )
                    dtype, feature_shape, default_value = OPTIONAL_LOWDIM_DEFAULTS[key]
                    episode_arrays[key] = np.full(
                        (frame_count,) + tuple(feature_shape),
                        default_value,
                        dtype=dtype,
                    )
                for key, value in episode_arrays.items():
                    if value.shape[0] != frame_count:
                        raise ValueError(
                            f"Episode {ref.episode_idx} key {key} has {value.shape[0]} "
                            f"frames, expected {frame_count}."
                        )
                    combined_data[key][frame_cursor : frame_cursor + frame_count] = value

            if requested_image_keys:
                frame_arrays = _load_frame_arrays(
                    txn,
                    frame_start,
                    frame_end,
                    meta["frame_specs"],
                    requested_image_keys,
                )
                for key, value in frame_arrays.items():
                    combined_data[key][frame_cursor : frame_cursor + frame_count] = value

        failure_idx = episode_meta.get("failure_idx")
        if failure_idx is not None:
            combined_data["failure_idx"][episode_cursor] = int(failure_idx)

        frame_cursor += frame_count

    for env in env_cache.values():
        env.close()

    return combined_data, metadata


def combine_lmdb_datasets(
    lmdb_paths: Union[List[Path], Path],
    keys,
    max_episodes=None,
    max_ep_cnt=None,
) -> Tuple[dict, dict]:
    manifest = build_episode_manifest(
        lmdb_paths,
        max_episodes=max_episodes,
        max_ep_cnt=max_ep_cnt,
    )
    return combine_lmdb_episode_subset(lmdb_paths, manifest, keys)


def _can_use_precomputed_stats(meta, episode_refs: List[EpisodeRef], stats_key_map):
    if len(episode_refs) == 0:
        return {}

    raw_stats = meta["attrs"].get(NORMALIZER_STATS_ATTR)
    if raw_stats is None:
        return None

    total_episodes = int(meta["attrs"]["n_episodes"])
    episode_indices = sorted(ref.episode_idx for ref in episode_refs)
    if len(episode_indices) != total_episodes:
        return None
    if episode_indices != list(range(total_episodes)):
        return None

    stored_stats = _deserialize_normalizer_stats(raw_stats)
    required_keys = set(stats_key_map.values())
    if not required_keys.issubset(stored_stats.keys()):
        return None
    return stored_stats


def compute_global_minmax_stats(
    lmdb_paths: Union[List[Path], Path],
    episode_refs: List[EpisodeRef],
    stats_key_map: Dict[str, str],
    device: Union[torch.device, None] = None,
    progress_desc: Optional[str] = None,
    progress_position: int = 0,
    progress_disable: bool = False,
) -> Dict[str, Dict[str, torch.Tensor]]:
    if not isinstance(lmdb_paths, list):
        lmdb_paths = [lmdb_paths]
    if len(lmdb_paths) == 0:
        raise ValueError("compute_global_minmax_stats requires at least one LMDB path.")

    first_meta = read_lmdb_meta(lmdb_paths[0])
    local_stats = _init_feature_stats(first_meta["lowdim_specs"], stats_key_map)

    refs_by_path = defaultdict(list)
    for ref in episode_refs:
        refs_by_path[ref.path_idx].append(ref)

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    path_iterator = tqdm(
        sorted(refs_by_path.items()),
        desc=progress_desc or f"[Rank {rank}] LMDB min/max",
        position=progress_position,
        leave=False,
        disable=progress_disable,
        unit="path",
    )

    for path_idx, path_refs in path_iterator:
        path = lmdb_paths[path_idx]
        meta = read_lmdb_meta(path)

        precomputed_stats = _can_use_precomputed_stats(meta, path_refs, stats_key_map)
        if precomputed_stats is not None:
            for stat_key, lmdb_key in stats_key_map.items():
                stored_key_stats = precomputed_stats[lmdb_key]
                _update_feature_stats(
                    local_stats,
                    stat_key,
                    stored_key_stats["min"],
                    stored_key_stats["max"],
                )
            continue

        env = open_lmdb_env(path, readonly=True)
        try:
            with env.begin(write=False) as txn:
                for ref in path_refs:
                    requested_keys = list(dict.fromkeys(stats_key_map.values()))
                    has_obs_valid = "obs_valid" in meta["lowdim_specs"]
                    if has_obs_valid:
                        requested_keys.append("obs_valid")
                    episode_arrays = _load_episode_arrays(
                        txn,
                        ref.episode_idx,
                        requested_keys,
                    )
                    obs_valid = (
                        np.asarray(episode_arrays["obs_valid"], dtype=np.bool_)
                        if has_obs_valid
                        else None
                    )
                    for stat_key, lmdb_key in stats_key_map.items():
                        values = episode_arrays[lmdb_key]
                        if obs_valid is not None and lmdb_key in {
                            "robot_state",
                            "skill",
                            "parts_poses",
                        }:
                            values = values[obs_valid]
                        local_min, local_max = _feature_min_max(values)
                        _update_feature_stats(local_stats, stat_key, local_min, local_max)
        finally:
            env.close()

    reduced_stats: Dict[str, Dict[str, torch.Tensor]] = {}
    for stat_key, key_stats in local_stats.items():
        min_tensor = torch.as_tensor(key_stats["min"], dtype=torch.float64, device=device)
        max_tensor = torch.as_tensor(key_stats["max"], dtype=torch.float64, device=device)

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(min_tensor, op=dist.ReduceOp.MIN)
            dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)

        reduced_stats[stat_key] = {
            "min": min_tensor.cpu().to(dtype=torch.float32),
            "max": max_tensor.cpu().to(dtype=torch.float32),
        }

    return reduced_stats


def _is_complete_path_selection(meta, episode_refs: List[EpisodeRef]) -> bool:
    total_episodes = int(meta["attrs"]["n_episodes"])
    episode_indices = sorted(ref.episode_idx for ref in episode_refs)
    return (
        len(episode_indices) == total_episodes
        and episode_indices == list(range(total_episodes))
    )


def compute_global_depth_stats(
    lmdb_paths: Union[List[Path], Path],
    episode_refs: Optional[List[EpisodeRef]] = None,
    progress_desc: Optional[str] = None,
    progress_position: int = 0,
    progress_disable: bool = False,
) -> Dict[str, Dict[str, float | int]]:
    """Return exact population depth statistics for the selected episodes.

    Full LMDB shards are merged from conversion-time metadata.  A selected
    episode subset is scanned so that excluded episodes do not leak into its
    normalizer. Legacy single-source FurnitureBench datasets may fall back to
    the fixed constants used before dataset-backed normalization was introduced.
    """

    if not isinstance(lmdb_paths, list):
        lmdb_paths = [lmdb_paths]
    if len(lmdb_paths) == 0:
        raise ValueError("compute_global_depth_stats requires at least one LMDB path.")

    if episode_refs is None:
        episode_refs = build_episode_manifest(lmdb_paths)

    refs_by_path = defaultdict(list)
    for ref in episode_refs:
        refs_by_path[ref.path_idx].append(ref)

    meta_by_path = {}
    missing_stats_paths = []
    for path_idx, _ in sorted(refs_by_path.items()):
        path = lmdb_paths[path_idx]
        meta = read_lmdb_meta(path)
        meta_by_path[path_idx] = meta
        if meta["attrs"].get(DEPTH_NORMALIZER_STATS_ATTR) is None:
            missing_stats_paths.append(path)

    if missing_stats_paths:
        known_sources = {
            source
            for ref in episode_refs
            if (source := _coerce_optional_string(ref.source)) is not None
        }
        if known_sources.issubset({"FurnitureBench"}):
            warnings.warn(
                "RGBD LMDB depth statistics are missing for a legacy "
                "FurnitureBench or source-unspecified dataset; falling back to "
                "the fixed depth normalization constants used by the old pipeline. "
                f"Rebuild these LMDB datasets to use dataset-backed statistics: "
                f"{[str(path) for path in missing_stats_paths]}",
                RuntimeWarning,
                stacklevel=2,
            )
            return {
                camera_name: dict(camera_stats)
                for camera_name, camera_stats in LEGACY_DEPTH_NORMALIZER_STATS.items()
            }

        raise ValueError(
            "LMDB depth statistics are missing, and legacy fixed normalization is "
            "only valid for a single FurnitureBench or source-unspecified dataset. "
            f"Selected sources={sorted(known_sources)}; rebuild these LMDB datasets "
            f"with process_pickles_to_lmdb.py: "
            f"{[str(path) for path in missing_stats_paths]}"
        )

    combined_moments = empty_depth_moments()
    path_iterator = tqdm(
        sorted(refs_by_path.items()),
        desc=progress_desc or "LMDB depth stats",
        position=progress_position,
        leave=False,
        disable=progress_disable,
        unit="path",
    )

    for path_idx, path_refs in path_iterator:
        path = lmdb_paths[path_idx]
        meta = meta_by_path[path_idx]
        raw_stats = meta["attrs"].get(DEPTH_NORMALIZER_STATS_ATTR)

        # Deserializing up front also validates the metadata schema for subset
        # scans, even though the subset moments must be recomputed.
        stored_moments = deserialize_depth_moments(raw_stats)
        if _is_complete_path_selection(meta, path_refs):
            merge_depth_moments(combined_moments, stored_moments)
            continue

        depth_keys = list(DEPTH_CAMERA_KEYS.values())
        frame_specs = meta["frame_specs"]
        missing_keys = set(depth_keys) - set(frame_specs["specs"])
        if missing_keys:
            raise ValueError(
                f"LMDB dataset {path} is missing depth frame keys "
                f"{sorted(missing_keys)}."
            )

        env = open_lmdb_env(path, readonly=True)
        try:
            with env.begin(write=False) as txn:
                for ref in path_refs:
                    for frame_idx in range(ref.frame_start, ref.frame_end):
                        raw_frame = txn.get(frame_key(frame_idx))
                        if raw_frame is None:
                            raise KeyError(f"{path}: missing frame {frame_idx}.")
                        decoded = unpack_frame(raw_frame, frame_specs, keys=depth_keys)
                        for camera_name, depth_key in DEPTH_CAMERA_KEYS.items():
                            update_depth_moments(
                                combined_moments,
                                camera_name,
                                decoded[depth_key],
                            )
        finally:
            env.close()

    return finalize_depth_moments(combined_moments)
