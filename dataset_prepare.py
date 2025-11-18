#!/usr/bin/env python3
"""Build Milan/Trentino tensor caches exactly like the legacy pipeline."""
from __future__ import annotations

import argparse
import glob
import logging
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib.pyplot as plt
from matplotlib import animation


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("dataset_prepare")


def interpolate_tensors_timewise(tensors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    filled: Dict[str, np.ndarray] = {}
    for name, arr in tensors.items():
        if not isinstance(arr, np.ndarray) or arr.ndim != 3:
            raise ValueError(f"tensors['{name}'] must be a numpy array with shape (T, H, W)")
        T, H, W = arr.shape
        work = np.asarray(arr, dtype=np.float32).copy()
        work[(work == 0.0) | ~np.isfinite(work)] = np.nan
        flat = work.reshape(T, -1)
        t_idx = np.arange(T, dtype=np.float32)
        for j in range(flat.shape[1]):
            col = flat[:, j]
            valid = ~np.isnan(col)
            if not valid.any() or valid.all():
                continue
            interp_vals = np.interp(t_idx[~valid], t_idx[valid], col[valid])
            flat[:, j][~valid] = interp_vals
        filled[name] = np.nan_to_num(flat, nan=0.0).reshape(T, H, W).astype(np.float32)
    return filled


class MilanDataProcessor:
    """Verbatim adaptation of the original cache builder."""

    cols = [
        "square_id",
        "time_ms",
        "country_code",
        "sms_in",
        "sms_out",
        "call_in",
        "call_out",
        "internet",
    ]
    numeric_cols = cols[3:]

    def __init__(self, data_dir: Path, output_path: Path | None = None):
        self.data_dir = data_dir.resolve()
        self.dataset_code, self.grid_rows, self.grid_cols = self._detect_dataset()
        self.file_pattern = (
            "sms-call-internet-mi-2013-1[12]-*.txt"
            if self.dataset_code == "mi"
            else "sms-call-internet-tn-2013-1[12]-*.txt"
        )
        if output_path is None:
            cache_dir = self.data_dir / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = cache_dir / f"{self.dataset_code}_dataset_cache.pt"
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path = output_path

    # cache helpers ---------------------------------------------------------
    def _cache_path(self) -> Path:
        return self.cache_path

    def _save_cache(self, tensors: Dict[str, np.ndarray], all_times: List[str]) -> None:
        LOGGER.info("Saving cache to disk…")
        torch.save(
            {
                "tensors": {k: torch.from_numpy(v) for k, v in tensors.items()},
                "all_times": all_times,
                "cache_version": "2.2",
                "created_time": datetime.now().isoformat(),
            },
            self._cache_path(),
        )
        size_mb = self._cache_path().stat().st_size / 1048576
        LOGGER.info("Cache saved at %s (%.1f MB)", self._cache_path(), size_mb)

    def _load_cache(self) -> Tuple[Dict[str, np.ndarray], List[str]]:
        LOGGER.info("Cache found, loading…")
        data = torch.load(self._cache_path(), map_location="cpu", weights_only=False)
        LOGGER.info("Cache loaded, version: %s", data.get("cache_version", "unknown"))
        LOGGER.info("Cache creation time: %s", data.get("created_time", "unknown"))
        return {k: v.numpy() for k, v in data["tensors"].items()}, list(data["all_times"])

    # main entry ------------------------------------------------------------
    def load_milan_dataset(self) -> Tuple[Dict[str, np.ndarray], List[str]]:
        if self._cache_path().exists():
            try:
                return self._load_cache()
            except Exception as exc:  # pragma: no cover - cache corruption
                LOGGER.warning("Cache load failed: %s, rebuilding from raw data", exc)
        LOGGER.info("Processing raw txt files…")
        tensors, all_times = self._load_raw_data()
        tensors = interpolate_tensors_timewise(tensors)
        self._save_cache(tensors, all_times)
        return tensors, all_times

    # raw processing --------------------------------------------------------
    def _proc_file(self, file_path: Path, index: int, total: int):
        tid = threading.current_thread().ident
        LOGGER.info("[thread-%s] processing file %d/%d: %s", tid, index, total, file_path.name)
        try:
            chunks = [
                chunk.groupby(["square_id", "time_ms"], as_index=False)[self.numeric_cols].sum()
                for chunk in pd.read_csv(
                    file_path,
                    sep=r"\s+",
                    header=None,
                    names=self.cols,
                    dtype={
                        "square_id": np.int32,
                        "time_ms": np.int64,
                        "country_code": np.int16,
                        **{k: np.float32 for k in self.numeric_cols},
                    },
                    chunksize=100_000,
                )
            ]
            if chunks:
                df = pd.concat(chunks, ignore_index=True)
                df = df.groupby(["square_id", "time_ms"], as_index=False)[self.numeric_cols].sum()
                LOGGER.info("[thread-%s] file %d completed, rows=%d", tid, index, len(df))
                return df
            LOGGER.warning("[thread-%s] file %d contains no valid data", tid, index)
        except Exception as exc:  # pragma: no cover - bad file
            LOGGER.error("[thread-%s] failed to process %s: %s", tid, file_path, exc)

    def _load_raw_data(self) -> Tuple[Dict[str, np.ndarray], List[str]]:
        files = sorted(glob.glob(str(self.data_dir / self.file_pattern)))
        if not files:
            raise FileNotFoundError(f"No files matching {self.file_pattern} under {self.data_dir}")
        LOGGER.info("Found %d data files, starting 60 loader threads…", len(files))
        dfs, completed = [], 0
        with ThreadPoolExecutor(max_workers=60, thread_name_prefix="DataLoader") as pool:
            future_map = {pool.submit(self._proc_file, Path(fp), i + 1, len(files)): fp for i, fp in enumerate(files)}
            for fut in as_completed(future_map):
                res = fut.result()
                if res is not None:
                    dfs.append(res)
                completed += 1
                LOGGER.info("Progress: %d/%d files processed", completed, len(files))
        LOGGER.info("Merging %d intermediate DataFrames", len(dfs))
        agg = pd.concat(dfs, ignore_index=True)
        agg = agg.groupby(["square_id", "time_ms"], as_index=False)[self.numeric_cols].sum()
        return self._assemble(agg)

    # helpers ---------------------------------------------------------------
    def _assemble(self, df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], List[str]]:
        times = np.sort(df["time_ms"].unique())
        idx = {int(t): i for i, t in enumerate(times)}
        tensors = {
            col: np.zeros((len(times), self.grid_rows, self.grid_cols), dtype=np.float32)
            for col in self.numeric_cols
        }
        records = df[["time_ms", "square_id", *self.numeric_cols]].to_numpy()
        for rec in records:
            time_idx = idx[int(rec[0])]
            r, c = self._square_to_coords(int(rec[1]))
            for offset, col in enumerate(self.numeric_cols, start=2):
                tensors[col][time_idx, r, c] = float(rec[offset])
        all_times = (
            pd.to_datetime(times, unit="ms", utc=True)
            .tz_convert("Europe/Rome")
            .strftime("%Y-%m-%d %H:%M:%S%z")
            .tolist()
        )
        return tensors, all_times

    def _square_to_coords(self, square_id: int) -> Tuple[int, int]:
        if self.row_major:
            return (square_id - 1) // self.grid_cols, (square_id - 1) % self.grid_cols
        return (square_id - 1) % self.grid_rows, (square_id - 1) // self.grid_rows

    # dataset detection -----------------------------------------------------
    def _detect_dataset(self) -> Tuple[str, int, int]:
        txt_files = glob.glob(str(self.data_dir / "*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"No .txt files found under {self.data_dir}")
        mi = any("-mi-" in Path(f).name.lower() for f in txt_files)
        tn = any("-tn-" in Path(f).name.lower() or "trentino" in Path(f).name.lower() for f in txt_files)
        if mi and not tn:
            self.row_major = True
            LOGGER.info("Detected Milan dataset")
            return "mi", 100, 100
        if tn and not mi:
            self.row_major = False
            LOGGER.info("Detected Trentino dataset")
            return "tn", 117, 98
        raise ValueError("Unable to determine dataset type (mi/tn) from filenames")


def discover_paths(root: Path) -> List[Path]:
    paths: List[Path] = []
    for city in sorted(root.iterdir()):
        if not city.is_dir():
            continue
        for split in sorted(city.iterdir()):
            if split.is_dir():
                paths.append(split)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build .pt caches for Milan/Trentino datasets")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Directories containing raw txt files (e.g. data/raw/Milan/train). "
        "If omitted, the script scans --root for subdirectories.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw"),
        help="Root directory to scan when no explicit paths are provided.",
    )
    parser.add_argument(
        "--check",
        type=Path,
        help="Path to a generated cache (.pt). When provided, the script renders an animation for verification and exits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check:
        preview_cache(args.check)
        return
    output_root = Path("data/processed").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    targets = args.paths or discover_paths(args.root)
    if not targets:
        raise SystemExit("No directories to process. Pass explicit paths or populate data/raw.")
    for path in targets:
        LOGGER.info("========== processing data directory: %s ==========", path)
        city = path.parent.name
        split = path.name
        output_path = output_root / f"{city}_{split}.pt"
        processor = MilanDataProcessor(path, output_path=output_path)
        tensors, times = processor.load_milan_dataset()
        LOGGER.info(
            "Completed: %s (channels=%s, time_steps=%d)",
            path,
            list(tensors.keys()),
            len(times),
        )


def preview_cache(cache_path: Path) -> None:
    cache_path = cache_path.resolve()
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    LOGGER.info("Loading cache for preview: %s", cache_path)
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    tensors = data.get("tensors")
    if not tensors:
        raise ValueError("Cache file missing 'tensors' field")
    channels = list(tensors.keys())
    channel = random.choice(channels)
    tensor = tensors[channel]
    if isinstance(tensor, torch.Tensor):
        arr = tensor.numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0:
        raise ValueError(f"Tensor for channel '{channel}' has invalid shape {arr.shape}")
    try:
        plt.switch_backend("TkAgg")
    except Exception as exc:
        raise RuntimeError(f"Failed to switch matplotlib backend to TkAgg: {exc}") from exc
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr[0], cmap="magma")
    cbar = fig.colorbar(im, ax=ax, label=channel)
    ax.set_title(f"{cache_path.name} | {channel} | t=0")
    fig.tight_layout()

    def update(frame_idx: int):
        im.set_data(arr[frame_idx])
        ax.set_title(f"{cache_path.name} | {channel} | t={frame_idx}")
        return (im,)

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=arr.shape[0],
        interval=1000 / 60,
        blit=True,
        repeat=True,
    )
    LOGGER.info("Displaying preview animation (60 FPS). Close the window to exit.")
    fig._animation = anim  # prevent garbage collection
    plt.show()


if __name__ == "__main__":
    main()
