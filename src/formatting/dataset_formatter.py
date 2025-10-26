#!/usr/bin/env python3
"""
Build a HuggingFace DatasetDict for Whisper fine-tuning with on-the-fly features,
including automatic extraction of missing audio chunks.

- Expects per-split JSONs listing aligned chunks with fields:
  {
    "audio_file": "/abs/or/rel/path/to/full/audio.wav",
    "audio_start": 0.0,
    "audio_end": 30.0,
    "gt_text": "transcript ...",
    "alignment_score": 0.98,          # optional
    "uncommon_terms": [...],          # optional
    "source_file": "orig.wav"         # optional
  }
- Creates per-split /audio_chunks/chunk_XXXXXX.wav if missing.
- Stores ONLY file paths + text/metadata in Arrow (compact).
- Casts 'audio' to datasets.Audio(sampling_rate=16000).
"""

import argparse
import json
import gc
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import librosa
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from datasets import Dataset, DatasetDict, Audio


# -----------------------------
# Audio utilities
# -----------------------------

def _safe_load(path: Path, sr: int = 16000, start: float = None, end: float = None) -> Tuple[np.ndarray, int]:
    """Load mono audio at sr Hz; optionally slice by [start, end] seconds."""
    # librosa.load supports offset/duration; dtype float32 to keep small
    if start is None or end is None:
        y, s = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32)
    else:
        # Guard bounds
        if end < start:
            end = start
        offset = max(0.0, float(start))
        duration = max(0.0, float(end - start))
        y, s = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32,
                            offset=offset, duration=duration)
    return y, s


def _extract_one(args: Tuple[Path, float, float, Path]) -> Tuple[Path, bool, str]:
    """Worker: extract chunk [start,end] from audio_path -> out_path."""
    audio_path, start_time, end_time, out_path = args
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        y, sr = _safe_load(audio_path, sr=16000, start=start_time, end=end_time)
        # Ensure float32 WAV
        sf.write(str(out_path), y, sr, subtype="PCM_16")  # or "FLOAT" if you prefer
        return out_path, True, ""
    except Exception as e:
        return out_path, False, str(e)


# -----------------------------
# Dataset writer
# -----------------------------

def _write_parquet(entries: List[Dict], parquet_path: Path) -> None:
    schema = pa.schema([
        ("audio", pa.string()),
        ("text", pa.string()),
        ("duration", pa.float32()),
        ("alignment_score", pa.float32()),
        ("chunk_id", pa.string()),
        ("source_file", pa.string()),
    ])
    table = pa.Table.from_pylist(entries, schema=schema)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, where=str(parquet_path), compression="zstd", use_dictionary=True)
    del table
    gc.collect()


def _build_split(
    split_in: str,
    chunks_json_dir: Path,
    original_audio_root: Path,
    split_out_dir: Path,
    sampling_rate: int = 16000,
    max_procs: int = 8
) -> Dataset:
    """
    Build one split:
      1) Extract missing chunks to <split_out_dir>/audio_chunks
      2) Write Parquet with file paths + metadata
      3) Cast audio to datasets.Audio and save split
    """


    # Inputs
    # JSON is expected as <split>_chunks.json (supports "val" or "validation")
    json_name = f"{'val' if split_in=='validation' else split_in}_chunks.json"
    chunks_file = chunks_json_dir / json_name
    if not chunks_file.exists():
        raise FileNotFoundError(f"Missing {chunks_file}")

    with chunks_file.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Prepare chunk output dir
    chunk_dir = split_out_dir / "audio_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Collect extraction jobs only for missing files
    jobs: List[Tuple[Path, float, float, Path]] = []
    entries: List[Dict] = []

    for i, c in enumerate(chunks):
        chunk_id = f"chunk_{i:06d}"
        out_path = chunk_dir / f"{chunk_id}.wav"

        # Resolve original audio file (allow either absolute path in JSON or lookup by name under original_audio_root)
        audio_file = Path(c["audio_file"])
        if not audio_file.exists():
            audio_file = original_audio_root / audio_file.name

        # extraction job if needed
        if not out_path.exists():
            jobs.append((
                audio_file,
                float(c.get("audio_start", 0.0)),
                float(c.get("audio_end", 0.0)),
                out_path
            ))

    # Run extractions (multiprocessing)
    if jobs:
        nproc = min(cpu_count(), max_procs, len(jobs))
        print(f"[{split_in}] Extracting {len(jobs)} chunks with {nproc} processes...")
        with Pool(processes=nproc) as pool:
            for _ in tqdm(pool.imap_unordered(_extract_one, jobs), total=len(jobs), desc=f"extract:{split_in}"):
                pass

    # Build entries (paths + metadata)
    for i, c in enumerate(chunks):
        chunk_id = f"chunk_{i:06d}"
        wav_path = (split_out_dir / "audio_chunks" / f"{chunk_id}.wav").resolve()
        if not wav_path.exists():
            # Skip missing/failed chunks
            continue

        # Prefer explicit duration from metadata; otherwise infer from times
        if "audio_start" in c and "audio_end" in c:
            duration = float(max(0.0, c["audio_end"] - c["audio_start"]))
        else:
            # Lazy fallback: compute quickly with librosa.get_duration (reads header; ok for short clips)
            try:
                duration = float(librosa.get_duration(path=str(wav_path)))
            except Exception:
                duration = 0.0

        entries.append({
            "audio": str(wav_path),
            "text": c.get("gt_text", ""),
            "duration": np.float32(duration).item(),
            "alignment_score": np.float32(c.get("alignment_score", 1.0)).item(),
            "chunk_id": chunk_id,
            "source_file": c.get("source_file", ""),
        })

    if not entries:
        raise RuntimeError(f"[{split_in}] No entries built (all chunks missing or failed).")

    # Write temporary parquet then load/cast/save
    tmp_parquet = split_out_dir.with_suffix(".parquet")
    _write_parquet(entries, tmp_parquet)

    ds = Dataset.from_parquet(str(tmp_parquet))
    ds = ds.cast_column("audio", Audio(sampling_rate=sampling_rate))
    split_out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(split_out_dir))
    tmp_parquet.unlink(missing_ok=True)

    print(f"[{split_in}] Saved split to {split_out_dir}  (samples: {len(ds)})")
    return ds


# -----------------------------
# CLI
# -----------------------------

@dataclass
class Args:
    filtered_dir: Path
    audio_root: Path
    output_dir: Path
    dataset_name: str
    sampling_rate: int
    max_procs: int


def main():
    ap = argparse.ArgumentParser(description="Build Whisper DatasetDict with automatic chunk extraction.")
    ap.add_argument("--filtered-dir", type=Path, required=True,
                    help="Dir with train_chunks.json / val_chunks.json / test_chunks.json")
    ap.add_argument("--audio-root", type=Path, required=True,
                    help="Root dir containing original full-length audio files")
    ap.add_argument("--output-dir", type=Path, default=Path("data/datasets"),
                    help="Where to save splits and final DatasetDict")
    ap.add_argument("--dataset-name", type=str, default="whisper_finetuning_dataset")
    ap.add_argument("--sampling-rate", type=int, default=16000)
    ap.add_argument("--max-procs", type=int, default=8)
    args_ns = ap.parse_args()

    args = Args(
        filtered_dir=args_ns.filtered_dir,
        audio_root=args_ns.audio_root,
        output_dir=args_ns.output_dir,
        dataset_name=args_ns.dataset_name,
        sampling_rate=args_ns.sampling_rate,
        max_procs=args_ns.max_procs,
    )

    # Build splits that exist; accept both "val" and "validation"
    split_map = [("train", "train"), ("val", "validation"), ("validation", "validation"), ("test", "test")]
    built: Dict[str, Dataset] = {}

    for split_in, split_out in split_map:
        json_path = args.filtered_dir / f"{'val' if split_in=='validation' else split_in}_chunks.json"
        if not json_path.exists():
            continue
        split_dir = args.output_dir / "splits" / split_out
        ds = _build_split(
            split_in=split_in if split_in != "validation" else "validation",
            chunks_json_dir=args.filtered_dir,
            original_audio_root=args.audio_root,
            split_out_dir=split_dir,
            sampling_rate=args.sampling_rate,
            max_procs=args.max_procs,
        )
        built[split_out] = ds

    if not built:
        raise RuntimeError("No splits found. Supply at least one of train/val/test JSONs.")

    dd = DatasetDict(built)
    final_out = args.output_dir / args.dataset_name
    dd.save_to_disk(str(final_out))

    print("\n=== Summary ===")
    for k, v in dd.items():
        print(f"{k}: {len(v)} samples")
    print(f"\n✓ DatasetDict saved to: {final_out}")
    print("Ready for Whisper training with on-the-fly feature extraction.")


if __name__ == "__main__":
    main()
