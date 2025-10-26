#!/usr/bin/env python3
"""
Build a HuggingFace DatasetDict for Whisper fine-tuning with on-the-fly features,
including automatic extraction of missing audio chunks.

Expected per-split JSON schema (one file per split):
{
  "audio_file": "/abs/or/rel/path/to/full/audio.wav",
  "audio_start": 0.0,
  "audio_end": 30.0,
  "gt_text": "transcript ...",
  "alignment_score": 0.98,   # optional
  "uncommon_terms": [...],   # optional
  "source_file": "orig.wav"  # optional
}

Key behaviors:
- Extracts missing chunks to <chunks_out_root>/<split>/audio_chunks or <output>/splits/<split>/audio_chunks.
- Stores ONLY file paths + text/metadata in Parquet (compact).
- Casts 'audio' to datasets.Audio(sampling_rate=16000).
- Optionally skips rebuilding splits that already exist.

Usage example:
python build_whisper_dataset.py \
  --filtered-dir data/filtered \
  --audio-root data/original_audio \
  --chunks-out-root data/datasets \
  --output-dir data/datasets \
  --dataset-name whisper_finetuning_dataset \
  --skip-existing-splits
"""

import argparse
import json
import gc
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import librosa
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# Optional soundfile (libsndfile). We fallback to SciPy if unavailable.
try:
    import soundfile as sf
    _HAVE_SF = True
except Exception:
    _HAVE_SF = False

try:
    from scipy.io.wavfile import write as wavwrite
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

from datasets import Dataset, DatasetDict, Audio, load_from_disk


# -----------------------------
# Audio utilities
# -----------------------------

def _safe_load(path: Path, sr: int = 16000, start: Optional[float] = None, end: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Load mono audio at sr Hz; optionally slice by [start, end] seconds. Returns float32 array."""
    if start is None or end is None:
        y, s = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32)
    else:
        if end < start:
            end = start
        offset = max(0.0, float(start))
        duration = max(0.0, float(end - start))
        y, s = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32,
                            offset=offset, duration=duration)
    return y, s


def _write_wav(path: Path, y: np.ndarray, sr: int):
    """
    Write mono WAV. Prefer soundfile (libsndfile); fallback to SciPy int16.
    Raises if neither backend is available.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if _HAVE_SF:
        # PCM_16 keeps files smaller and widely compatible.
        sf.write(str(path), y, sr, subtype="PCM_16")
        return
    if _HAVE_SCIPY:
        y16 = (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavwrite(str(path), sr, y16)
        return
    raise RuntimeError("No audio writer available: install 'soundfile' (libsndfile) or 'scipy'.")


def _extract_one(args: Tuple[Path, float, float, Path]) -> Tuple[Path, bool, str]:
    """Worker: extract chunk [start,end] from audio_path -> out_path."""
    audio_path, start_time, end_time, out_path = args
    try:
        y, sr = _safe_load(audio_path, sr=16000, start=start_time, end=end_time)
        _write_wav(out_path, y, sr)
        return out_path, True, ""
    except Exception as e:
        return out_path, False, str(e)


# -----------------------------
# Dataset writer
# -----------------------------

_SCHEMA = pa.schema([
    ("audio", pa.string()),
    ("text", pa.string()),
    ("duration", pa.float32()),
    ("alignment_score", pa.float32()),
    ("chunk_id", pa.string()),
    ("source_file", pa.string()),
])

def _write_parquet(entries: List[Dict], parquet_path: Path) -> None:
    """Write a single Parquet file (snappy) from entries."""
    table = pa.Table.from_pylist(entries, schema=_SCHEMA)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, where=str(parquet_path), compression="snappy", use_dictionary=True)
    del table
    gc.collect()


# -----------------------------
# Split builder
# -----------------------------

def _build_split(
    split_in: str,
    chunks_json_dir: Path,
    original_audio_root: Path,
    split_out_dir: Path,
    sampling_rate: int = 16000,
    max_procs: int = 8,
    chunks_out_root: Optional[Path] = None,
    skip_existing_split: bool = False,
) -> Dataset:
    """
    Build one split:
      1) Extract missing chunks to <chunks_out_root>/<split>/audio_chunks (or <split_out_dir>/audio_chunks if None)
      2) Write Parquet with file paths + metadata
      3) Cast audio to datasets.Audio and save split (unless skipping)
    """

    # Optionally skip split if already built
    if skip_existing_split and (split_out_dir / "dataset_info.json").exists():
        print(f"[{split_in}] Split already exists at {split_out_dir}; skipping rebuild.")
        return load_from_disk(str(split_out_dir))

    # Determine JSON file name ("val" or "validation" accepted)
    json_name = f"{'val' if split_in == 'validation' else split_in}_chunks.json"
    chunks_file = chunks_json_dir / json_name
    if not chunks_file.exists():
        raise FileNotFoundError(f"Missing {chunks_file}")

    with chunks_file.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Where to read/write chunk WAVs
    if chunks_out_root is not None:
        chunk_dir = chunks_out_root / split_in / "audio_chunks"
    else:
        chunk_dir = split_out_dir / "audio_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Collect extraction jobs only for missing files
    jobs: List[Tuple[Path, float, float, Path]] = []

    for i, c in enumerate(chunks):
        chunk_id = f"chunk_{i:06d}"
        out_path = chunk_dir / f"{chunk_id}.wav"

        # Resolve original audio file (absolute or fallback to name under original_audio_root)
        audio_file = Path(c["audio_file"])
        if not audio_file.exists():
            audio_file = original_audio_root / audio_file.name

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
        results = []
        with Pool(processes=nproc) as pool:
            for r in tqdm(pool.imap_unordered(_extract_one, jobs), total=len(jobs), desc=f"extract:{split_in}"):
                results.append(r)
        ok = sum(1 for _, success, _ in results if success)
        if ok != len(results):
            fails = [(str(p), msg) for p, success, msg in results if not success][:10]
            print(f"[{split_in}] {ok}/{len(results)} chunks extracted successfully.")
            if fails:
                print(f"[{split_in}] Example failures (first 10):")
                for p, msg in fails:
                    print(f"  - {p}: {msg}")
    else:
        print(f"[{split_in}] No new chunks to extract (all present).")

    # Build entries (paths + metadata)
    entries: List[Dict] = []
    for i, c in enumerate(chunks):
        chunk_id = f"chunk_{i:06d}"
        wav_path = (chunk_dir / f"{chunk_id}.wav").resolve()
        if not wav_path.exists():
            # Skip missing/failed chunks
            continue

        # Prefer explicit duration from metadata; otherwise infer
        if "audio_start" in c and "audio_end" in c:
            duration = float(max(0.0, c["audio_end"] - c["audio_start"]))
        else:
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
    chunks_out_root: Optional[Path]
    skip_existing_splits: bool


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
    ap.add_argument("--chunks-out-root", type=Path, default=None,
                    help="Root where chunk WAVs are/should be stored. "
                         "If set, chunks go to <chunks-out-root>/<split>/audio_chunks/")
    ap.add_argument("--skip-existing-splits", action="store_true",
                    help="If set, skip rebuilding splits that already exist on disk.")
    args_ns = ap.parse_args()

    args = Args(
        filtered_dir=args_ns.filtered_dir,
        audio_root=args_ns.audio_root,
        output_dir=args_ns.output_dir,
        dataset_name=args_ns.dataset_name,
        sampling_rate=args_ns.sampling_rate,
        max_procs=args_ns.max_procs,
        chunks_out_root=args_ns.chunks_out_root,
        skip_existing_splits=args_ns.skip_existing_splits,
    )

    # Build splits that exist; accept both "val" and "validation"
    split_map = [("train", "train"), ("val", "validation"), ("validation", "validation"), ("test", "test")]
    built: Dict[str, Dataset] = {}

    for split_in, split_out in split_map:
        json_path = args.filtered_dir / f"{'val' if split_in == 'validation' else split_in}_chunks.json"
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
            chunks_out_root=args.chunks_out_root,
            skip_existing_split=args.skip_existing_splits,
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
