#!/usr/bin/env python3
"""
Script to find and remove incomplete or corrupted audio chunks.
Run this after interrupting dataset creation to clean up any partial files.
"""

import argparse
from pathlib import Path
import soundfile as sf
from tqdm import tqdm


def validate_audio_chunk(audio_path: Path) -> bool:
    """
    Validate that an audio chunk is complete and not corrupted.
    
    Args:
        audio_path: Path to audio chunk file
        
    Returns:
        True if valid, False if corrupted/incomplete
    """
    try:
        # Check if file exists and has non-zero size
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            return False
            
        # Try to read the audio file
        audio, sr = sf.read(audio_path)
        
        # Check if audio has reasonable length (at least 0.1 seconds)
        if len(audio) < sr * 0.1:
            return False
            
        return True
    except Exception:
        return False


def cleanup_incomplete_chunks(audio_chunks_dir: Path, dry_run: bool = True) -> int:
    """
    Find and remove incomplete/corrupted audio chunks.
    
    Args:
        audio_chunks_dir: Directory containing audio chunks
        dry_run: If True, only report what would be deleted
        
    Returns:
        Number of files that were/would be deleted
    """
    if not audio_chunks_dir.exists():
        print(f"Directory not found: {audio_chunks_dir}")
        return 0
        
    audio_files = list(audio_chunks_dir.glob("*.wav"))
    print(f"Checking {len(audio_files)} audio chunk files...")
    
    corrupted_files = []
    
    for audio_file in tqdm(audio_files, desc="Validating chunks"):
        if not validate_audio_chunk(audio_file):
            corrupted_files.append(audio_file)
    
    if not corrupted_files:
        print("✓ All audio chunks are valid!")
        return 0
        
    print(f"\nFound {len(corrupted_files)} corrupted/incomplete chunks:")
    for file_path in corrupted_files[:10]:  # Show first 10
        file_size = file_path.stat().st_size if file_path.exists() else 0
        print(f"  {file_path.name} ({file_size} bytes)")
    
    if len(corrupted_files) > 10:
        print(f"  ... and {len(corrupted_files) - 10} more")
    
    if dry_run:
        print(f"\n[DRY RUN] Would delete {len(corrupted_files)} corrupted files")
        print("Run with --delete to actually remove them")
    else:
        print(f"\nDeleting {len(corrupted_files)} corrupted files...")
        deleted_count = 0
        for file_path in tqdm(corrupted_files, desc="Deleting corrupted files"):
            try:
                file_path.unlink()
                deleted_count += 1
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
        
        print(f"✓ Deleted {deleted_count} corrupted files")
    
    return len(corrupted_files)


def main():
    parser = argparse.ArgumentParser(description='Clean up incomplete/corrupted audio chunks')
    parser.add_argument('--datasets-dir', type=Path, default=Path('data/datasets'),
                        help='Directory containing dataset splits')
    parser.add_argument('--delete', action='store_true',
                        help='Actually delete corrupted files (default: dry run)')
    parser.add_argument('--split', type=str, choices=['train', 'validation', 'test', 'all'], 
                        default='all', help='Which split to check')
    
    args = parser.parse_args()
    
    if not args.datasets_dir.exists():
        print(f"Datasets directory not found: {args.datasets_dir}")
        return
    
    total_corrupted = 0
    
    if args.split == 'all':
        splits = ['train', 'validation', 'test']
    else:
        splits = [args.split]
    
    for split in splits:
        split_dir = args.datasets_dir / split
        chunks_dir = split_dir / 'audio_chunks'
        
        if not chunks_dir.exists():
            print(f"No audio chunks directory found for {split} split: {chunks_dir}")
            continue
            
        print(f"\n=== Checking {split} split ===")
        corrupted = cleanup_incomplete_chunks(chunks_dir, dry_run=not args.delete)
        total_corrupted += corrupted
    
    print(f"\n=== Summary ===")
    print(f"Total corrupted chunks found: {total_corrupted}")
    
    if total_corrupted > 0 and not args.delete:
        print("\nTo delete these files, run:")
        print(f"  uv run src/formatting/cleanup_incomplete_chunks.py --delete")


if __name__ == "__main__":
    main()