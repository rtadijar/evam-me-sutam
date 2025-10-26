#!/usr/bin/env python3
"""
Script to create filtered dataset with alignment score filtering and train/val/test splits.
Only includes chunks with alignment_score > 0.85 and removes asterisks from GT text.
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Set, Tuple

from tqdm import tqdm
from dataset_formatter import WhisperDatasetFormatter


def clean_gt_text(text: str) -> str:
    """Remove asterisk characters from ground truth text."""
    return text.replace('*', '')


def load_and_filter_chunks(alignment_dir: Path, min_score: float = 0.85) -> List[Dict]:
    """
    Load all alignment files and filter chunks by alignment score.
    
    Args:
        alignment_dir: Directory containing alignment JSON files
        min_score: Minimum alignment score threshold
        
    Returns:
        List of filtered chunks with metadata
    """
    alignment_files = list(alignment_dir.glob('*_alignment.json'))
    print(f"Processing {len(alignment_files)} alignment files...")
    
    filtered_chunks = []
    total_chunks = 0
    
    for alignment_file in tqdm(alignment_files, desc="Loading chunks"):
        # Skip summary files
        if alignment_file.name == 'alignment_summary.json':
            continue
            
        # Load alignment data
        with open(alignment_file, 'r', encoding='utf-8') as f:
            alignment_data = json.load(f)
        
        if 'chunks' not in alignment_data:
            continue
            
        # Get source info
        audio_path = alignment_data.get('audio_path', '')
        if audio_path.startswith('../../'):
            # Convert relative path to just filename
            audio_file = Path(audio_path).name
        else:
            audio_file = Path(audio_path).name if audio_path else f"{alignment_file.stem.replace('_alignment', '')}.mp3"
            
        # Process each chunk
        for idx, chunk in enumerate(alignment_data['chunks']):
            total_chunks += 1
            
            # Check alignment score
            alignment_score = chunk.get('alignment_score', 0.0)
            if alignment_score <= min_score:
                continue
                
            # Clean GT text (remove asterisks)
            gt_text = clean_gt_text(chunk.get('gt_text', ''))
            if not gt_text.strip():
                continue

            gt_len = len(chunk["gt_text"])
            mt_len = len(chunk["mt_text"])

            if abs(gt_len - mt_len) > 15:
                continue
                
            # Create filtered chunk entry
            filtered_chunk = {
                'audio_file': audio_file,
                'audio_start': chunk.get('audio_start', 0.0),
                'audio_end': chunk.get('audio_end', 0.0),
                'gt_text': gt_text,
                'mt_text': chunk.get('mt_text', ''),
                'alignment_score': alignment_score,
                'source_file': alignment_file.name,
                'chunk_index': idx,
                'duration': chunk.get('audio_end', 0.0) - chunk.get('audio_start', 0.0)
            }
            
            # Add uncommon terms if available (from filtering system)
            # For now, we'll populate this later if needed
            filtered_chunk['uncommon_terms'] = []
            
            filtered_chunks.append(filtered_chunk)
    
    print(f"Filtered {len(filtered_chunks)}/{total_chunks} chunks with score > {min_score}")
    print(f"Filtering rate: {len(filtered_chunks)/total_chunks*100:.1f}%")
    
    return filtered_chunks


def create_train_val_test_splits(chunks: List[Dict], 
                                train_ratio: float = 0.90,
                                val_ratio: float = 0.05,
                                test_ratio: float = 0.05,
                                seed: int = 42) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split chunks into train/validation/test sets.
    
    Args:
        chunks: List of chunk dictionaries
        train_ratio: Fraction for training set
        val_ratio: Fraction for validation set  
        test_ratio: Fraction for test set
        seed: Random seed for reproducible splits
        
    Returns:
        Tuple of (train_chunks, val_chunks, test_chunks)
    """
    # Verify ratios sum to 1
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Shuffle chunks with fixed seed for reproducibility
    random.seed(seed)
    shuffled_chunks = chunks.copy()
    random.shuffle(shuffled_chunks)
    
    # Calculate split indices
    n_total = len(shuffled_chunks)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)
    # Test gets the remainder to ensure all chunks are used
    
    # Split the data
    train_chunks = shuffled_chunks[:n_train]
    val_chunks = shuffled_chunks[n_train:n_train + n_val]
    test_chunks = shuffled_chunks[n_train + n_val:]
    
    print(f"Split {n_total} chunks into:")
    print(f"  Train: {len(train_chunks)} ({len(train_chunks)/n_total*100:.1f}%)")
    print(f"  Validation: {len(val_chunks)} ({len(val_chunks)/n_total*100:.1f}%)")
    print(f"  Test: {len(test_chunks)} ({len(test_chunks)/n_total*100:.1f}%)")
    
    return train_chunks, val_chunks, test_chunks


def save_splits_as_json(train_chunks: List[Dict], val_chunks: List[Dict], 
                       test_chunks: List[Dict], output_dir: Path):
    """Save the splits as separate JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save individual split files
    splits = {
        'train_chunks.json': train_chunks,
        'val_chunks.json': val_chunks, 
        'test_chunks.json': test_chunks
    }
    
    for filename, chunks in splits.items():
        filepath = output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(chunks)} chunks to {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Create filtered dataset with train/val/test splits')
    parser.add_argument('--alignment-dir', type=Path, default=Path('data/alignments'),
                        help='Directory containing alignment files')
    parser.add_argument('--output-dir', type=Path, default=Path('data/datasets'),
                        help='Directory to save filtered datasets')
    parser.add_argument('--filtered-dir', type=Path, default=Path('data/filtered'),
                        help='Directory to save filtered chunks JSON files')
    parser.add_argument('--audio-dir', type=Path, default=Path('data/audio'),
                        help='Directory containing original audio files')
    parser.add_argument('--min-score', type=float, default=0.85,
                        help='Minimum alignment score threshold')
    parser.add_argument('--train-ratio', type=float, default=0.90,
                        help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.05,
                        help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.05,
                        help='Test set ratio')
    parser.add_argument('--model-name', type=str, default='openai/whisper-large-v2',
                        help='Whisper model name for tokenizer/processor')
    parser.add_argument('--language', type=str, default='en',
                        help='Language code')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible splits')
    parser.add_argument('--save-chunks-only', action='store_true',
                        help='Only save filtered chunk JSON files, skip dataset creation')
    
    args = parser.parse_args()
    
    # Validate alignment directory exists
    if not args.alignment_dir.exists():
        print(f"Alignment directory not found: {args.alignment_dir}")
        return
        
    # Step 1: Load and filter chunks by alignment score
    print(f"Loading chunks with alignment score > {args.min_score}...")
    filtered_chunks = load_and_filter_chunks(args.alignment_dir, args.min_score)
    
    if not filtered_chunks:
        print("No chunks passed the alignment score filter!")
        return
    
    # Step 2: Create train/val/test splits
    print(f"\nCreating splits with ratios {args.train_ratio}/{args.val_ratio}/{args.test_ratio}...")
    train_chunks, val_chunks, test_chunks = create_train_val_test_splits(
        filtered_chunks, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )
    
    # Step 3: Save filtered chunks as JSON files
    print(f"\nSaving filtered chunks to {args.filtered_dir}...")
    save_splits_as_json(train_chunks, val_chunks, test_chunks, args.filtered_dir)
    
    # Save combined filtered chunks as well for reference
    combined_path = args.filtered_dir / 'filtered_chunks.json'
    with open(combined_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_chunks, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(filtered_chunks)} combined chunks to {combined_path}")
    
    if args.save_chunks_only:
        print("Finished saving chunk files. Skipping dataset creation.")
        return
    
    # Step 4: Create HuggingFace datasets using existing formatter
    print(f"\nInitializing WhisperDatasetFormatter for {args.model_name}...")
    formatter = WhisperDatasetFormatter(
        model_name=args.model_name,
        language=args.language
    )
    
    # Create datasets for each split
    print("Creating HuggingFace datasets...")
    dataset_dict = formatter.create_train_val_test_datasets(
        args.filtered_dir / 'train_chunks.json',
        args.filtered_dir / 'val_chunks.json', 
        args.filtered_dir / 'test_chunks.json',
        args.audio_dir,
        args.output_dir
    )
    
    # Save the final datasets
    print(f"Saving datasets to {args.output_dir}...")
    formatter.save_datasets(dataset_dict, args.output_dir)
    
    # Print final statistics
    print(f"\n=== Final Dataset Statistics ===")
    for split, dataset in dataset_dict.items():
        print(f"{split.upper()}: {len(dataset)} samples")
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"  Sample duration: {sample['duration']:.2f}s")
            print(f"  Sample text: {sample['text'][:100]}...")
            print(f"  Alignment score: {sample['alignment_score']:.3f}")
            
    total_samples = sum(len(dataset) for dataset in dataset_dict.values())
    total_duration = sum(
        sum(sample['duration'] for sample in dataset) 
        for dataset in dataset_dict.values()
    )
    print(f"\nTOTAL: {total_samples} samples, {total_duration/3600:.1f} hours")
    print(f"Average chunk duration: {total_duration/total_samples:.1f}s")
    
    print(f"\n✓ Dataset creation complete! Saved to {args.output_dir}")


if __name__ == "__main__":
    main()