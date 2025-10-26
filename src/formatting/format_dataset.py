#!/usr/bin/env python3
"""
Script to format filtered chunks into HuggingFace datasets for Whisper fine-tuning.
"""

import argparse
from pathlib import Path

from dataset_formatter import WhisperDatasetFormatter


def main():
    parser = argparse.ArgumentParser(description='Format chunks for Whisper fine-tuning')
    parser.add_argument('--filtered-dir', type=Path, default=Path('data/filtered'),
                        help='Directory containing filtered chunk files')
    parser.add_argument('--audio-dir', type=Path, default=Path('data/audio'),
                        help='Directory containing original audio files')
    parser.add_argument('--output-dir', type=Path, default=Path('data/datasets'),
                        help='Directory to save formatted datasets')
    parser.add_argument('--model-name', type=str, default='openai/whisper-large-v2',
                        help='Whisper model name for tokenizer/processor')
    parser.add_argument('--language', type=str, default='en',
                        help='Language code')
    parser.add_argument('--single-file', type=Path, default=None,
                        help='Process single chunks file instead of splits')
    
    args = parser.parse_args()
    
    # Initialize formatter
    print(f"Initializing formatter for {args.model_name}...")
    formatter = WhisperDatasetFormatter(
        model_name=args.model_name,
        language=args.language
    )
    
    if args.single_file:
        # Process single file
        print(f"Processing single file: {args.single_file}")
        dataset = formatter.format_chunks_to_dataset(
            args.single_file,
            args.audio_dir,
            args.output_dir / 'processed'
        )
        
        # Save dataset
        formatter.save_datasets(
            {'all': dataset}, 
            args.output_dir / 'single_dataset'
        )
    else:
        # Process train/val/test splits
        train_chunks = args.filtered_dir / 'train_chunks.json'
        val_chunks = args.filtered_dir / 'val_chunks.json'
        test_chunks = args.filtered_dir / 'test_chunks.json'
        
        # Check if files exist
        if not train_chunks.exists():
            print(f"Train chunks file not found: {train_chunks}")
            print("Looking for filtered_chunks.json instead...")
            
            filtered_chunks = args.filtered_dir / 'filtered_chunks.json'
            if filtered_chunks.exists():
                print(f"Processing single filtered chunks file...")
                dataset = formatter.format_chunks_to_dataset(
                    filtered_chunks,
                    args.audio_dir,
                    args.output_dir / 'all'
                )
                
                # Create splits manually
                n_samples = len(dataset)
                n_train = int(0.90 * n_samples)
                n_val = int(0.05 * n_samples)
                
                train_dataset = dataset.select(range(n_train))
                val_dataset = dataset.select(range(n_train, n_train + n_val))
                test_dataset = dataset.select(range(n_train + n_val, n_samples))
                
                dataset_dict = {
                    'train': train_dataset,
                    'validation': val_dataset,
                    'test': test_dataset
                }
                
                formatter.save_datasets(dataset_dict, args.output_dir)
            else:
                print("No chunk files found!")
                return
        else:
            # Process splits
            dataset_dict = formatter.create_train_val_test_datasets(
                train_chunks,
                val_chunks,
                test_chunks,
                args.audio_dir,
                args.output_dir
            )
            
            # Save datasets
            formatter.save_datasets(dataset_dict, args.output_dir)
        
    # Print dataset statistics
    print("\nDataset statistics:")
    if args.single_file:
        print(f"  Total samples: {len(dataset)}")
    else:
        for split, dataset in dataset_dict.items():
            print(f"  {split}: {len(dataset)} samples")
            
            # Show sample info
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"    Sample text: {sample['text'][:100]}...")
                print(f"    Duration: {sample['duration']:.2f}s")
                print(f"    Uncommon terms: {sample['uncommon_terms']}")


if __name__ == "__main__":
    main()