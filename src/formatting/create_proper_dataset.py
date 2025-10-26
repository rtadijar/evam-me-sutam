#!/usr/bin/env python3
"""
Create properly formatted HuggingFace dataset for Whisper fine-tuning.
Uses GPU-accelerated feature extraction while maintaining standard dataset format.
"""

import json
import gc
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
import argparse

from datasets import Dataset, DatasetDict, Audio
from transformers import WhisperProcessor, WhisperFeatureExtractor, WhisperTokenizer
import librosa
from tqdm import tqdm


class WhisperDatasetCreator:
    def __init__(self, model_name: str = "openai/whisper-large-v2", 
                 language: str = "en", task: str = "transcribe"):
        """Initialize with Whisper processor components."""
        self.model_name = model_name
        self.language = language
        self.task = task
        
        # Initialize processor components
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self.tokenizer = WhisperTokenizer.from_pretrained(
            model_name, language=language, task=task
        )
        self.processor = WhisperProcessor.from_pretrained(
            model_name, language=language, task=task
        )
        
    def load_audio_batch(self, audio_paths: List[Path], sr: int = 16000) -> List[np.ndarray]:
        """Load a batch of audio files."""
        audio_arrays = []
        for path in audio_paths:
            try:
                audio, _ = librosa.load(path, sr=sr, mono=True)
                audio_arrays.append(audio)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                audio_arrays.append(None)
        return audio_arrays
        
    def process_batch_gpu(self, audio_batch: List[np.ndarray], texts: List[str]) -> List[Dict]:
        """Process a batch of audio on GPU and return dataset entries."""
        # Filter out None values
        valid_indices = [i for i, audio in enumerate(audio_batch) if audio is not None]
        valid_audio = [audio_batch[i] for i in valid_indices]
        valid_texts = [texts[i] for i in valid_indices]
        
        if not valid_audio:
            return []
            
        # Batch process features on GPU
        features_batch = self.feature_extractor(
            valid_audio, 
            sampling_rate=16000, 
            return_tensors="np",
            device="cuda",
            pad_to_multiple_of=128,
        )
        
        # Create entries
        entries = []
        for i, (audio, text) in enumerate(zip(valid_audio, valid_texts)):
            # Get features for this item
            input_features = features_batch.input_features[i]
            
            # Encode text to token IDs
            labels = self.tokenizer(text).input_ids
            
            entry = {
                'audio': {'array': audio, 'sampling_rate': 16000},
                'input_features': input_features,
                'labels': labels,
                'text': text
            }
            entries.append(entry)
            
        return entries
        
    def create_dataset_from_chunks(self, chunks_file: Path, audio_dir: Path, 
                                  batch_size: int = 64) -> Dataset:
        """Create dataset from chunk file with GPU acceleration."""
        # Load chunks
        with open(chunks_file, 'r') as f:
            chunks = json.load(f)
            
        print(f"Processing {len(chunks)} chunks from {chunks_file}")
        
        # Process in batches
        all_entries = []
        
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            
            # Prepare audio paths and texts
            audio_paths = []
            texts = []
            metadata = []
            
            for chunk in batch_chunks:
                audio_file = audio_dir / chunk['audio_file']
                if not audio_file.exists():
                    continue
                    
                audio_paths.append(audio_file)
                texts.append(chunk['gt_text'])
                metadata.append({
                    'audio_start': chunk['audio_start'],
                    'audio_end': chunk['audio_end'],
                    'duration': chunk['audio_end'] - chunk['audio_start'],
                    'alignment_score': chunk.get('alignment_score', 1.0),
                    'source_file': chunk.get('source_file', '')
                })
            
            if not audio_paths:
                continue
                
            print(f"Batch {batch_start//batch_size + 1}: Loading {len(audio_paths)} audio files...")
            
            # Load audio for this batch
            audio_batch = self.load_audio_batch(audio_paths)
            
            # Extract audio segments based on timestamps
            segmented_audio = []
            valid_texts = []
            valid_metadata = []
            
            for i, (audio, meta) in enumerate(zip(audio_batch, metadata)):
                if audio is None:
                    continue
                    
                # Extract segment
                start_sample = int(meta['audio_start'] * 16000)
                end_sample = int(meta['audio_end'] * 16000)
                segment = audio[start_sample:end_sample]
                
                if len(segment) > 0:
                    segmented_audio.append(segment)
                    valid_texts.append(texts[i])
                    valid_metadata.append(meta)
            
            # Process batch on GPU
            print(f"Processing {len(segmented_audio)} segments on GPU...")
            batch_entries = self.process_batch_gpu(segmented_audio, valid_texts)
            
            # Add metadata to entries
            for entry, meta in zip(batch_entries, valid_metadata):
                entry.update(meta)
            
            all_entries.extend(batch_entries)
            
            # Clean up
            del audio_batch, segmented_audio
            gc.collect()
            
            print(f"Completed batch. Total entries: {len(all_entries)}")
        
        # Create dataset
        print(f"Creating dataset with {len(all_entries)} entries...")
        dataset = Dataset.from_list(all_entries)
        
        # Cast audio column to proper format
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        
        return dataset


def main():
    parser = argparse.ArgumentParser(description='Create HuggingFace dataset from filtered chunks')
    parser.add_argument('--filtered-dir', type=Path, default=Path('data/filtered'),
                        help='Directory containing filtered chunk JSON files')
    parser.add_argument('--audio-dir', type=Path, default=Path('data/audio'),
                        help='Directory containing original audio files')
    parser.add_argument('--output-dir', type=Path, default=Path('data/datasets'),
                        help='Directory to save the dataset')
    parser.add_argument('--model-name', type=str, default='openai/whisper-large-v2',
                        help='Whisper model name')
    parser.add_argument('--language', type=str, default='en',
                        help='Language code')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for GPU processing')
    
    args = parser.parse_args()
    
    # Initialize dataset creator
    creator = WhisperDatasetCreator(
        model_name=args.model_name,
        language=args.language
    )
    
    # Create datasets for each split
    dataset_dict = {}
    
    for split in ['train', 'val', 'test']:
        chunks_file = args.filtered_dir / f'{split}_chunks.json'
        
        if chunks_file.exists():
            print(f"\n{'='*50}")
            print(f"Creating {split} dataset...")
            print(f"{'='*50}")
            
            dataset = creator.create_dataset_from_chunks(
                chunks_file, 
                args.audio_dir,
                batch_size=args.batch_size
            )
            
            # Map to standard split names
            split_name = 'validation' if split == 'val' else split
            dataset_dict[split_name] = dataset
            
            print(f"{split} dataset: {len(dataset)} samples")
            
            # Show sample
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"Sample keys: {list(sample.keys())}")
                print(f"Sample text: {sample['text'][:100]}...")
                print(f"Audio shape: {sample['audio']['array'].shape}")
                print(f"Features shape: {sample['input_features'].shape}")
    
    # Create DatasetDict and save
    if dataset_dict:
        datasets = DatasetDict(dataset_dict)
        
        # Save to disk
        output_path = args.output_dir / 'whisper_finetuning_dataset'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving dataset to {output_path}...")
        datasets.save_to_disk(str(output_path))
        
        # Print summary
        print(f"\n{'='*50}")
        print("Dataset Summary:")
        print(f"{'='*50}")
        for split, dataset in datasets.items():
            print(f"{split}: {len(dataset)} samples")
            total_duration = sum(sample['duration'] for sample in dataset)
            print(f"  Total duration: {total_duration/3600:.1f} hours")
        
        print(f"\n✓ Dataset saved to {output_path}")
        print("Ready for fine-tuning with fast-whisper-finetuning!")


if __name__ == "__main__":
    main()