#!/usr/bin/env python3
"""
Script to align audio files with their transcripts using Whisper.
"""

import json
from pathlib import Path
import argparse

from tqdm import tqdm
from whisper_aligner import WhisperAligner


def save_alignment_results(results: dict, output_path: Path):
    """Save alignment results to file."""
    # Convert AlignedChunk objects to dicts for JSON serialization
    results_json = results.copy()
    if 'chunks' in results_json:
        chunks_dict = []
        for chunk in results_json['chunks']:
            chunk_dict = {
                'audio_start': chunk.audio_start,
                'audio_end': chunk.audio_end,
                'mt_text': chunk.mt_text,
                'gt_text': chunk.gt_text,
                'alignment_score': chunk.alignment_score,
                'mt_words': [
                    {
                        'text': w.text,
                        'start': w.start,
                        'end': w.end,
                        'confidence': w.confidence
                    }
                    for w in chunk.mt_words
                ]
            }
            chunks_dict.append(chunk_dict)
        results_json['chunks'] = chunks_dict
        
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description='Align audio with transcripts')
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Base data directory')
    parser.add_argument('--model', type=str, default='base',
                        help='Whisper model to use (base, small, medium, large, large-v2)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--chunk-duration', type=float, default=30.0,
                        help='Target chunk duration in seconds')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of talks to process')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Directory to save alignment results')
    parser.add_argument('--talk-list', type=Path, default=None,
                        help='JSON file with talk list from scraper')
    
    args = parser.parse_args()
    
    # Set default output directory
    if args.output_dir is None:
        args.output_dir = args.data_dir / 'alignments'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize aligner
    aligner = WhisperAligner(model_name=args.model, device=args.device)
    
    # Find audio-transcript pairs
    pairs = []
    
    if args.talk_list:
        # Load from talk list
        with open(args.talk_list, 'r') as f:
            talks = json.load(f)
            
        for talk in talks:
            if 'audio_path' in talk and 'transcript_path' in talk:
                audio_path = Path(talk['audio_path'])
                transcript_path = Path(talk['transcript_path'])
                if audio_path.exists() and transcript_path.exists():
                    pairs.append((audio_path, transcript_path))
    else:
        # Find pairs manually
        audio_dir = args.data_dir / 'audio'
        transcript_dir = args.data_dir / 'transcripts'
        
        if audio_dir.exists():
            for audio_file in audio_dir.glob('*.mp3'):
                # Look for matching transcript
                base_name = audio_file.stem
                transcript_file = transcript_dir / f"{base_name}.txt"
                if transcript_file.exists():
                    pairs.append((audio_file, transcript_file))
                    
    print(f"Found {len(pairs)} audio-transcript pairs")
    
    if args.limit:
        pairs = pairs[:args.limit]
        
    # Process each pair
    results = []
    for audio_path, transcript_path in tqdm(pairs, desc="Aligning talks"):
        try:
            result = aligner.process_talk(
                audio_path, 
                transcript_path,
                chunk_duration=args.chunk_duration
            )
            
            # Save individual result
            output_name = audio_path.stem + '_alignment.json'
            output_path = args.output_dir / output_name
            save_alignment_results(result, output_path)
            
            # Add summary to results
            results.append({
                'audio_path': str(audio_path),
                'transcript_path': str(transcript_path),
                'alignment_file': str(output_path),
                'duration': result['duration'],
                'n_chunks': result['n_chunks'],
                'avg_alignment_score': result['avg_alignment_score']
            })
            
        except Exception as e:
            print(f"Error processing {audio_path.name}: {e}")
            results.append({
                'audio_path': str(audio_path),
                'transcript_path': str(transcript_path),
                'error': str(e)
            })
            
    # Save summary
    summary_path = args.output_dir / 'alignment_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
        
    # Print statistics
    successful = [r for r in results if 'error' not in r]
    print(f"\nAlignment complete:")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed: {len(results) - len(successful)}")
    
    if successful:
        avg_score = sum(r['avg_alignment_score'] for r in successful) / len(successful)
        total_chunks = sum(r['n_chunks'] for r in successful)
        print(f"  Average alignment score: {avg_score:.3f}")
        print(f"  Total chunks created: {total_chunks}")


if __name__ == "__main__":
    main()