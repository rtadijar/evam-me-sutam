#!/usr/bin/env python3
"""
Script to filter aligned chunks based on uncommon term density.
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Set

from tqdm import tqdm
from term_filter import TermFilter


def generate_chunk_id(source_file: str, chunk_idx: int) -> str:
    """Generate unique chunk identifier from source file and chunk index."""
    talk_name = source_file.replace('_alignment.json', '')
    return f"{talk_name}::{chunk_idx}"


def main():
    parser = argparse.ArgumentParser(description='Filter chunks by term density')
    parser.add_argument('--alignment-dir', type=Path, default=Path('data/alignments'),
                        help='Directory containing alignment files')
    parser.add_argument('--output-dir', type=Path, default=Path('data/filtered'),
                        help='Directory to save filtered results')
    parser.add_argument('--min-terms', type=int, default=2,
                        help='Minimum uncommon terms per chunk')
    parser.add_argument('--transcript-dir', type=Path, default=Path('data/transcripts'),
                        help='Directory with transcripts for building term index')
    parser.add_argument('--build-index', action='store_true',
                        help='Build and save term index')
    parser.add_argument('--custom-dict', type=Path, default=None,
                        help='Path to custom dictionary file')
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize filter
    print("Initializing term filter...")
    term_filter = TermFilter(custom_dict_path=args.custom_dict)
    
    # Build term index if requested
    if args.build_index and args.transcript_dir.exists():
        print("Building term index...")
        term_index = term_filter.build_term_index(args.transcript_dir)
        
        # Save index
        index_path = args.output_dir / 'term_index.json'
        term_filter.save_term_index(term_index, index_path)
        
        # Calculate statistics
        pali_terms = sum(1 for t in term_index.values() if t.is_pali)
        thai_terms = sum(1 for t in term_index.values() if t.is_thai)
        technical_terms = sum(1 for t in term_index.values() if t.is_technical)
        
        # Sort terms by frequency
        sorted_terms = sorted(term_index.values(), 
                            key=lambda t: t.frequency, 
                            reverse=True)
        
        # Save statistics to file
        stats = {
            'total_terms': len(term_index),
            'pali_terms': pali_terms,
            'thai_terms': thai_terms,
            'technical_terms': technical_terms,
            'top_20_terms': [
                {'term': t.term, 'frequency': t.frequency, 'is_pali': t.is_pali, 
                 'is_thai': t.is_thai, 'is_technical': t.is_technical}
                for t in sorted_terms[:20]
            ]
        }
        
        stats_path = args.output_dir / 'term_statistics.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"Saved term index ({len(term_index)} terms) and statistics to {args.output_dir}")
    
    # Build term-to-chunks index
    if args.alignment_dir.exists():
        alignment_files = list(args.alignment_dir.glob('*_alignment.json'))
        print(f"\nProcessing {len(alignment_files)} alignment files...")
        
        term_to_chunks = {}  # term -> list of chunk_ids where it appears
        chunks_with_any_terms = set()  # chunks with >= 1 uncommon term
        chunks_with_min_terms = set()  # chunks with >= min_terms
        total_chunks = 0
        
        for alignment_file in tqdm(alignment_files, desc="Building term-chunk index"):
            # Skip summary file
            if alignment_file.name == 'alignment_summary.json':
                continue
                
            # Load alignment data
            with open(alignment_file, 'r', encoding='utf-8') as f:
                alignment_data = json.load(f)
            
            if 'chunks' not in alignment_data:
                continue
                
            # Process chunks
            chunks = alignment_data['chunks']
            total_chunks += len(chunks)
            
            for idx, chunk in enumerate(chunks):
                gt_text = chunk.get('gt_text', '')
                occurrences = term_filter.find_uncommon_terms(gt_text)
                
                chunk_id = generate_chunk_id(alignment_file.name, idx)
                chunk_terms = set()
                
                # Map each term to this chunk (include ALL chunks with any terms)
                for occ in occurrences:
                    term_norm = occ.term.lower()
                    chunk_terms.add(term_norm)
                    
                    if term_norm not in term_to_chunks:
                        term_to_chunks[term_norm] = []
                    term_to_chunks[term_norm].append(chunk_id)
                
                # Track chunks by term count
                if len(chunk_terms) >= 1:
                    chunks_with_any_terms.add(chunk_id)
                if len(chunk_terms) >= args.min_terms:
                    chunks_with_min_terms.add(chunk_id)
        
        # Save term-to-chunks index
        term_chunk_index = {
            'term_to_chunks': {
                term: sorted(list(set(chunks)))  # Remove duplicates and sort
                for term, chunks in term_to_chunks.items()
            },
            'summary': {
                'total_terms': len(term_to_chunks),
                'total_chunks': total_chunks,
                'chunks_with_any_terms': len(chunks_with_any_terms),
                'chunks_with_min_terms': len(chunks_with_min_terms),
                'any_terms_rate': len(chunks_with_any_terms) / total_chunks if total_chunks > 0 else 0,
                'min_terms_rate': len(chunks_with_min_terms) / total_chunks if total_chunks > 0 else 0,
                'min_terms_threshold': args.min_terms
            }
        }
        
        chunk_index_path = args.output_dir / 'term_chunk_index.json'
        with open(chunk_index_path, 'w', encoding='utf-8') as f:
            json.dump(term_chunk_index, f, indent=2, ensure_ascii=False)
        
        print(f"Built index: {len(term_to_chunks)} terms -> chunks")
        print(f"Chunks with ≥1 term: {len(chunks_with_any_terms)}/{total_chunks} ({len(chunks_with_any_terms)/total_chunks*100:.1f}%)")
        print(f"Chunks with ≥{args.min_terms} terms: {len(chunks_with_min_terms)}/{total_chunks} ({len(chunks_with_min_terms)/total_chunks*100:.1f}%)")
        print(f"Saved term-chunk index to {chunk_index_path}")


if __name__ == "__main__":
    main()