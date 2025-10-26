#!/usr/bin/env python3
"""
Script to inspect project data and generate reports.
"""

import argparse
from pathlib import Path

from data_inspector import DataInspector


def main():
    parser = argparse.ArgumentParser(description='Inspect project data')
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Base data directory')
    parser.add_argument('--output', type=Path, default=None,
                        help='Output path for report (default: data/inspection_report.md)')
    parser.add_argument('--component', type=str, choices=['talks', 'alignments', 'terms', 'chunks', 'all'],
                        default='all', help='Which component to inspect')
    
    args = parser.parse_args()
    
    # Set default output path
    if args.output is None:
        args.output = args.data_dir / 'inspection_report.md'
        
    # Initialize inspector
    inspector = DataInspector(data_dir=args.data_dir)
    
    print(f"Inspecting data in {args.data_dir}...")
    
    if args.component == 'all':
        # Generate full report
        inspector.generate_report(args.output)
    else:
        # Inspect specific component
        if args.component == 'talks':
            talks_json = args.data_dir / 'talk_list.json'
            if talks_json.exists():
                stats = inspector.inspect_scraped_talks(talks_json)
                print("\nScraped Talks Statistics:")
                print(f"  Total talks: {stats['total_talks']}")
                print(f"  Date range: {stats['date_range']['earliest']} to {stats['date_range']['latest']}")
                print("\n  Talks by year:")
                for year, count in sorted(stats['by_year'].items()):
                    print(f"    {year}: {count}")
            else:
                print(f"Talk list not found: {talks_json}")
                
        elif args.component == 'alignments':
            alignment_dir = args.data_dir / 'alignments'
            if alignment_dir.exists():
                stats = inspector.inspect_alignments(alignment_dir)
                print("\nAlignment Statistics:")
                print(f"  Total alignments: {stats['total_alignments']}")
                print(f"  Total audio hours: {stats['durations']['total_hours']:.1f}")
                print(f"  Mean alignment score: {stats['alignment_scores']['mean']:.3f}")
                print(f"  Total chunks: {stats['chunks']['total']}")
            else:
                print(f"Alignment directory not found: {alignment_dir}")
                
        elif args.component == 'terms':
            term_index_path = args.data_dir / 'filtered' / 'term_index.json'
            if term_index_path.exists():
                stats = inspector.inspect_term_index(term_index_path)
                print("\nTerm Statistics:")
                print(f"  Total unique terms: {stats['total_terms']}")
                print("\n  Terms by category:")
                for cat, count in stats['by_category'].items():
                    print(f"    {cat}: {count}")
                print("\n  Top 10 terms:")
                for term, freq in stats['top_terms']['all'][:10]:
                    print(f"    {term}: {freq}")
            else:
                print(f"Term index not found: {term_index_path}")
                
        elif args.component == 'chunks':
            chunks_file = args.data_dir / 'filtered' / 'filtered_chunks.json'
            if chunks_file.exists():
                stats = inspector.inspect_filtered_chunks(chunks_file)
                print("\nFiltered Chunks Statistics:")
                print(f"  Total chunks: {stats['total_chunks']}")
                print(f"  Mean terms per chunk: {stats['term_density']['mean']:.2f}")
                print(f"  Mean alignment score: {stats['alignment_quality']['mean']:.3f}")
            else:
                print(f"Filtered chunks not found: {chunks_file}")
    
    # Show figures directory
    figures_dir = args.data_dir / 'figures'
    if figures_dir.exists() and list(figures_dir.glob('*.png')):
        print(f"\nVisualization figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()