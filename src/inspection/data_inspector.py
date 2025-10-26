"""
Data inspection utilities for the Wat Metta transcription project.

This module provides tools to inspect and visualize statistics about
scraped talks, alignments, terms, and dataset quality.
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from typing import dict, list, Optional, tuple
from datetime import datetime
from collections import Counter, defaultdict

import numpy as np
from tabulate import tabulate


class DataInspector:
    def __init__(self, data_dir: Path = Path('data')):
        """Initialize data inspector with base data directory."""
        self.data_dir = data_dir
        self.figures_dir = data_dir / 'figures'
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
    def inspect_scraped_talks(self, talks_json: Path) -> dict:
        """
        Inspect scraped talks metadata.
        
        Args:
            talks_json: Path to talks metadata JSON
            
        Returns:
            Statistics dictionary
        """
        with open(talks_json, 'r') as f:
            talks = json.load(f)
            
        # Convert date strings to datetime if needed
        for talk in talks:
            if isinstance(talk.get('date'), str):
                talk['date'] = datetime.fromisoformat(talk['date'])
                
        # Calculate statistics
        stats = {
            'total_talks': len(talks),
            'date_range': {
                'earliest': min(t['date'] for t in talks).strftime('%Y-%m-%d'),
                'latest': max(t['date'] for t in talks).strftime('%Y-%m-%d')
            },
            'by_year': defaultdict(int),
            'by_status': Counter(t.get('status', 'unknown') for t in talks)
        }
        
        # Count by year
        for talk in talks:
            year = talk['date'].year
            stats['by_year'][year] += 1
            
        # Create visualizations
        self._plot_talks_by_year(dict(stats['by_year']))
        self._plot_scraping_status(dict(stats['by_status']))
        
        return stats
        
    def inspect_alignments(self, alignment_dir: Path) -> dict:
        """
        Inspect alignment results.
        
        Args:
            alignment_dir: Directory containing alignment files
            
        Returns:
            Statistics dictionary
        """
        alignment_files = list(alignment_dir.glob('*_alignment.json'))
        
        all_scores = []
        all_durations = []
        all_chunks = []
        
        for file in alignment_files:
            if file.name == 'alignment_summary.json':
                continue
                
            with open(file, 'r') as f:
                data = json.load(f)
                
            if 'avg_alignment_score' in data:
                all_scores.append(data['avg_alignment_score'])
            if 'duration' in data:
                all_durations.append(data['duration'])
            if 'n_chunks' in data:
                all_chunks.append(data['n_chunks'])
                
        stats = {
            'total_alignments': len(alignment_files),
            'alignment_scores': {
                'mean': np.mean(all_scores) if all_scores else 0,
                'std': np.std(all_scores) if all_scores else 0,
                'min': min(all_scores) if all_scores else 0,
                'max': max(all_scores) if all_scores else 0
            },
            'durations': {
                'total_hours': sum(all_durations) / 3600 if all_durations else 0,
                'mean_minutes': np.mean(all_durations) / 60 if all_durations else 0
            },
            'chunks': {
                'total': sum(all_chunks),
                'mean_per_talk': np.mean(all_chunks) if all_chunks else 0
            }
        }
        
        # Create visualizations
        if all_scores:
            self._plot_alignment_scores(all_scores)
            
        return stats
        
    def inspect_term_index(self, term_index_path: Path) -> dict:
        """
        Inspect term index.
        
        Args:
            term_index_path: Path to term index JSON
            
        Returns:
            Statistics dictionary
        """
        with open(term_index_path, 'r') as f:
            term_index = json.load(f)
            
        # Categorize terms
        pali_terms = []
        thai_terms = []
        technical_terms = []
        other_terms = []
        
        for term, info in term_index.items():
            if info['is_pali']:
                pali_terms.append((term, info['frequency']))
            elif info['is_thai']:
                thai_terms.append((term, info['frequency']))
            elif info['is_technical']:
                technical_terms.append((term, info['frequency']))
            else:
                other_terms.append((term, info['frequency']))
                
        stats = {
            'total_terms': len(term_index),
            'by_category': {
                'pali': len(pali_terms),
                'thai': len(thai_terms),
                'technical': len(technical_terms),
                'other': len(other_terms)
            },
            'top_terms': {
                'pali': sorted(pali_terms, key=lambda x: x[1], reverse=True)[:10],
                'thai': sorted(thai_terms, key=lambda x: x[1], reverse=True)[:10],
                'technical': sorted(technical_terms, key=lambda x: x[1], reverse=True)[:10],
                'all': sorted([(k, v['frequency']) for k, v in term_index.items()], 
                            key=lambda x: x[1], reverse=True)[:20]
            }
        }
        
        # Create visualizations
        self._plot_term_categories(stats['by_category'])
        self._plot_top_terms(stats['top_terms']['all'][:15])
        
        return stats
        
    def inspect_filtered_chunks(self, chunks_file: Path) -> dict:
        """
        Inspect filtered chunks.
        
        Args:
            chunks_file: Path to filtered chunks JSON
            
        Returns:
            Statistics dictionary
        """
        with open(chunks_file, 'r') as f:
            chunks = json.load(f)
            
        # Analyze chunks
        term_counts = [len(c.get('uncommon_terms', [])) for c in chunks]
        alignment_scores = [c.get('alignment_score', 0) for c in chunks]
        
        stats = {
            'total_chunks': len(chunks),
            'term_density': {
                'mean': np.mean(term_counts) if term_counts else 0,
                'std': np.std(term_counts) if term_counts else 0,
                'distribution': Counter(term_counts)
            },
            'alignment_quality': {
                'mean': np.mean(alignment_scores) if alignment_scores else 0,
                'std': np.std(alignment_scores) if alignment_scores else 0
            }
        }
        
        # Create visualizations
        if term_counts:
            self._plot_term_density_distribution(term_counts)
            
        return stats
        
    def generate_report(self, output_path: Path):
        """Generate comprehensive inspection report."""
        report = []
        report.append("# Wat Metta Transcription Project - Data Inspection Report")
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Scraped talks
        talks_json = self.data_dir / 'talk_list.json'
        if talks_json.exists():
            report.append("## Scraped Talks")
            stats = self.inspect_scraped_talks(talks_json)
            report.append(f"- Total talks: {stats['total_talks']}")
            report.append(f"- Date range: {stats['date_range']['earliest']} to {stats['date_range']['latest']}")
            report.append("\n### Talks by Year")
            year_table = [[year, count] for year, count in sorted(stats['by_year'].items())]
            report.append(tabulate(year_table, headers=['Year', 'Count'], tablefmt='pipe'))
            report.append("")
            
        # Alignments
        alignment_dir = self.data_dir / 'alignments'
        if alignment_dir.exists():
            report.append("## Alignment Results")
            stats = self.inspect_alignments(alignment_dir)
            report.append(f"- Total alignments: {stats['total_alignments']}")
            report.append(f"- Total audio hours: {stats['durations']['total_hours']:.1f}")
            report.append(f"- Mean alignment score: {stats['alignment_scores']['mean']:.3f}")
            report.append(f"- Total chunks: {stats['chunks']['total']}")
            report.append("")
            
        # Term index
        term_index_path = self.data_dir / 'filtered' / 'term_index.json'
        if term_index_path.exists():
            report.append("## Term Analysis")
            stats = self.inspect_term_index(term_index_path)
            report.append(f"- Total unique terms: {stats['total_terms']}")
            report.append("\n### Terms by Category")
            cat_table = [[cat, count] for cat, count in stats['by_category'].items()]
            report.append(tabulate(cat_table, headers=['Category', 'Count'], tablefmt='pipe'))
            report.append("\n### Top 10 Terms")
            term_table = [[term, freq] for term, freq in stats['top_terms']['all'][:10]]
            report.append(tabulate(term_table, headers=['Term', 'Frequency'], tablefmt='pipe'))
            report.append("")
            
        # Filtered chunks
        chunks_file = self.data_dir / 'filtered' / 'filtered_chunks.json'
        if chunks_file.exists():
            report.append("## Filtered Chunks")
            stats = self.inspect_filtered_chunks(chunks_file)
            report.append(f"- Total chunks: {stats['total_chunks']}")
            report.append(f"- Mean terms per chunk: {stats['term_density']['mean']:.2f}")
            report.append("")
            
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
            
        print(f"Report saved to {output_path}")
        
    # Visualization methods
    def _plot_talks_by_year(self, year_counts: dict):
        """Plot talks by year histogram."""
        plt.figure(figsize=(10, 6))
        years = sorted(year_counts.keys())
        counts = [year_counts[y] for y in years]
        
        plt.bar(years, counts)
        plt.xlabel('Year')
        plt.ylabel('Number of Talks')
        plt.title('Dhamma Talks by Year')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'talks_by_year.png')
        plt.close()
        
    def _plot_scraping_status(self, status_counts: dict):
        """Plot scraping status pie chart."""
        plt.figure(figsize=(8, 8))
        plt.pie(status_counts.values(), labels=status_counts.keys(), autopct='%1.1f%%')
        plt.title('Scraping Status Distribution')
        plt.savefig(self.figures_dir / 'scraping_status.png')
        plt.close()
        
    def _plot_alignment_scores(self, scores: list[float]):
        """Plot alignment score distribution."""
        plt.figure(figsize=(10, 6))
        plt.hist(scores, bins=30, edgecolor='black')
        plt.xlabel('Alignment Score')
        plt.ylabel('Count')
        plt.title('Distribution of Alignment Scores')
        plt.axvline(np.mean(scores), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(scores):.3f}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'alignment_scores.png')
        plt.close()
        
    def _plot_term_categories(self, category_counts: dict):
        """Plot term categories bar chart."""
        plt.figure(figsize=(8, 6))
        categories = list(category_counts.keys())
        counts = list(category_counts.values())
        
        plt.bar(categories, counts)
        plt.xlabel('Term Category')
        plt.ylabel('Count')
        plt.title('Uncommon Terms by Category')
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'term_categories.png')
        plt.close()
        
    def _plot_top_terms(self, top_terms: list[tuple[str, int]]):
        """Plot top terms horizontal bar chart."""
        plt.figure(figsize=(10, 8))
        terms = [t[0] for t in top_terms]
        freqs = [t[1] for t in top_terms]
        
        y_pos = np.arange(len(terms))
        plt.barh(y_pos, freqs)
        plt.yticks(y_pos, terms)
        plt.xlabel('Frequency')
        plt.title('Top 15 Most Frequent Uncommon Terms')
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'top_terms.png')
        plt.close()
        
    def _plot_term_density_distribution(self, term_counts: list[int]):
        """Plot term density distribution."""
        plt.figure(figsize=(10, 6))
        plt.hist(term_counts, bins=range(max(term_counts) + 2), 
                align='left', edgecolor='black')
        plt.xlabel('Number of Uncommon Terms per Chunk')
        plt.ylabel('Count')
        plt.title('Distribution of Uncommon Terms per Chunk')
        plt.xticks(range(max(term_counts) + 1))
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'term_density.png')
        plt.close()


if __name__ == "__main__":
    # Example usage
    inspector = DataInspector()
    print("Data inspector initialized")