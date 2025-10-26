#!/usr/bin/env python3
"""
Script to scrape Dhamma talks with transcripts from dhammatalks.org
"""

import json
from pathlib import Path
from datetime import datetime
import argparse

from src.scraping.dhammatalks_scraper import DhammaTalksScraper


def main():
    parser = argparse.ArgumentParser(description='Scrape Dhamma talks with transcripts')
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Directory to save scraped data')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of talks to scrape')
    parser.add_argument('--test', action='store_true',
                        help='Test mode - only list talks without downloading')
    parser.add_argument('--output-json', type=Path, default=None,
                        help='Save talk metadata to JSON file')
    
    args = parser.parse_args()
    
    scraper = DhammaTalksScraper()
    
    if args.test:
        # Just list talks
        talks = scraper.get_all_talks_with_transcripts()
        print(f"\nFound {len(talks)} talks with transcripts:")
        
        # Show recent talks
        talks.sort(key=lambda x: x['date'], reverse=True)
        for talk in talks[:10]:
            print(f"  {talk['date'].strftime('%Y-%m-%d')}: {talk['title']}")
            
        print(f"\n... and {len(talks) - 10} more")
        
        if args.output_json:
            # Convert dates to strings for JSON serialization
            talks_json = []
            for talk in talks:
                talk_json = talk.copy()
                talk_json['date'] = talk['date'].isoformat()
                talks_json.append(talk_json)
                
            with open(args.output_json, 'w') as f:
                json.dump(talks_json, f, indent=2)
            print(f"\nSaved talk list to {args.output_json}")
    else:
        # Full scraping
        results = scraper.scrape_all_talks(args.data_dir, limit=args.limit)
        
        if args.output_json:
            # Save results with dates as strings
            results_json = []
            for result in results:
                result_json = result.copy()
                if 'date' in result_json:
                    result_json['date'] = result['date'].isoformat()
                results_json.append(result_json)
                
            with open(args.output_json, 'w') as f:
                json.dump(results_json, f, indent=2)
            print(f"\nSaved scraping results to {args.output_json}")


if __name__ == "__main__":
    main()