# Web Scraping Implementation

**Date**: 2025-07-31

## Overview

The web scraping module (`src/scraping/`) handles downloading dhamma talks and their transcripts from dhammatalks.org. The scraper is designed to be respectful of the server and only downloads talks that have associated human transcriptions.

## Key Components

### DhammaTalksScraper Class

Located in `src/scraping/dhammatalks_scraper.py`, this is the main scraping class.

#### Methods:
1. **`get_all_talks_with_transcripts()`**: Parses the evening talks page to find all talks with transcripts
2. **`get_transcript(talk_url)`**: Extracts transcript text from a talk page
3. **`download_audio(mp3_url, output_path)`**: Downloads MP3 files with progress bar
4. **`scrape_all_talks(data_dir, limit)`**: Main method to scrape talks and transcripts

### URL Structure Analysis

The dhammatalks.org site has a consistent structure:
- Base URL: `https://www.dhammatalks.org/audio/evening/`
- Talk pages: `/audio/evening/YEAR/YYMMDD-talk-title.html`
- MP3 files: `/Archive/yYYYY/YYMMDD_Talk_Title.mp3`

Transcripts are indicated by "view transcript" in link titles.

### Transcript Detection

The scraper handles multiple transcript formats:
1. Full transcript on the talk page
2. Excerpt with link to full transcript
3. Transcript in article/main content area

### Data Storage

Downloaded data is organized as:
```
data/
├── audio/
│   └── YYMMDD_talk-title.mp3
├── transcripts/
│   └── YYMMDD_talk-title.txt
└── talk_list.json  # Metadata for all talks
```

## Design Decisions

1. **Respectful Scraping**: 
   - User-Agent header identifies the scraper
   - 1-second delay between requests
   - Caching to avoid re-downloading

2. **Error Handling**:
   - Graceful handling of missing transcripts
   - Retry logic for network errors
   - Status tracking for each talk

3. **Metadata Storage**:
   - Each talk's metadata includes date, title, URLs, and status
   - JSON format for easy processing

## Usage

```bash
# Test mode - list talks without downloading
uv run python src/scraping/scrape_talks.py --test

# Download talks with limit
uv run python src/scraping/scrape_talks.py --limit 10

# Save metadata
uv run python src/scraping/scrape_talks.py --test --output-json data/talk_list.json
```

## Statistics

From initial testing:
- Found 87 talks with transcripts (as of 2025-07-31)
- Date range: Multiple years of dhamma talks
- Most recent talks from July 2025

## Challenges and Solutions

1. **Variable HTML Structure**: Used BeautifulSoup with flexible parsing strategies
2. **Date Parsing**: Handled both 20XX and 9X year formats
3. **Transcript Variations**: Implemented multiple detection methods

## Future Improvements

1. Add morning talk support (similar structure)
2. Implement incremental updates (only new talks)
3. Add retry mechanism for failed downloads
4. Support for downloading talk series