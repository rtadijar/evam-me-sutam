# Project Setup and Environment Configuration

**Date**: 2025-07-31

## Overview

This document describes the initial setup of the evam-me-sutam project for fine-tuning Whisper on Wat Metta dhamma talks. The project uses modern Python tooling with `uv` package manager for dependency management.

## Environment Setup

### Package Manager
- Using `uv` for fast, reliable dependency management
- Python requirement: >=3.10 (to ensure compatibility with all ML libraries)

### Key Dependencies
1. **ASR/ML Libraries**:
   - `openai-whisper`: Core Whisper model and utilities
   - `transformers`: HuggingFace transformers for fine-tuning
   - `torch`, `torchaudio`: PyTorch for model training
   - `datasets`: HuggingFace datasets library
   - `accelerate`: Distributed training support

2. **Audio Processing**:
   - `librosa`: Audio analysis and processing
   - `soundfile`: Audio file I/O
   - `pydub`: Audio manipulation

3. **Web Scraping**:
   - `beautifulsoup4`: HTML parsing
   - `requests`, `httpx`: HTTP clients

4. **Text Processing**:
   - `nltk`: Natural language processing
   - `pyspellchecker`: Spell checking for term filtering
   - `pyenchant`: Advanced spell checking
   - `python-Levenshtein`: String similarity

5. **Alignment**:
   - `dtw-python`: Dynamic Time Warping for text alignment

6. **Utilities**:
   - `pandas`, `numpy`: Data manipulation
   - `matplotlib`, `seaborn`: Visualization
   - `tqdm`: Progress bars
   - `tabulate`: Table formatting

### Development Tools
- `pytest`: Testing framework
- `black`: Code formatting
- `ruff`: Fast Python linter
- `mypy`: Static type checking
- `jupyter`, `ipython`: Interactive development

## Project Structure

```
evam-me-sutam/
├── src/
│   ├── scraping/       # Web scraping modules
│   ├── alignment/      # Audio-text alignment
│   ├── filtering/      # Term filtering utilities
│   ├── formatting/     # Dataset formatting for training
│   ├── inspection/     # Data inspection and statistics
│   └── utils/          # Shared utilities
├── data/
│   ├── audio/          # Downloaded audio files
│   ├── transcripts/    # Ground truth transcripts
│   ├── alignments/     # Alignment results
│   ├── filtered/       # Filtered chunks
│   ├── datasets/       # Formatted training datasets
│   └── figures/        # Visualization outputs
├── journal/            # Implementation documentation
└── pyproject.toml      # Project configuration
```

## Configuration Decisions

1. **Whisper Model**: Using `whisper-large-v2` as the base model for fine-tuning
2. **Audio Format**: Standardizing on 16kHz mono audio (Whisper's expected format)
3. **Chunk Duration**: 30-second chunks with 2-second overlap for training
4. **Python Version**: Minimum 3.10 for compatibility with all dependencies

## Installation

```bash
# Install dependencies
uv sync

# Run any module
uv run python src/scraping/scrape_talks.py --test
```

## Next Steps

1. Implement web scraper for dhammatalks.org
2. Create audio-text alignment pipeline
3. Build term filtering system
4. Format data for HuggingFace training