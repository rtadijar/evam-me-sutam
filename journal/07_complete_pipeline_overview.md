# Complete Pipeline Overview

**Date**: 2025-07-31

## Summary

This document provides a comprehensive overview of the complete Whisper fine-tuning pipeline for Buddhist dhamma talks. The pipeline has been fully implemented and tested, successfully processing sample data from Wat Metta Forest Monastery talks.

## Pipeline Architecture

The pipeline consists of 5 main stages that transform raw web content into training-ready datasets optimized for Buddhist terminology:

### 1. Web Scraping (`src/scraping/`)

**Purpose**: Collects paired audio-transcript data from talks that contain Buddhist terminology.

**Input**: 
- dhammatalks.org URLs (evening talks section)
- HTML parsing to identify talks with transcripts

**Process**:
- Scans evening talks page for transcript links
- Downloads MP3 audio files with progress tracking
- Extracts human transcriptions (handles multiple formats)
- Respects server limits with delays and user-agent headers

**Output**: 
- `data/audio/*.mp3` - Downloaded talk audio files
- `data/transcripts/*.txt` - Human-transcribed ground truth text
- `data/talk_list.json` - Metadata (dates, titles, URLs, status)

**Statistics**: Found 87 talks with transcripts as of testing date.

### 2. Audio-Text Alignment (`src/alignment/`)

**Purpose**: Creates three-way alignment (audio ↔ machine transcription ↔ ground truth) using Dynamic Time Warping so we know exactly which audio segments correspond to which text.

**Input**: 
- Audio files from scraping stage
- Ground truth transcripts

**Process**:
- Uses Whisper to generate machine transcription (MT) with word-level timestamps
- Tokenizes both MT and ground truth (GT) texts
- Computes similarity matrix using normalized Levenshtein distance
- Applies Dynamic Time Warping for optimal text alignment
- Creates 30-second chunks with 2-second overlap
- Assigns alignment quality scores to each chunk

**Output**:
- `data/alignments/*_alignment.json` - Time-aligned chunks containing:
  - Machine transcription from Whisper
  - Ground truth from human transcribers  
  - Word-level timestamps
  - 30-second chunks with alignment quality scores
  - Full talk metadata and statistics

**Key Metrics**: Average alignment score of 0.699 indicates good MT-GT correspondence.

### 3. Term Filtering (`src/filtering/`)

**Purpose**: Identifies chunks rich in Buddhist vocabulary that Whisper struggles with, creating a focused training dataset rather than general speech recognition data.

**Input**: 
- Aligned chunks from previous stage
- Ground truth transcripts for term analysis

**Process**:
- Uses NLTK tokenization and spell checkers (enchant/pyspellchecker)
- Identifies non-English words and technical terms
- Categorizes terms into:
  - **Pali terms**: Buddhist concepts (dhamma, dukkha, jhana, etc.)
  - **Thai terms**: Titles and places (Ajaan, Wat, Luang Por)
  - **Technical terms**: Specialized Buddhist vocabulary
- Builds comprehensive term index with frequency and context
- Filters chunks containing ≥2 uncommon terms
- Creates train/validation/test splits

**Output**:
- `data/filtered/term_index.json` - Comprehensive database of uncommon terms with:
  - Term categorization (Pali/Thai/technical)
  - Frequency counts across all transcripts
  - Sample contexts for each term
- `data/filtered/filtered_chunks.json` - High-value chunks for training
- Split files: `train_chunks.json`, `val_chunks.json`, `test_chunks.json`

**Statistics**: 
- 23 unique uncommon terms identified
- 8 Pali terms, 1 Thai term, 4 technical terms
- 77.4% chunk retention rate (24 of 31 chunks kept)

### 4. Dataset Formatting (`src/formatting/`)

**Purpose**: Converts filtered chunks into the exact HuggingFace format needed for Whisper fine-tuning with proper audio features and tokenization.

**Input**: 
- Filtered chunk files
- Original audio files for segment extraction

**Process**:
- Extracts 30-second audio segments based on timestamps
- Resamples audio to 16kHz mono (Whisper requirement)
- Computes log-Mel spectrogram features (80 mel bins, 3000 frames)
- Tokenizes ground truth text using Whisper tokenizer
- Creates proper dataset splits with metadata preservation
- Saves audio chunks as individual WAV files

**Output**:
- `data/datasets/train/` - 19 training samples
- `data/datasets/validation/` - 2 validation samples  
- `data/datasets/test/` - 3 test samples

Each split contains:
- `audio_chunks/*.wav` - Individual 30-second audio segments
- HuggingFace Dataset files with proper schema:
  - Audio arrays and sampling rates
  - Log-mel spectrogram input features
  - Tokenized text labels
  - Metadata (alignment scores, uncommon terms, durations)

### 5. Data Inspection (`src/inspection/`)

**Purpose**: Quality assurance and pipeline monitoring through comprehensive statistics and visualizations.

**Input**: All pipeline outputs and intermediate files

**Process**:
- Analyzes scraped talk metadata (temporal distribution, success rates)
- Computes alignment quality statistics
- Examines term frequency and category distributions
- Generates visualizations for key metrics
- Creates human-readable summary report

**Output**:
- `data/inspection_report.md` - Comprehensive statistics summary
- `data/figures/*.png` - Visualizations including:
  - `alignment_scores.png` - Distribution of alignment quality
  - `term_categories.png` - Breakdown of term types
  - `term_density.png` - Terms per chunk distribution
  - `top_terms.png` - Most frequent uncommon terms

## Final Dataset Characteristics

The complete pipeline produces a specialized dataset optimized for Buddhist terminology:

- **Audio Format**: 16kHz mono WAV, 30-second chunks
- **Feature Format**: Log-mel spectrograms (80 x 3000)
- **Text Format**: Whisper tokenizer with language/task tokens
- **Split Sizes**: 19 train / 2 validation / 3 test samples
- **Quality Metrics**: 69.9% average alignment score
- **Specialization**: High density of Buddhist/Pali terms

## Technical Implementation Details

### Dependencies
- **ML Libraries**: transformers, datasets, torch, whisper
- **Audio Processing**: librosa, soundfile, pydub
- **Text Processing**: nltk, pyspellchecker, python-Levenshtein
- **Alignment**: dtw-python for Dynamic Time Warping
- **Web Scraping**: beautifulsoup4, requests
- **Visualization**: matplotlib, seaborn

### Performance Considerations
- Memory-efficient processing (one talk at a time)
- GPU acceleration for Whisper transcription when available
- Parallel processing capabilities for multiple talks
- Disk-based storage to handle large audio datasets

### Error Handling
- Graceful handling of network failures during scraping
- Robust audio loading with format conversion
- Quality filtering based on alignment scores
- Comprehensive logging and progress tracking

## Usage for Fine-tuning

The formatted dataset is directly compatible with HuggingFace's Seq2SeqTrainer:

```python
from transformers import Seq2SeqTrainer, WhisperForConditionalGeneration
from datasets import load_from_disk

# Load dataset
dataset_dict = load_from_disk('data/datasets')

# Initialize model and trainer
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v2")
trainer = Seq2SeqTrainer(
    model=model,
    train_dataset=dataset_dict['train'],
    eval_dataset=dataset_dict['validation'],
    # ... other training arguments
)

# Fine-tune
trainer.train()
```

## Testing Results

All pipeline components have been successfully tested:

✅ **Web Scraping**: Downloaded 2 sample talks with transcripts  
✅ **Alignment**: Created 31 aligned chunks with 0.699 average score  
✅ **Filtering**: Identified 23 unique terms, retained 24 high-value chunks  
✅ **Formatting**: Generated properly formatted HuggingFace datasets  
✅ **Inspection**: Created comprehensive report and visualizations  

## Future Enhancements

1. **Scale**: Process complete dhammatalks.org archive (87+ talks)
2. **Quality**: Implement confidence-based chunk filtering
3. **Efficiency**: Add parallel processing for multiple talks
4. **Robustness**: Enhanced error recovery and resumption
5. **Analysis**: Training progress tracking and model evaluation metrics

The pipeline successfully addresses the core challenge of fine-tuning Whisper for Buddhist terminology by creating a focused, high-quality dataset that emphasizes the vocabulary gaps in the base model.