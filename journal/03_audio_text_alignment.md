# Audio-Text Alignment Implementation

**Date**: 2025-07-31

## Overview

The alignment module (`src/alignment/`) creates three-way alignments between audio files, machine transcriptions (MT), and ground truth (GT) transcriptions. This is crucial for creating training data that maps audio segments to their correct transcriptions.

## Key Components

### WhisperAligner Class

Located in `src/alignment/whisper_aligner.py`, this class handles the alignment process.

#### Core Methods:

1. **`transcribe_with_timestamps(audio_path)`**: 
   - Uses Whisper to generate MT with word-level timestamps
   - Returns full text and WordSegment objects with timing info

2. **`align_texts(mt_text, gt_text, mt_words)`**:
   - Uses Dynamic Time Warping (DTW) to align MT and GT texts
   - Computes similarity matrix using normalized Levenshtein distance
   - Returns alignment path and quality score

3. **`create_aligned_chunks(mt_text, gt_text, mt_words)`**:
   - Creates 30-second chunks with 2-second overlap
   - Maps aligned text segments to audio timestamps
   - Preserves alignment quality scores

### Data Structures

#### WordSegment
```python
@dataclass
class WordSegment:
    text: str
    start: float
    end: float
    confidence: Optional[float]
```

#### AlignedChunk
```python
@dataclass
class AlignedChunk:
    audio_start: float
    audio_end: float
    mt_text: str
    gt_text: str
    alignment_score: float
    mt_words: List[WordSegment]
```

## Alignment Algorithm

1. **Tokenization**: Both MT and GT are tokenized (preserving punctuation)
2. **Similarity Matrix**: Computed using normalized Levenshtein distance
3. **DTW Alignment**: Finds optimal alignment path between token sequences
4. **Chunk Creation**: Groups aligned tokens into time-based chunks

### Quality Scoring

Alignment quality is measured as:
```
score = 1.0 - (dtw_distance / path_length)
```

Higher scores indicate better alignment between MT and GT.

## Design Decisions

1. **Chunk Duration**: 30 seconds chosen to match Whisper's training window
2. **Overlap**: 2-second overlap ensures context continuity
3. **Token-based Alignment**: More robust than character-based for handling variations
4. **Quality Preservation**: Each chunk stores its alignment score for filtering

## Usage

```bash
# Align single talk
uv run python src/alignment/align_talks.py \
    --model base \
    --chunk-duration 30.0 \
    --limit 5

# Process all talks with large model
uv run python src/alignment/align_talks.py \
    --model large-v2 \
    --device cuda
```

## Output Format

Alignment results are saved as JSON files containing:
- Audio and transcript paths
- Full MT and GT texts
- Duration and chunk count
- Average alignment score
- Detailed chunk information

## Challenges and Solutions

1. **Memory Usage**: Process talks individually to avoid memory issues
2. **Token Mismatch**: Flexible matching allows partial token alignment
3. **Punctuation**: Kept as separate tokens for better alignment
4. **GPU Support**: Automatic device selection (CUDA if available)

## Performance Considerations

- Whisper transcription is the bottleneck (especially for large models)
- DTW alignment is relatively fast
- Chunk extraction is I/O bound

## Future Improvements

1. Parallel processing for multiple talks
2. Better handling of speaker annotations
3. Confidence-based filtering of chunks
4. Support for multi-speaker scenarios