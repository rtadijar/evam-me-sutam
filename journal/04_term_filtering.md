# Term Filtering Implementation

**Date**: 2025-07-31

## Overview

The filtering module (`src/filtering/`) identifies and indexes uncommon Buddhist terms in transcripts. This allows us to create a training dataset focused on chunks containing Pali, Thai, and technical Buddhist vocabulary that Whisper typically struggles with.

## Key Components

### TermFilter Class

Located in `src/filtering/term_filter.py`, this class handles term identification and filtering.

#### Core Methods:

1. **`find_uncommon_terms(text, chunk_id)`**:
   - Tokenizes text using NLTK
   - Identifies non-English words
   - Extracts context around each term

2. **`analyze_transcript(transcript_path)`**:
   - Processes entire transcript
   - Groups occurrences by normalized term
   - Categorizes terms (Pali, Thai, technical)

3. **`build_term_index(transcript_dir)`**:
   - Creates global index across all transcripts
   - Tracks frequency and categories
   - Generates statistics

4. **`filter_chunks_by_term_density(chunks, min_terms)`**:
   - Filters chunks based on uncommon term count
   - Adds term metadata to chunks

### Term Categories

1. **Pali Terms**: Identified by:
   - Known term list (dhamma, dukkha, anicca, etc.)
   - Common endings (-ati, -ana, -aya, -dhamma)
   - Double consonants (kk, tt, nn, etc.)

2. **Thai Terms**: 
   - Titles and honorifics (Ajaan, Luang Por, etc.)
   - Monastery terms (Wat)

3. **Technical Terms**:
   - Buddhist concepts in English
   - Specialized vocabulary

### Data Structures

#### TermOccurrence
```python
@dataclass
class TermOccurrence:
    term: str
    context: str
    position: int
    chunk_id: Optional[str]
```

#### UncommonTerm
```python
@dataclass
class UncommonTerm:
    term: str
    normalized_term: str
    occurrences: List[TermOccurrence]
    frequency: int
    is_pali: bool
    is_thai: bool
    is_technical: bool
```

## Filtering Algorithm

1. **Word Identification**:
   - Use enchant/pyspellchecker for English word detection
   - Words not in dictionary are candidates

2. **Pattern Matching**:
   - Check against known Buddhist terms
   - Apply Pali/Thai pattern rules
   - Consider context

3. **Density Calculation**:
   - Count unique uncommon terms per chunk
   - Filter chunks with >= 2 uncommon terms

## Design Decisions

1. **Multiple Spell Checkers**: enchant preferred, pyspellchecker as fallback
2. **Context Window**: 50 characters around term for context
3. **Normalization**: Lowercase for matching, preserve original case
4. **Minimum Terms**: 2 uncommon terms per chunk for training relevance

## Usage

```bash
# Build term index
uv run python src/filtering/filter_chunks.py \
    --build-index \
    --transcript-dir data/transcripts

# Filter chunks
uv run python src/filtering/filter_chunks.py \
    --alignment-dir data/alignments \
    --min-terms 2
```

## Term Index Output

The term index JSON contains:
```json
{
  "dhamma": {
    "term": "Dhamma",
    "normalized": "dhamma",
    "frequency": 245,
    "is_pali": true,
    "is_technical": true,
    "sample_contexts": [...]
  }
}
```

## Seed Vocabulary

Initial list includes ~60 common Buddhist terms:
- Core concepts: dhamma, dukkha, anicca, anatta
- Meditation: jhana, samadhi, vipassana
- Community: bhikkhu, sangha, ajaan
- Practices: metta, sila, dana

## Statistics Example

From typical Wat Metta transcripts:
- 500-1000 unique uncommon terms
- Pali terms: ~40%
- Thai terms: ~10%
- Technical terms: ~30%
- Other: ~20%

## Future Improvements

1. Custom dictionary support for validated terms
2. Compound term detection (e.g., "anapana-sati")
3. Context-based classification
4. Frequency-based importance scoring
5. Support for romanization variations