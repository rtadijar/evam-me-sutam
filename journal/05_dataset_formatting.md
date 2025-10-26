# Dataset Formatting Implementation

**Date**: 2025-07-31

## Overview

The formatting module (`src/formatting/`) converts filtered audio-text chunks into HuggingFace datasets ready for Whisper fine-tuning. It handles audio extraction, feature computation, and proper formatting for the Seq2SeqTrainer.

## Key Components

### WhisperDatasetFormatter Class

Located in `src/formatting/dataset_formatter.py`, this class manages dataset creation.

#### Core Methods:

1. **`extract_audio_chunk(audio_path, start, end, output_path)`**:
   - Extracts time-bounded audio segments
   - Resamples to 16kHz mono
   - Saves as WAV files

2. **`prepare_dataset_entry(chunk, audio_chunk_path)`**:
   - Loads audio chunk
   - Computes log-Mel spectrogram features
   - Tokenizes ground truth text
   - Creates dataset entry dict

3. **`format_chunks_to_dataset(chunks_file, audio_dir, output_dir)`**:
   - Processes all chunks
   - Extracts audio segments
   - Creates HuggingFace Dataset

4. **`create_train_val_test_datasets()`**:
   - Handles dataset splits
   - Returns DatasetDict

### Data Collator

Custom collator for dynamic padding:
```python
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int
    
    def __call__(self, features):
        # Separate input features and labels
        # Pad dynamically
        # Replace padding with -100 for loss masking
```

## Dataset Format

Each dataset entry contains:
```python
{
    'audio': {'array': np.array, 'sampling_rate': 16000},
    'input_features': log_mel_spectrogram,  # Shape: (80, 3000)
    'labels': tokenized_text_ids,           # List[int]
    'text': ground_truth_text,              # String
    'duration': audio_duration_seconds,     # Float
    'alignment_score': alignment_quality,   # Float
    'uncommon_terms': ['term1', 'term2'],  # List[str]
    'chunk_id': 'chunk_000001',            # String
    'source_file': 'talk_alignment.json'   # String
}
```

## Feature Extraction

1. **Audio Processing**:
   - Load at 16kHz (Whisper's expected rate)
   - Convert to mono
   - Extract chunk based on timestamps

2. **Log-Mel Spectrogram**:
   - 80 mel bins
   - 30-second windows → 3000 frames
   - Computed by WhisperFeatureExtractor

3. **Text Tokenization**:
   - Uses Whisper's tokenizer
   - Includes special tokens
   - Language-specific tokenization

## Design Decisions

1. **Chunk Storage**: Save audio chunks as separate files for efficiency
2. **Feature Computation**: On-the-fly during dataset creation
3. **Metadata Preservation**: Keep alignment scores and term info
4. **Error Handling**: Skip failed chunks, log errors

## Usage

```bash
# Format single file
uv run python src/formatting/format_dataset.py \
    --single-file data/filtered/filtered_chunks.json \
    --audio-dir data/audio

# Format train/val/test splits
uv run python src/formatting/format_dataset.py \
    --filtered-dir data/filtered \
    --audio-dir data/audio \
    --output-dir data/datasets
```

## Output Structure

```
data/datasets/
├── train/
│   ├── audio_chunks/
│   │   ├── chunk_000000.wav
│   │   └── ...
│   └── dataset_info.json
├── validation/
│   └── ...
├── test/
│   └── ...
└── dataset_dict.json
```

## Memory Optimization

- Process chunks individually
- Use memory-mapped datasets
- Lazy loading for audio files
- Efficient numpy arrays

## Integration with Training

The formatted dataset is ready for use with HuggingFace's Seq2SeqTrainer:
```python
from transformers import Seq2SeqTrainer

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict['train'],
    eval_dataset=dataset_dict['validation'],
    data_collator=formatter.get_data_collator(),
    tokenizer=processor.feature_extractor,
)
```

## Future Improvements

1. Multi-GPU dataset sharding
2. On-the-fly augmentation
3. Cached feature extraction
4. Streaming dataset support
5. Better error recovery