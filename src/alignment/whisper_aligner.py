"""
Audio-text alignment module using Whisper timestamps and DTW.

This module provides utilities for:
1. Generating machine transcriptions (MT) with word-level timestamps
2. Aligning MT with ground truth (GT) transcriptions
3. Creating aligned chunks of audio-MT-GT for training
"""

import json
import re
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import whisper
import torch
from tqdm import tqdm


@dataclass
class WordSegment:
    """Represents a word with timing information."""
    text: str
    start: float
    end: float
    confidence: float | None = None


@dataclass
class AlignedChunk:
    """Represents an aligned chunk of audio, MT, and GT."""
    audio_start: float
    audio_end: float
    mt_text: str
    gt_text: str
    alignment_score: float
    mt_words: list[WordSegment]


class WhisperAligner:
    def __init__(self, model_name: str = "large-v2", device: str | None = None):
        """
        Initialize Whisper aligner.
        
        Args:
            model_name: Whisper model to use
            device: Device to run on (cuda/cpu)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
        print(f"Loading Whisper {model_name} on {device}...")
        self.model = whisper.load_model(model_name, device=device)
        self.device = device
        
    def transcribe_with_timestamps(self, audio_path: Path) -> tuple[str, list[WordSegment]]:
        """
        Transcribe audio with word-level timestamps.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            tuple of (full_text, word_segments)
        """
        # Transcribe with word timestamps
        result = self.model.transcribe(
            str(audio_path),
            word_timestamps=True,
            language="en",
            verbose=False
        )
        
        # Extract word segments
        word_segments = []
        for segment in result['segments']:
            if 'words' in segment:
                for word_info in segment['words']:
                    word_segments.append(WordSegment(
                        text=word_info['word'].strip(),
                        start=word_info['start'],
                        end=word_info['end'],
                        confidence=word_info.get('probability', None)
                    ))
                    
        full_text = result['text'].strip()
        return full_text, word_segments
        
    def _tokenize_text(self, text: str) -> list[str]:
        """Simple tokenization - can be improved with NLTK."""
        # Basic cleaning and tokenization
        import re
        # Keep punctuation as separate tokens for better alignment
        tokens = re.findall(r'\w+|[^\w\s]', text.lower())
        return tokens
        
    def _normalize_text(self, text: str) -> str:
        """Light text normalization."""
        import unicodedata
        # Unicode NFKC
        text = unicodedata.normalize('NFKC', text)
        
        # Standardize quotes and dashes
        text = re.sub(r'[''`]', "'", text)
        text = re.sub(r'[""„]', '"', text) 
        text = re.sub(r'[–—]', '-', text)
        
        # Collapse whitespace and lowercase
        text = re.sub(r'\s+', ' ', text.strip().lower())
        
        return text
        
    def _tokenize_with_spans(self, text: str):
        """Tokenize with character span tracking."""
        norm_text = self._normalize_text(text)
        tokens, spans = [], []
        
        for match in re.finditer(r'\w+|[^\w\s]', norm_text):
            tokens.append(match.group())
            spans.append((match.start(), match.end()))
            
        return tokens, spans
        
    def _build_char_mapping(self, original_text: str) -> list[int]:
        """Build mapping from normalized text positions back to original positions."""
        norm_text = self._normalize_text(original_text)
        
        # Create mapping: norm_char_idx -> orig_char_idx
        mapping = []
        orig_idx = 0
        
        for norm_char in norm_text:
            # Find this character in original text (accounting for case/spacing changes)
            while orig_idx < len(original_text):
                orig_char = original_text[orig_idx]
                
                # Check if characters match (accounting for normalization)
                if norm_char.lower() == orig_char.lower():
                    mapping.append(orig_idx)
                    orig_idx += 1
                    break
                elif orig_char.isspace() and len(mapping) > 0:
                    # Skip extra whitespace in original
                    orig_idx += 1
                elif not orig_char.isalnum() and not norm_char.isalnum():
                    # Both punctuation, probably match
                    mapping.append(orig_idx)
                    orig_idx += 1
                    break
                else:
                    # Skip characters in original that were normalized away
                    orig_idx += 1
            else:
                # Reached end of original text
                mapping.append(len(original_text) - 1)
                
        return mapping
        
    def _align_with_fuzzy(self, mt_tokens: list[str], gt_tokens: list[str]):
        """Align using difflib + fuzzy matching."""
        from difflib import SequenceMatcher
        from rapidfuzz import fuzz
        
        sm = SequenceMatcher(a=mt_tokens, b=gt_tokens, autojunk=False)
        
        # Build mapping from MT to GT token indices
        mt_to_gt = [None] * len(mt_tokens)
        
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                # Exact matches
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    mt_to_gt[i] = j
            elif tag == 'replace':
                # Try fuzzy matches
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    if fuzz.ratio(mt_tokens[i], gt_tokens[j]) >= 85:
                        mt_to_gt[i] = j
                        
        return mt_to_gt
        
    def _map_chunk_boundaries(self, mt_start: int, mt_end: int, 
                             mt_to_gt: list[Optional[int]], gt_len: int) -> tuple[int, int]:
        """Map MT chunk boundaries to GT boundaries."""
        # Find all aligned positions in this chunk
        aligned_positions = []
        for i in range(mt_start, min(mt_end, len(mt_to_gt))):
            if mt_to_gt[i] is not None:
                aligned_positions.append(mt_to_gt[i])
                
        if aligned_positions:
            # Use the span of aligned positions
            gt_start = min(aligned_positions)
            gt_end = max(aligned_positions) + 1
        else:
            # No alignment - use proportional mapping
            if len(mt_to_gt) > 0:
                ratio_start = mt_start / len(mt_to_gt)
                ratio_end = min(mt_end, len(mt_to_gt)) / len(mt_to_gt)
            else:
                ratio_start = 0
                ratio_end = 0
            
            gt_start = int(ratio_start * gt_len)
            gt_end = int(ratio_end * gt_len)
            
        # Clamp to valid range and ensure minimum span
        gt_start = max(0, min(gt_start, gt_len - 1))
        gt_end = max(gt_start + 1, min(gt_end, gt_len))
        
        return gt_start, gt_end
        
    def align_texts(self, mt_text: str, gt_text: str) -> tuple[list[Optional[int]], float]:
        """
        Perform global alignment between MT and GT texts.
        
        Args:
            mt_text: Machine transcription text
            gt_text: Ground truth text
            
        Returns:
            tuple of (alignment_mapping, alignment_score)
        """
        # Tokenize both texts
        mt_tokens, _ = self._tokenize_with_spans(mt_text)
        gt_tokens, _ = self._tokenize_with_spans(gt_text)
        
        if not mt_tokens or not gt_tokens:
            return [], 0.0
        
        # Get alignment mapping
        mt_to_gt = self._align_with_fuzzy(mt_tokens, gt_tokens)
        
        # Compute alignment score
        aligned_count = sum(1 for x in mt_to_gt if x is not None)
        alignment_score = aligned_count / len(mt_tokens) if mt_tokens else 0.0
        
        return mt_to_gt, alignment_score
        
    def create_aligned_chunks(self, mt_text: str, gt_text: str,
                            mt_words: list[WordSegment],
                            chunk_duration: float = 30.0,
                            overlap: float = 2.0) -> list[AlignedChunk]:
        """Create aligned chunks using improved alignment."""
        # Tokenize
        mt_tokens, mt_spans = self._tokenize_with_spans(mt_text)
        gt_tokens, gt_spans = self._tokenize_with_spans(gt_text)
        
        # Build character mapping for GT text
        gt_char_mapping = self._build_char_mapping(gt_text)
        
        # Global alignment
        mt_to_gt = self._align_with_fuzzy(mt_tokens, gt_tokens)
        
        # Map words to tokens
        word_to_token_range = {}
        token_idx = 0
        
        for word_idx, word in enumerate(mt_words):
            word_norm = self._normalize_text(word.text)
            start_token = token_idx
            
            # Find tokens that make up this word
            while token_idx < len(mt_tokens):
                if mt_tokens[token_idx] in word_norm:
                    token_idx += 1
                    # Check if we've consumed the whole word
                    consumed = ''.join(mt_tokens[start_token:token_idx])
                    if word_norm.startswith(consumed):
                        if consumed == word_norm:
                            # Exact match, we're done with this word
                            word_to_token_range[word_idx] = [start_token, token_idx]
                            break
                        # Partial match, continue
                    else:
                        # Overshot, backtrack
                        token_idx -= 1
                        word_to_token_range[word_idx] = [start_token, token_idx]
                        break
                else:
                    # This token doesn't match, finish this word
                    if token_idx > start_token:
                        word_to_token_range[word_idx] = [start_token, token_idx]
                    break
                    
            # If we didn't find any tokens for this word, skip it
            if word_idx not in word_to_token_range and token_idx == start_token:
                token_idx += 1
                        
        # Create chunks
        chunks = []
        current_start = 0.0
        
        if not mt_words:
            return chunks
            
        while current_start < mt_words[-1].end:
            chunk_end_time = current_start + chunk_duration
            
            # Find words in this chunk
            chunk_word_indices = []
            for i, word in enumerate(mt_words):
                if word.start >= current_start and word.start < chunk_end_time:
                    chunk_word_indices.append(i)
                    
            if not chunk_word_indices:
                current_start += chunk_duration - overlap
                continue
                
            # Get token range for chunk
            token_ranges = [word_to_token_range.get(i, [0, 0]) for i in chunk_word_indices]
            if not any(r[1] > r[0] for r in token_ranges):
                current_start += chunk_duration - overlap
                continue
                
            mt_start = min(r[0] for r in token_ranges if r[1] > r[0])
            mt_end = max(r[1] for r in token_ranges if r[1] > r[0])
            
            # Map to GT
            gt_start, gt_end = self._map_chunk_boundaries(mt_start, mt_end, mt_to_gt, len(gt_tokens))
                
            # Extract texts
            chunk_words = [mt_words[i] for i in chunk_word_indices]
            chunk_mt_text = ' '.join(w.text for w in chunk_words)
            
            # Map back to original GT text preserving formatting
            if gt_start < gt_end and gt_start < len(gt_spans) and (gt_end - 1) < len(gt_spans):
                # Get normalized character positions
                norm_char_start = gt_spans[gt_start][0]
                norm_char_end = gt_spans[gt_end - 1][1]
                
                # Map to original character positions using precise mapping
                if norm_char_start < len(gt_char_mapping) and norm_char_end <= len(gt_char_mapping):
                    orig_char_start = gt_char_mapping[norm_char_start]
                    orig_char_end = gt_char_mapping[norm_char_end - 1] + 1 if norm_char_end > 0 else 0
                    chunk_gt_text = gt_text[orig_char_start:orig_char_end].strip()
                else:
                    chunk_gt_text = ""
            else:
                chunk_gt_text = ""
                
            # Score using token overlap
            if chunk_gt_text:
                chunk_gt_tokens = gt_tokens[gt_start:gt_end]
                chunk_mt_tokens = mt_tokens[mt_start:mt_end]
                
                mt_set = set(chunk_mt_tokens)
                gt_set = set(chunk_gt_tokens)
                
                if mt_set and gt_set:
                    intersection = len(mt_set & gt_set)
                    precision = intersection / len(mt_set)
                    recall = intersection / len(gt_set)
                    score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                else:
                    score = 0.0
            else:
                score = 0.0
                
            chunks.append(AlignedChunk(
                audio_start=chunk_words[0].start,
                audio_end=chunk_words[-1].end,
                mt_text=chunk_mt_text,
                gt_text=chunk_gt_text,
                alignment_score=score,
                mt_words=chunk_words
            ))
            
            current_start += chunk_duration - overlap
            
        return chunks
        
    def process_talk(self, audio_path: Path, gt_path: Path,
                    chunk_duration: float = 30.0) -> dict:
        """Process a complete talk - transcribe and align with GT."""
        # Read ground truth
        with open(gt_path, 'r', encoding='utf-8') as f:
            gt_text = f.read().strip()
            
        # Transcribe with timestamps
        print(f"Transcribing {audio_path.name}...")
        mt_text, mt_words = self.transcribe_with_timestamps(audio_path)
        
        # Create aligned chunks
        print("Creating aligned chunks...")
        chunks = self.create_aligned_chunks(
            mt_text, gt_text, mt_words, 
            chunk_duration=chunk_duration
        )
        
        # Calculate statistics
        total_duration = mt_words[-1].end if mt_words else 0
        avg_score = np.mean([c.alignment_score for c in chunks]) if chunks else 0
        
        return {
            'audio_path': str(audio_path),
            'gt_path': str(gt_path),
            'mt_text': mt_text,
            'gt_text': gt_text,
            'duration': total_duration,
            'n_chunks': len(chunks),
            'avg_alignment_score': avg_score,
            'chunks': chunks
        }


if __name__ == "__main__":
    # Example usage
    aligner = WhisperAligner(model_name="base", device="cpu")
    
    # Test with dummy data
    print("Whisper aligner initialized successfully")