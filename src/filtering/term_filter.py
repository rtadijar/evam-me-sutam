"""
Filtering utilities for identifying uncommon terms in transcripts.

This module identifies Pali, Thai, and other non-standard Buddhist terminology
in ground truth transcripts to help create a dataset focused on these terms.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass

try:
    import enchant
    ENCHANT_AVAILABLE = True
except ImportError:
    ENCHANT_AVAILABLE = False

try:
    from spellchecker import SpellChecker
    PYSPELLCHECKER_AVAILABLE = True
except ImportError:
    PYSPELLCHECKER_AVAILABLE = False

import nltk
from tqdm import tqdm


@dataclass
class TermOccurrence:
    """Represents an occurrence of an uncommon term."""
    term: str
    context: str
    position: int
    chunk_id: str | None = None
    
    
@dataclass 
class UncommonTerm:
    """Represents an uncommon term with all its occurrences."""
    term: str
    normalized_term: str
    occurrences: List[TermOccurrence]
    frequency: int
    is_pali: bool = False
    is_thai: bool = False
    is_technical: bool = False


class TermFilter:
    def __init__(self, custom_dict_path: Path | None = None):
        """
        Initialize term filter with spell checkers.
        
        Args:
            custom_dict_path: Path to custom dictionary of Buddhist terms
        """
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
            
        # Initialize spell checkers
        self.spell_checker = None
        if PYSPELLCHECKER_AVAILABLE:
            self.spell_checker = SpellChecker()
        
        # Try to use enchant for better spell checking
        self.enchant_dict = None
        if ENCHANT_AVAILABLE:
            try:
                self.enchant_dict = enchant.Dict("en_US")
                print("Successfully loaded enchant dictionary")
            except Exception as e:
                print(f"Warning: enchant dictionary not available: {e}")
            
        # Load custom Buddhist terms if provided
        self.custom_terms = set()
        if custom_dict_path and custom_dict_path.exists():
            with open(custom_dict_path, 'r') as f:
                self.custom_terms = set(line.strip().lower() for line in f)
                
        # Common Pali/Buddhist terms (seed list)
        self.known_buddhist_terms = {
            'dhamma', 'dharma', 'buddha', 'sangha', 'nibbana', 'nirvana',
            'sutta', 'sutra', 'bhikkhu', 'bhikkhuni', 'anapanasati',
            'vipassana', 'samadhi', 'sati', 'dukkha', 'anicca', 'anatta',
            'jhana', 'dhyana', 'kamma', 'karma', 'metta', 'karuna',
            'mudita', 'upekkha', 'panna', 'prajna', 'sila', 'samatha',
            'bodhi', 'bodhisatta', 'bodhisattva', 'tipitaka', 'tripitaka',
            'vinaya', 'abhidhamma', 'abhidharma', 'theravada', 'mahayana',
            'ajaan', 'ajahn', 'thanissaro', 'wat', 'vihara', 'cetiya',
            'stupa', 'puja', 'dana', 'parami', 'paramita', 'kilesa',
            'klesa', 'tanha', 'lobha', 'dosa', 'moha', 'avijja',
            'sankhara', 'samskara', 'vinnana', 'vijnana', 'vedana',
            'sanna', 'samjna', 'rupa', 'nama', 'phassa', 'sparsa',
            'khandha', 'skandha', 'ayatana', 'dhatu', 'paticca',
            'samuppada', 'pratityasamutpada', 'majjhima', 'patipada'
        }
        
        # Common Thai terms in Buddhist context
        self.thai_terms = {
            'ajaan', 'ajahn', 'luang', 'por', 'mae', 'chee', 'wat',
            'tan', 'khun', 'phra', 'somdet', 'chao', 'khun', 'thaan',
            'metta', 'asokaram', 'nyanasatta', 'mahasi', 'buddhadasa'
        }
        
    def _is_english_word(self, word: str) -> bool:
        """Check if a word is a standard English word."""
        word_lower = word.lower()
        
        # Check custom dictionary first
        if word_lower in self.custom_terms:
            return True
            
        # Prefilter common contraction fragments that should always be considered English
        contraction_fragments = {
            "doesn", "didn", "wouldn", "couldn", "shouldn", "isn", 
            "wasn", "aren", "haven", "hadn", "won", "can", "don",
            "weren", "hasn", "mustn", "mightn", "needn", "oughtn",
            "ve", "ll", "re", "d", "s", "t", "m"
        }
        
        if word_lower in contraction_fragments:
            return True
            
        # Check with enchant if available (better handling of contractions and proper nouns)
        if self.enchant_dict:
            # Check original case first (handles proper nouns), then lowercase
            return self.enchant_dict.check(word) or self.enchant_dict.check(word_lower)
            
        # Fallback to pyspellchecker
        if self.spell_checker:
            return word_lower in self.spell_checker
            
        # If no spell checkers available, be more conservative
        # Only flag very short words or obvious non-English patterns
        if len(word_lower) <= 2:
            return word_lower in ["a", "i", "an", "is", "it", "to", "of", "in", 
                                "on", "at", "be", "or", "as", "we", "he", "my", "me", "go", "no"]
        
        return True  # Assume it's English if we can't check
        
    def _is_pali_pattern(self, word: str) -> bool:
        """Check if word matches common Pali patterns."""
        word_lower = word.lower()
        
        # Known Pali terms (exact matches only)
        if word_lower in self.known_buddhist_terms:
            return True
            
        # Be more restrictive - only apply patterns if word is likely Buddhist
        # Common Pali endings (but avoid common English words)
        pali_endings = ['dhamma', 'jhana', 'atta', 'sila']
        for ending in pali_endings:
            if word_lower.endswith(ending):
                return True
                
        # Double consonants - but exclude common English patterns
        # Only check for specific Pali double consonants
        pali_doubles = ['kk', 'tt', 'nn', 'mm', 'pp']
        for double in pali_doubles:
            if double in word_lower and not self._is_common_english_word(word_lower):
                return True
            
        return False
        
    def _is_common_english_word(self, word: str) -> bool:
        """Check if word is a common English word to avoid false Pali detection."""
        # Common English words with double letters that aren't Pali
        english_doubles = {
            'williamsburg', 'charlottesville', 'russell', 'william', 'williamson',
            'bell', 'well', 'tell', 'sell', 'hell', 'full', 'pull', 'bull',
            'will', 'bill', 'mill', 'hill', 'fill', 'kill', 'pill', 'till',
            'all', 'ball', 'call', 'fall', 'hall', 'mall', 'small', 'tall', 'wall',
            'add', 'odd', 'egg', 'inn', 'off', 'app', 'ass', 'bee', 'see', 'fee',
            'coffee', 'committee', 'success', 'process', 'access', 'address',
            'book', 'look', 'took', 'cook', 'hook', 'room', 'boom', 'doom', 'zoom'
        }
        return word.lower() in english_doubles
        
    def _is_thai_term(self, word: str) -> bool:
        """Check if word is likely a Thai term."""
        word_lower = word.lower()
        return word_lower in self.thai_terms
        
    def _extract_context(self, text: str, position: int, window: int = 50) -> str:
        """Extract context around a term occurrence."""
        start = max(0, position - window)
        end = min(len(text), position + window)
        
        # Find word boundaries
        while start > 0 and text[start] not in ' \n\t':
            start -= 1
        while end < len(text) and text[end] not in ' \n\t':
            end += 1
            
        return text[start:end].strip()
        
    def find_uncommon_terms(self, text: str, chunk_id: str | None = None) -> List[TermOccurrence]:
        """
        Find uncommon terms in a text.
        
        Args:
            text: Text to analyze
            chunk_id: Optional identifier for the chunk
            
        Returns:
            list of term occurrences
        """
        # Use regex to split on whitespace while preserving contractions
        # This prevents "hasn't" from being split into "hasn" and "t"
        words = re.findall(r"\b\w+(?:'\w+)?\b", text)
        
        occurrences = []
        position = 0
        
        for word in words:
            # Update position
            position = text.find(word, position)
            if position == -1:
                continue
                
            # Skip short words (but keep contractions)
            if len(word) < 3:
                position += len(word)
                continue
                
            # Check if it's an uncommon term
            if not self._is_english_word(word):
                # Extract context
                context = self._extract_context(text, position)
                
                occurrence = TermOccurrence(
                    term=word,
                    context=context,
                    position=position,
                    chunk_id=chunk_id
                )
                occurrences.append(occurrence)
                
            position += len(word)
            
        return occurrences
        
    def analyze_transcript(self, transcript_path: Path) -> Dict[str, UncommonTerm]:
        """
        Analyze a transcript for uncommon terms.
        
        Args:
            transcript_path: Path to transcript file
            
        Returns:
            dictionary of term -> UncommonTerm
        """
        with open(transcript_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        occurrences = self.find_uncommon_terms(text)
        
        # Group by normalized term
        term_groups = defaultdict(list)
        for occ in occurrences:
            normalized = occ.term.lower()
            term_groups[normalized].append(occ)
            
        # Create UncommonTerm objects
        uncommon_terms = {}
        for normalized, occs in term_groups.items():
            # Determine term type
            is_pali = self._is_pali_pattern(normalized)
            is_thai = self._is_thai_term(normalized)
            is_technical = normalized in self.known_buddhist_terms
            
            term = UncommonTerm(
                term=occs[0].term,  # Use first occurrence's capitalization
                normalized_term=normalized,
                occurrences=occs,
                frequency=len(occs),
                is_pali=is_pali,
                is_thai=is_thai,
                is_technical=is_technical
            )
            uncommon_terms[normalized] = term
            
        return uncommon_terms
        
    def build_term_index(self, transcript_dir: Path) -> Dict[str, UncommonTerm]:
        """
        Build an index of all uncommon terms across transcripts.
        
        Args:
            transcript_dir: Directory containing transcript files
            
        Returns:
            Global index of terms
        """
        global_index = defaultdict(lambda: UncommonTerm(
            term="", normalized_term="", occurrences=[], frequency=0
        ))
        
        transcript_files = list(transcript_dir.glob('*.txt'))
        
        for transcript_path in tqdm(transcript_files, desc="Analyzing transcripts"):
            # Analyze individual transcript
            terms = self.analyze_transcript(transcript_path)
            
            # Merge into global index
            for normalized, term in terms.items():
                if not global_index[normalized].term:
                    global_index[normalized] = term
                else:
                    # Merge occurrences
                    global_index[normalized].occurrences.extend(term.occurrences)
                    global_index[normalized].frequency += term.frequency
                    
                    # Update flags
                    global_index[normalized].is_pali |= term.is_pali
                    global_index[normalized].is_thai |= term.is_thai
                    global_index[normalized].is_technical |= term.is_technical
                    
        return dict(global_index)
        
    def filter_chunks_by_term_density(self, chunks: List[Dict], 
                                    min_uncommon_terms: int = 2) -> List[Dict]:
        """
        Filter chunks to keep those with high density of uncommon terms.
        
        Args:
            chunks: list of chunk dictionaries with 'gt_text' field
            min_uncommon_terms: Minimum number of uncommon terms required
            
        Returns:
            Filtered list of chunks
        """
        filtered_chunks = []
        
        for chunk in chunks:
            gt_text = chunk.get('gt_text', '')
            occurrences = self.find_uncommon_terms(gt_text)
            
            # Count unique terms
            unique_terms = set(occ.term.lower() for occ in occurrences)
            
            if len(unique_terms) >= min_uncommon_terms:
                chunk['uncommon_terms'] = list(unique_terms)
                chunk['term_count'] = len(unique_terms)
                filtered_chunks.append(chunk)
                
        return filtered_chunks
        
    def save_term_index(self, term_index: Dict[str, UncommonTerm], 
                       output_path: Path):
        """Save term index to JSON file."""
        # Convert to serializable format
        index_data = {}
        
        for normalized, term in term_index.items():
            index_data[normalized] = {
                'term': term.term,
                'normalized': term.normalized_term,
                'frequency': term.frequency,
                'is_pali': term.is_pali,
                'is_thai': term.is_thai,
                'is_technical': term.is_technical,
                'sample_contexts': [occ.context for occ in term.occurrences[:5]]
            }
            
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # Example usage
    filter = TermFilter()
    
    # Test with sample text
    sample_text = """
    The Buddha taught about dukkha and anicca. 
    Ajahn Thanissaro explained jhana practice at Wat Metta.
    The bhikkhus practice vipassana meditation daily.
    """
    
    occurrences = filter.find_uncommon_terms(sample_text)
    print(f"Found {len(occurrences)} uncommon terms:")
    for occ in occurrences:
        print(f"  - {occ.term}: {occ.context}")