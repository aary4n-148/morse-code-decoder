"""
Morse code translation module.

This module handles conversion between binary sequences and Morse code,
as well as translation between Morse code and text.
"""

import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

from .constants import MORSE_DICT, MORSE_SEPARATORS, get_default_thresholds

logger = logging.getLogger(__name__)


class MorseTranslator:
    """
    Handles translation between binary sequences, Morse code, and text.
    
    This class provides methods for converting binary on/off sequences to Morse
    patterns and translating Morse code to readable text.
    """
    
    def __init__(self, thresholds: Optional[Dict[str, Tuple[float, float]]] = None,
                 morse_dict: Optional[Dict[str, str]] = None):
        """Initialize the translator with configuration.
        
        Args:
            thresholds: Threshold ranges for Morse elements. If None, uses defaults.
            morse_dict: Morse code dictionary. If None, uses default.
        """
        self.thresholds = thresholds or get_default_thresholds()
        self.morse_dict = morse_dict or MORSE_DICT.copy()
        self.separators = MORSE_SEPARATORS.copy()
        
    def binary_to_morse(self, binary_sequence: np.ndarray) -> List[str]:
        """
        Convert binary sequence to Morse code symbols.
        
        Args:
            binary_sequence: 1D array of binary values (0s and 1s).
            
        Returns:
            List of Morse code symbols ('.', '-', "''", '/').
        """
        if len(binary_sequence) == 0:
            logger.warning("Empty binary sequence provided")
            return []
        
        morse_symbols = []
        start = 0
        current_value = binary_sequence[0]
        
        # Process each segment where the value changes
        for i in range(1, len(binary_sequence)):
            if binary_sequence[i] != current_value:
                # Value changed, process the current segment
                length = i - start
                symbol = self._get_morse_symbol(current_value, length)
                if symbol:
                    morse_symbols.append(symbol)
                
                # Update for next segment
                start = i
                current_value = binary_sequence[i]
        
        # Handle the final segment
        length = len(binary_sequence) - start
        symbol = self._get_morse_symbol(current_value, length)
        if symbol:
            morse_symbols.append(symbol)
        
        logger.debug(f"Converted binary sequence to {len(morse_symbols)} Morse symbols")
        return morse_symbols
    
    def _get_morse_symbol(self, value: int, length: int) -> Optional[str]:
        """
        Determine Morse symbol based on binary value and duration.
        
        Args:
            value: Binary value (0 or 1).
            length: Duration of the signal in time bins.
            
        Returns:
            Morse symbol or None if length doesn't match any pattern.
        """
        if value == 1:  # Key down (signal on)
            if self.thresholds['dot'][0] <= length <= self.thresholds['dot'][1]:
                return '.'
            elif self.thresholds['dash'][0] <= length <= self.thresholds['dash'][1]:
                return '-'
            else:
                logger.debug(f"Unrecognized signal length {length} for key down")
                return None
                
        elif value == 0:  # Key up (signal off)
            if self.thresholds['long_break'][0] <= length <= self.thresholds['long_break'][1]:
                return self.separators['letter_break']
            elif length >= self.thresholds['word_break'][0]:
                return self.separators['word_break']
            else:
                logger.debug(f"Unrecognized break length {length} for key up")
                return None
        
        return None
    
    def morse_to_text(self, morse_symbols: List[str]) -> str:
        """
        Translate Morse code symbols to text.
        
        Args:
            morse_symbols: List of Morse code symbols.
            
        Returns:
            Translated text string.
        """
        if not morse_symbols:
            return ""
        
        # Join symbols into a single string
        morse_string = ''.join(morse_symbols)
        
        # Split into words using word break separator
        words = morse_string.split(self.separators['word_break'])
        
        translated_words = []
        for word in words:
            if not word.strip():
                continue
                
            # Split word into letters using letter break separator
            letters = word.split(self.separators['letter_break'])
            
            translated_letters = []
            for letter_pattern in letters:
                letter_pattern = letter_pattern.strip()
                if not letter_pattern:
                    continue
                    
                # Look up letter in Morse dictionary
                if letter_pattern in self.morse_dict:
                    translated_letters.append(self.morse_dict[letter_pattern])
                else:
                    logger.warning(f"Unknown Morse pattern: '{letter_pattern}'")
                    translated_letters.append('?')
            
            if translated_letters:
                translated_words.append(''.join(translated_letters))
        
        result = ' '.join(translated_words)
        logger.info(f"Translated Morse code to: '{result}'")
        return result
    
    def decode_binary_sequence(self, binary_sequence: np.ndarray) -> str:
        """
        Complete pipeline: binary sequence -> Morse code -> text.
        
        Args:
            binary_sequence: 1D array of binary values.
            
        Returns:
            Translated text string.
        """
        morse_symbols = self.binary_to_morse(binary_sequence)
        return self.morse_to_text(morse_symbols)
    
    def set_thresholds(self, thresholds: Dict[str, Tuple[float, float]]) -> None:
        """
        Update threshold parameters.
        
        Args:
            thresholds: New threshold dictionary.
        """
        self.thresholds = thresholds.copy()
        logger.info("Updated threshold parameters")
    
    def get_thresholds(self) -> Dict[str, Tuple[float, float]]:
        """
        Get current threshold parameters.
        
        Returns:
            Copy of current threshold dictionary.
        """
        return self.thresholds.copy()
    
    def validate_thresholds(self) -> bool:
        """
        Validate that threshold parameters are consistent.
        
        Returns:
            True if thresholds are valid, False otherwise.
        """
        try:
            # Check that all required keys are present
            required_keys = ['dot', 'dash', 'long_break', 'word_break']
            for key in required_keys:
                if key not in self.thresholds:
                    logger.error(f"Missing threshold key: {key}")
                    return False
            
            # Check that ranges are valid (min <= max)
            for key, (min_val, max_val) in self.thresholds.items():
                if min_val is not None and max_val is not None:
                    if min_val > max_val:
                        logger.error(f"Invalid threshold range for {key}: {min_val} > {max_val}")
                        return False
            
            # Check logical consistency
            dot_max = self.thresholds['dot'][1]
            dash_min = self.thresholds['dash'][0]
            
            if dash_min < dot_max:
                logger.warning("Dash minimum is less than dot maximum - may cause ambiguity")
            
            logger.debug("Threshold validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Error validating thresholds: {str(e)}")
            return False
    
    def get_morse_dictionary(self) -> Dict[str, str]:
        """
        Get a copy of the Morse code dictionary.
        
        Returns:
            Copy of the Morse code dictionary.
        """
        return self.morse_dict.copy()
    
    def add_morse_pattern(self, pattern: str, character: str) -> None:
        """
        Add a new Morse pattern to the dictionary.
        
        Args:
            pattern: Morse code pattern (e.g., '...--.').
            character: Corresponding character (e.g., 'SOS').
        """
        self.morse_dict[pattern] = character
        logger.info(f"Added Morse pattern '{pattern}' -> '{character}'")
    
    def remove_morse_pattern(self, pattern: str) -> bool:
        """
        Remove a Morse pattern from the dictionary.
        
        Args:
            pattern: Morse code pattern to remove.
            
        Returns:
            True if pattern was removed, False if not found.
        """
        if pattern in self.morse_dict:
            del self.morse_dict[pattern]
            logger.info(f"Removed Morse pattern '{pattern}'")
            return True
        else:
            logger.warning(f"Morse pattern '{pattern}' not found")
            return False


