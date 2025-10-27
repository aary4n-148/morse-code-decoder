"""
Tests for Morse translator module.
"""

import pytest
import numpy as np

from morse_decoder.translator import MorseTranslator


class TestMorseTranslator:
    """Test cases for MorseTranslator class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.translator = MorseTranslator()
    
    def test_initialization(self):
        """Test MorseTranslator initialization."""
        translator = MorseTranslator()
        assert translator.thresholds is not None
        assert translator.morse_dict is not None
        assert translator.separators is not None
    
    def test_binary_to_morse_empty_sequence(self):
        """Test binary to Morse conversion with empty sequence."""
        result = self.translator.binary_to_morse(np.array([]))
        assert result == []
    
    def test_binary_to_morse_simple_pattern(self):
        """Test binary to Morse conversion with simple pattern."""
        # Create a simple dot pattern: 10 1s (dot), 10 0s (letter break), 30 1s (dash)
        binary_seq = np.array([1] * 10 + [0] * 10 + [1] * 30 + [0] * 10)
        
        result = self.translator.binary_to_morse(binary_seq)
        
        # Should contain: dot, letter break, dash, letter break
        expected = ['.', "''", '-', "''"]
        assert result == expected
    
    def test_binary_to_morse_word_break(self):
        """Test binary to Morse conversion with word break."""
        # Create pattern with word break (long 0 sequence)
        binary_seq = np.array([1] * 10 + [0] * 60 + [1] * 10)
        
        result = self.translator.binary_to_morse(binary_seq)
        
        # Should contain: dot, word break, dot
        expected = ['.', '/', '.']
        assert result == expected
    
    def test_get_morse_symbol_dot(self):
        """Test Morse symbol detection for dot."""
        # Test dot range (15-30)
        result = self.translator._get_morse_symbol(1, 20)
        assert result == '.'
    
    def test_get_morse_symbol_dash(self):
        """Test Morse symbol detection for dash."""
        # Test dash range (30-90)
        result = self.translator._get_morse_symbol(1, 50)
        assert result == '-'
    
    def test_get_morse_symbol_letter_break(self):
        """Test Morse symbol detection for letter break."""
        # Test letter break range (15-55)
        result = self.translator._get_morse_symbol(0, 30)
        assert result == "''"
    
    def test_get_morse_symbol_word_break(self):
        """Test Morse symbol detection for word break."""
        # Test word break range (55+)
        result = self.translator._get_morse_symbol(0, 60)
        assert result == '/'
    
    def test_get_morse_symbol_unrecognized(self):
        """Test Morse symbol detection for unrecognized patterns."""
        # Test unrecognized signal length
        result = self.translator._get_morse_symbol(1, 5)  # Too short
        assert result is None
        
        result = self.translator._get_morse_symbol(0, 5)  # Too short for break
        assert result is None
    
    def test_morse_to_text_simple(self):
        """Test Morse to text conversion with simple pattern."""
        morse_symbols = ['.', '-', "''", '.', '/', '-', '.', "''", '-']
        result = self.translator.morse_to_text(morse_symbols)
        
        # Should decode to "AT AN"
        assert result == "AT AN"
    
    def test_morse_to_text_empty(self):
        """Test Morse to text conversion with empty input."""
        result = self.translator.morse_to_text([])
        assert result == ""
    
    def test_morse_to_text_unknown_pattern(self):
        """Test Morse to text conversion with unknown pattern."""
        morse_symbols = ['.', '-', "''", '....', "''", '.']  # "...." is unknown
        result = self.translator.morse_to_text(morse_symbols)
        
        # Should contain '?' for unknown pattern
        assert '?' in result
    
    def test_morse_to_text_word_breaks(self):
        """Test Morse to text conversion with word breaks."""
        morse_symbols = ['...', "''", '-', '/', '.-', "''", '.-.']
        result = self.translator.morse_to_text(morse_symbols)
        
        # Should decode to "ST AR"
        assert result == "ST AR"
    
    def test_decode_binary_sequence_complete_pipeline(self):
        """Test complete decoding pipeline."""
        # Create a simple "E" pattern: dot, letter break
        binary_seq = np.array([1] * 10 + [0] * 20)
        
        result = self.translator.decode_binary_sequence(binary_seq)
        
        assert result == "E"
    
    def test_set_thresholds(self):
        """Test threshold parameter setting."""
        new_thresholds = {
            'dot': (10, 20),
            'dash': (20, 40),
            'long_break': (10, 30),
            'word_break': (30, float('inf'))
        }
        
        self.translator.set_thresholds(new_thresholds)
        
        assert self.translator.thresholds == new_thresholds
    
    def test_get_thresholds(self):
        """Test threshold parameter retrieval."""
        thresholds = self.translator.get_thresholds()
        
        assert isinstance(thresholds, dict)
        assert 'dot' in thresholds
        assert 'dash' in thresholds
        assert 'long_break' in thresholds
        assert 'word_break' in thresholds
    
    def test_validate_thresholds_valid(self):
        """Test threshold validation with valid parameters."""
        result = self.translator.validate_thresholds()
        assert result is True
    
    def test_validate_thresholds_invalid_range(self):
        """Test threshold validation with invalid range."""
        # Set invalid threshold (min > max)
        self.translator.thresholds['dot'] = (30, 10)
        
        result = self.translator.validate_thresholds()
        assert result is False
    
    def test_validate_thresholds_missing_key(self):
        """Test threshold validation with missing key."""
        # Remove required key
        del self.translator.thresholds['dot']
        
        result = self.translator.validate_thresholds()
        assert result is False
    
    def test_get_morse_dictionary(self):
        """Test Morse dictionary retrieval."""
        morse_dict = self.translator.get_morse_dictionary()
        
        assert isinstance(morse_dict, dict)
        assert '.' in morse_dict  # E
        assert '-' in morse_dict  # T
        assert '.-' in morse_dict  # A
    
    def test_add_morse_pattern(self):
        """Test adding new Morse pattern."""
        self.translator.add_morse_pattern('...---...', 'SOS')
        
        assert '...---...' in self.translator.morse_dict
        assert self.translator.morse_dict['...---...'] == 'SOS'
    
    def test_remove_morse_pattern(self):
        """Test removing Morse pattern."""
        # First add a pattern
        self.translator.add_morse_pattern('...---...', 'SOS')
        
        # Then remove it
        result = self.translator.remove_morse_pattern('...---...')
        
        assert result is True
        assert '...---...' not in self.translator.morse_dict
    
    def test_remove_morse_pattern_not_found(self):
        """Test removing non-existent Morse pattern."""
        result = self.translator.remove_morse_pattern('nonexistent')
        
        assert result is False
    
    def test_custom_thresholds_in_initialization(self):
        """Test initialization with custom thresholds."""
        custom_thresholds = {
            'dot': (5, 15),
            'dash': (15, 45),
            'long_break': (10, 30),
            'word_break': (30, float('inf'))
        }
        
        translator = MorseTranslator(thresholds=custom_thresholds)
        
        assert translator.thresholds == custom_thresholds
    
    def test_custom_morse_dict_in_initialization(self):
        """Test initialization with custom Morse dictionary."""
        custom_dict = {'.': 'E', '-': 'T', '.-': 'A'}
        
        translator = MorseTranslator(morse_dict=custom_dict)
        
        assert translator.morse_dict == custom_dict


