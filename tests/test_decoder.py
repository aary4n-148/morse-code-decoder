"""
Tests for main decoder module.
"""

import pytest
import numpy as np
import tempfile
import wave
import os
from unittest.mock import patch, MagicMock

from morse_decoder.decoder import MorseDecoder


class TestMorseDecoder:
    """Test cases for MorseDecoder class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.decoder = MorseDecoder()
        
        # Create a simple test audio signal
        self.sample_rate = 44100
        self.duration = 1.0
        self.frequency = 1000
        self.t = np.linspace(0, self.duration, int(self.sample_rate * self.duration))
        self.test_signal = np.sin(2 * np.pi * self.frequency * self.t)
        
    def create_test_wav_file(self, signal_data, sample_rate):
        """Create a temporary WAV file for testing."""
        signal_data = (signal_data * 32767).astype(np.int16)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            with wave.open(tmp_file.name, 'w') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(signal_data.tobytes())
            return tmp_file.name
    
    def test_initialization(self):
        """Test MorseDecoder initialization."""
        decoder = MorseDecoder()
        
        assert decoder.signal_processor is not None
        assert decoder.hmm_analyzer is not None
        assert decoder.translator is not None
        assert decoder.audio_file_path is None
        assert decoder.processed_data is None
        assert decoder.binary_sequence is None
        assert decoder.decoded_text is None
    
    def test_decode_file_not_found(self):
        """Test decoding with non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.decoder.decode("nonexistent.wav")
    
    @patch('morse_decoder.decoder.SignalProcessor')
    @patch('morse_decoder.decoder.HMMAnalyzer')
    @patch('morse_decoder.decoder.MorseTranslator')
    def test_decode_hmm_method(self, mock_translator, mock_hmm, mock_processor):
        """Test decoding with HMM method."""
        # Set up mocks
        mock_processor.return_value.process_audio_file.return_value = {
            'audio_data': self.test_signal,
            'samplerate': self.sample_rate,
            'duration': self.duration,
            'frequencies': np.linspace(0, 2000, 100),
            'times': np.linspace(0, self.duration, 50),
            'spectrogram': np.random.random((100, 50)),
            'dominant_frequency': 1000.0,
            'frequency_index': 50,
            'signal_power': self.test_signal[:50]
        }
        
        mock_hmm.return_value.fit_and_predict.return_value = (
            MagicMock(), np.array([0, 1, 0, 1, 0])
        )
        
        mock_translator.return_value.decode_binary_sequence.return_value = "TEST"
        
        # Create decoder with mocked components
        decoder = MorseDecoder()
        
        # Create test file
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            result = decoder.decode(wav_file, method="hmm")
            assert result == "TEST"
            
        finally:
            os.unlink(wav_file)
    
    @patch('morse_decoder.decoder.SignalProcessor')
    @patch('morse_decoder.decoder.MorseTranslator')
    def test_decode_threshold_method(self, mock_translator, mock_processor):
        """Test decoding with threshold method."""
        # Set up mocks
        mock_processor.return_value.process_audio_file.return_value = {
            'audio_data': self.test_signal,
            'samplerate': self.sample_rate,
            'duration': self.duration,
            'frequencies': np.linspace(0, 2000, 100),
            'times': np.linspace(0, self.duration, 50),
            'spectrogram': np.random.random((100, 50)),
            'dominant_frequency': 1000.0,
            'frequency_index': 50,
            'signal_power': self.test_signal[:50]
        }
        
        mock_translator.return_value.decode_binary_sequence.return_value = "TEST"
        
        # Create decoder with mocked components
        decoder = MorseDecoder()
        
        # Create test file
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            result = decoder.decode(wav_file, method="threshold")
            assert result == "TEST"
            
        finally:
            os.unlink(wav_file)
    
    def test_decode_invalid_method(self):
        """Test decoding with invalid method."""
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            with pytest.raises(ValueError, match="Unsupported method"):
                self.decoder.decode(wav_file, method="invalid")
                
        finally:
            os.unlink(wav_file)
    
    @patch('morse_decoder.decoder.SignalProcessor')
    @patch('morse_decoder.decoder.HMMAnalyzer')
    @patch('morse_decoder.decoder.MorseTranslator')
    def test_decode_with_save_results(self, mock_translator, mock_hmm, mock_processor):
        """Test decoding with save_results=True."""
        # Set up mocks
        mock_processor.return_value.process_audio_file.return_value = {
            'audio_data': self.test_signal,
            'samplerate': self.sample_rate,
            'duration': self.duration,
            'frequencies': np.linspace(0, 2000, 100),
            'times': np.linspace(0, self.duration, 50),
            'spectrogram': np.random.random((100, 50)),
            'dominant_frequency': 1000.0,
            'frequency_index': 50,
            'signal_power': self.test_signal[:50]
        }
        
        mock_hmm.return_value.fit_and_predict.return_value = (
            MagicMock(), np.array([0, 1, 0, 1, 0])
        )
        
        mock_translator.return_value.decode_binary_sequence.return_value = "TEST"
        
        # Create decoder with mocked components
        decoder = MorseDecoder()
        
        # Create test file
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            with patch('builtins.open', MagicMock()):
                with patch('numpy.save', MagicMock()):
                    result = decoder.decode(wav_file, method="hmm", save_results=True)
                    assert result == "TEST"
                    
        finally:
            os.unlink(wav_file)
    
    @patch('morse_decoder.decoder.SignalProcessor')
    @patch('morse_decoder.decoder.HMMAnalyzer')
    @patch('morse_decoder.decoder.MorseTranslator')
    def test_decode_to_file(self, mock_translator, mock_hmm, mock_processor):
        """Test decode_to_file method."""
        # Set up mocks
        mock_processor.return_value.process_audio_file.return_value = {
            'audio_data': self.test_signal,
            'samplerate': self.sample_rate,
            'duration': self.duration,
            'frequencies': np.linspace(0, 2000, 100),
            'times': np.linspace(0, self.duration, 50),
            'spectrogram': np.random.random((100, 50)),
            'dominant_frequency': 1000.0,
            'frequency_index': 50,
            'signal_power': self.test_signal[:50]
        }
        
        mock_hmm.return_value.fit_and_predict.return_value = (
            MagicMock(), np.array([0, 1, 0, 1, 0])
        )
        
        mock_translator.return_value.decode_binary_sequence.return_value = "TEST"
        
        # Create decoder with mocked components
        decoder = MorseDecoder()
        
        # Create test file
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            with tempfile.NamedTemporaryFile(mode='w', delete=False) as tmp_output:
                output_file = tmp_output.name
            
            try:
                with patch('builtins.open', MagicMock()):
                    decoder.decode_to_file(wav_file, output_file, method="hmm")
                    
            finally:
                if os.path.exists(output_file):
                    os.unlink(output_file)
                    
        finally:
            os.unlink(wav_file)
    
    def test_get_visualizations_no_processed_data(self):
        """Test getting visualizations without processed data."""
        with pytest.raises(ValueError, match="No processed data available"):
            self.decoder.get_visualizations()
    
    @patch('matplotlib.pyplot.subplots')
    @patch('matplotlib.pyplot.pcolormesh')
    @patch('matplotlib.pyplot.plot')
    @patch('matplotlib.pyplot.step')
    @patch('matplotlib.pyplot.axvline')
    def test_get_visualizations(self, mock_axvline, mock_step, mock_plot, 
                               mock_pcolormesh, mock_subplots):
        """Test visualization generation."""
        # Set up mock data
        self.decoder.processed_data = {
            'frequencies': np.linspace(0, 2000, 100),
            'times': np.linspace(0, 1, 50),
            'spectrogram': np.random.random((100, 50)),
            'dominant_frequency': 1000.0,
            'signal_power': np.random.random(50)
        }
        
        self.decoder.binary_sequence = np.array([0, 1, 0, 1, 0])
        self.decoder.audio_file_path = "test.wav"
        
        # Mock matplotlib
        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)
        
        figures = self.decoder.get_visualizations()
        
        assert 'spectrogram' in figures
        assert 'signal_analysis' in figures
        assert 'frequency_analysis' in figures
        assert len(figures) == 3
    
    def test_get_decoding_info_no_data(self):
        """Test getting decoding info with no data."""
        info = self.decoder.get_decoding_info()
        assert info == {}
    
    def test_get_decoding_info_with_data(self):
        """Test getting decoding info with data."""
        self.decoder.processed_data = {
            'samplerate': 44100,
            'duration': 1.0,
            'dominant_frequency': 1000.0,
            'signal_power': np.random.random(100)
        }
        self.decoder.audio_file_path = "test.wav"
        self.decoder.decoded_text = "TEST"
        self.decoder.binary_sequence = np.array([0, 1, 0, 1])
        
        info = self.decoder.get_decoding_info()
        
        assert info['audio_file'] == "test.wav"
        assert info['sample_rate'] == 44100
        assert info['duration'] == 1.0
        assert info['dominant_frequency'] == 1000.0
        assert info['decoded_text'] == "TEST"
        assert info['signal_length'] == 100
        assert info['binary_length'] == 4
        assert 'on_ratio' in info
    
    def test_set_thresholds(self):
        """Test setting thresholds."""
        new_thresholds = {
            'dot': (10, 20),
            'dash': (20, 40),
            'long_break': (10, 30),
            'word_break': (30, float('inf'))
        }
        
        self.decoder.set_thresholds(new_thresholds)
        
        # Verify thresholds were set in translator
        assert self.decoder.translator.thresholds == new_thresholds
    
    def test_get_thresholds(self):
        """Test getting thresholds."""
        thresholds = self.decoder.get_thresholds()
        
        assert isinstance(thresholds, dict)
        assert 'dot' in thresholds
        assert 'dash' in thresholds
    
    def test_validate_thresholds(self):
        """Test threshold validation."""
        result = self.decoder.validate_thresholds()
        assert isinstance(result, bool)
    
    def test_reset(self):
        """Test decoder reset."""
        # Set some data
        self.decoder.audio_file_path = "test.wav"
        self.decoder.processed_data = {'test': 'data'}
        self.decoder.binary_sequence = np.array([1, 0, 1])
        self.decoder.decoded_text = "TEST"
        
        # Reset
        self.decoder.reset()
        
        assert self.decoder.audio_file_path is None
        assert self.decoder.processed_data is None
        assert self.decoder.binary_sequence is None
        assert self.decoder.decoded_text is None
    
    def test_get_morse_dictionary(self):
        """Test getting Morse dictionary."""
        morse_dict = self.decoder.get_morse_dictionary()
        
        assert isinstance(morse_dict, dict)
        assert '.' in morse_dict
        assert '-' in morse_dict
    
    def test_add_morse_pattern(self):
        """Test adding Morse pattern."""
        self.decoder.add_morse_pattern('...---...', 'SOS')
        
        assert '...---...' in self.decoder.translator.morse_dict
        assert self.decoder.translator.morse_dict['...---...'] == 'SOS'
    
    def test_remove_morse_pattern(self):
        """Test removing Morse pattern."""
        # First add a pattern
        self.decoder.add_morse_pattern('...---...', 'SOS')
        
        # Then remove it
        result = self.decoder.remove_morse_pattern('...---...')
        
        assert result is True
        assert '...---...' not in self.decoder.translator.morse_dict
    
    def test_custom_initialization(self):
        """Test initialization with custom parameters."""
        custom_thresholds = {
            'dot': (5, 15),
            'dash': (15, 45),
            'long_break': (10, 30),
            'word_break': (30, float('inf'))
        }
        
        decoder = MorseDecoder(thresholds=custom_thresholds)
        
        assert decoder.translator.thresholds == custom_thresholds


