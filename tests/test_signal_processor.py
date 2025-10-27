"""
Tests for signal processing module.
"""

import pytest
import numpy as np
import tempfile
import wave
import os
from unittest.mock import patch, mock_open

from morse_decoder.signal_processor import SignalProcessor


class TestSignalProcessor:
    """Test cases for SignalProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = SignalProcessor()
        
        # Create a simple test audio signal
        self.sample_rate = 44100
        self.duration = 1.0  # 1 second
        self.frequency = 1000  # 1 kHz
        self.t = np.linspace(0, self.duration, int(self.sample_rate * self.duration))
        self.test_signal = np.sin(2 * np.pi * self.frequency * self.t)
        
    def create_test_wav_file(self, signal_data, sample_rate):
        """Create a temporary WAV file for testing."""
        # Normalize and convert to 16-bit PCM
        signal_data = (signal_data * 32767).astype(np.int16)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            with wave.open(tmp_file.name, 'w') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(signal_data.tobytes())
            return tmp_file.name
    
    def test_initialization(self):
        """Test SignalProcessor initialization."""
        processor = SignalProcessor()
        assert processor.audio_data is None
        assert processor.samplerate is None
        assert processor.duration is None
        assert processor.config is not None
    
    def test_load_audio_file(self):
        """Test audio file loading."""
        # Create test WAV file
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            # Load the audio file
            audio_data, samplerate, duration = self.processor.load_audio_file(wav_file)
            
            # Verify results
            assert len(audio_data) > 0
            assert samplerate == self.sample_rate
            assert abs(duration - self.duration) < 0.01  # Allow small tolerance
            
            # Verify that data is normalized
            assert np.max(np.abs(audio_data)) <= 1.0
            
        finally:
            os.unlink(wav_file)
    
    def test_load_audio_file_not_found(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            self.processor.load_audio_file("nonexistent.wav")
    
    def test_compute_spectrogram(self):
        """Test spectrogram computation."""
        # Load test audio
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            self.processor.load_audio_file(wav_file)
            frequencies, times, spectrogram = self.processor.compute_spectrogram()
            
            # Verify spectrogram properties
            assert len(frequencies) > 0
            assert len(times) > 0
            assert spectrogram.shape == (len(frequencies), len(times))
            assert np.all(spectrogram >= 0)  # Power should be non-negative
            
        finally:
            os.unlink(wav_file)
    
    def test_find_dominant_frequency(self):
        """Test dominant frequency detection."""
        # Create a spectrogram with known dominant frequency
        frequencies = np.linspace(0, 2000, 100)
        spectrogram = np.random.random((100, 50)) * 0.1
        spectrogram[30, :] += 1.0  # Make frequency index 30 dominant
        
        freq_index, dominant_freq = self.processor.find_dominant_frequency(spectrogram, frequencies)
        
        assert freq_index == 30
        assert dominant_freq == frequencies[30]
    
    def test_extract_frequency_signal(self):
        """Test frequency signal extraction."""
        spectrogram = np.random.random((10, 100))
        freq_index = 5
        
        signal = self.processor.extract_frequency_signal(spectrogram, freq_index)
        
        assert len(signal) == 100
        assert np.array_equal(signal, spectrogram[freq_index])
    
    def test_smooth_signal(self):
        """Test signal smoothing."""
        # Create noisy signal
        clean_signal = np.sin(np.linspace(0, 4*np.pi, 100))
        noise = np.random.normal(0, 0.1, 100)
        noisy_signal = clean_signal + noise
        
        smoothed = self.processor.smooth_signal(noisy_signal, sigma=1.0)
        
        assert len(smoothed) == len(noisy_signal)
        # Smoothed signal should be less noisy
        assert np.std(smoothed) < np.std(noisy_signal)
    
    def test_normalize_signal(self):
        """Test signal normalization."""
        # Create test signal
        signal = np.array([1, 2, 3, 4, 5])
        normalized = self.processor.normalize_signal(signal)
        
        # Check normalization properties
        assert abs(np.mean(normalized)) < 1e-10  # Mean should be ~0
        assert abs(np.std(normalized) - 1.0) < 1e-10  # Std should be ~1
    
    def test_normalize_signal_zero_std(self):
        """Test normalization with zero standard deviation."""
        signal = np.array([5, 5, 5, 5, 5])  # Constant signal
        normalized = self.processor.normalize_signal(signal)
        
        # Should return original signal when std is zero
        assert np.array_equal(normalized, signal)
    
    def test_process_audio_file_complete_pipeline(self):
        """Test complete audio processing pipeline."""
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            results = self.processor.process_audio_file(wav_file)
            
            # Check all expected keys are present
            expected_keys = [
                'audio_data', 'samplerate', 'duration', 'frequencies',
                'times', 'spectrogram', 'dominant_frequency', 'frequency_index',
                'signal_power'
            ]
            
            for key in expected_keys:
                assert key in results
            
            # Verify data types and values
            assert isinstance(results['audio_data'], np.ndarray)
            assert isinstance(results['samplerate'], int)
            assert isinstance(results['duration'], float)
            assert isinstance(results['dominant_frequency'], float)
            assert isinstance(results['frequency_index'], (int, np.integer))
            
        finally:
            os.unlink(wav_file)
    
    def test_process_audio_file_no_preprocessing(self):
        """Test audio processing without smoothing and normalization."""
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            results = self.processor.process_audio_file(wav_file, smooth=False, normalize=False)
            
            # Signal should still be processed but not smoothed/normalized
            assert 'signal_power' in results
            assert len(results['signal_power']) > 0
            
        finally:
            os.unlink(wav_file)
    
    def test_compute_spectrogram_custom_parameters(self):
        """Test spectrogram computation with custom parameters."""
        wav_file = self.create_test_wav_file(self.test_signal, self.sample_rate)
        
        try:
            self.processor.load_audio_file(wav_file)
            
            # Test with custom parameters
            frequencies, times, spectrogram = self.processor.compute_spectrogram(
                nperseg=256, noverlap=128, window='hann'
            )
            
            assert len(frequencies) > 0
            assert len(times) > 0
            assert spectrogram.shape == (len(frequencies), len(times))
            
        finally:
            os.unlink(wav_file)
    
    def test_compute_spectrogram_no_audio_data(self):
        """Test spectrogram computation without loaded audio."""
        with pytest.raises(ValueError, match="No audio data available"):
            self.processor.compute_spectrogram()
    
    def test_compute_spectrogram_no_sample_rate(self):
        """Test spectrogram computation without sample rate."""
        self.processor.audio_data = self.test_signal
        # Don't set samplerate
        
        with pytest.raises(ValueError, match="No sample rate available"):
            self.processor.compute_spectrogram()
