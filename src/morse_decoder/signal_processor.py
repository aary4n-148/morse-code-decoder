"""
Signal processing module for Morse code decoder.

This module handles audio loading, spectrogram computation, frequency analysis,
and signal preprocessing for Morse code detection.
"""

import wave
import logging
from typing import Tuple, Optional, Dict, Any
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .constants import AUDIO_CONFIG, get_audio_config

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Handles signal processing operations for Morse code audio files.
    
    This class provides methods for loading audio files, computing spectrograms,
    detecting dominant frequencies, and preprocessing signals for analysis.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the signal processor with configuration.
        
        Args:
            config: Optional configuration dictionary. If None, uses defaults.
        """
        self.config = config or get_audio_config()
        self.audio_data: Optional[np.ndarray] = None
        self.samplerate: Optional[int] = None
        self.duration: Optional[float] = None
        
    def load_audio_file(self, file_path: str) -> Tuple[np.ndarray, int, float]:
        """
        Load audio data from a WAV file.
        
        Args:
            file_path: Path to the WAV file to load.
            
        Returns:
            Tuple of (normalized_amplitudes, samplerate, duration).
            
        Raises:
            FileNotFoundError: If the audio file doesn't exist.
            ValueError: If the audio file format is not supported.
        """
        try:
            with wave.open(file_path, 'rb') as wav_file:
                metadata = wav_file.getparams()
                frames = wav_file.readframes(metadata.nframes)
                
            # Extract audio parameters
            self.samplerate = metadata.framerate
            self.duration = metadata.nframes / self.samplerate
            
            # Convert raw PCM data to normalized amplitudes
            pcm_samples = np.frombuffer(frames, dtype="<h")
            self.audio_data = pcm_samples[::2] / (2 ** 15)  # Take every other sample and normalize
            
            logger.info(f"Loaded audio file: {file_path}")
            logger.info(f"Sample rate: {self.samplerate} Hz, Duration: {self.duration:.2f} s")
            
            return self.audio_data, self.samplerate, self.duration
            
        except FileNotFoundError:
            logger.error(f"Audio file not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading audio file {file_path}: {str(e)}")
            raise ValueError(f"Unable to load audio file: {str(e)}")
    
    def compute_spectrogram(self, audio_data: Optional[np.ndarray] = None, 
                           samplerate: Optional[int] = None,
                           **kwargs) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute spectrogram of the audio signal.
        
        Args:
            audio_data: Audio signal data. If None, uses loaded data.
            samplerate: Sample rate of the audio. If None, uses loaded sample rate.
            **kwargs: Additional parameters to override config.
            
        Returns:
            Tuple of (frequencies, times, spectrogram).
        """
        if audio_data is None:
            if self.audio_data is None:
                raise ValueError("No audio data available. Load audio file first.")
            audio_data = self.audio_data
            
        if samplerate is None:
            if self.samplerate is None:
                raise ValueError("No sample rate available. Load audio file first.")
            samplerate = self.samplerate
        
        # Get spectrogram parameters
        spec_config = self.config['spectrogram'].copy()
        spec_config.update(kwargs)
        
        # Compute spectrogram
        f, t, Sxx = signal.spectrogram(
            audio_data,
            fs=samplerate,
            window=spec_config['window'],
            nperseg=spec_config['nperseg'],
            noverlap=spec_config['noverlap']
        )
        
        # Apply noise threshold
        threshold = spec_config['threshold']
        Sxx[Sxx < threshold] = 0
        
        logger.info(f"Computed spectrogram: {Sxx.shape[0]} frequencies, {Sxx.shape[1]} time bins")
        
        return f, t, Sxx
    
    def find_dominant_frequency(self, spectrogram: np.ndarray, 
                               frequencies: np.ndarray) -> Tuple[int, float]:
        """
        Find the dominant frequency in the spectrogram.
        
        Args:
            spectrogram: 2D spectrogram array.
            frequencies: Frequency array corresponding to spectrogram rows.
            
        Returns:
            Tuple of (frequency_index, frequency_value).
        """
        # Compute mean power density across time for each frequency
        mean_power = np.mean(spectrogram, axis=1)
        
        # Find frequency with maximum power
        signal_index = np.argmax(mean_power)
        dominant_freq = frequencies[signal_index]
        
        logger.info(f"Dominant frequency: {dominant_freq:.1f} Hz (index: {signal_index})")
        
        return signal_index, dominant_freq
    
    def extract_frequency_signal(self, spectrogram: np.ndarray, 
                                frequency_index: int) -> np.ndarray:
        """
        Extract signal power at a specific frequency over time.
        
        Args:
            spectrogram: 2D spectrogram array.
            frequency_index: Index of the frequency to extract.
            
        Returns:
            1D array of signal power over time.
        """
        return spectrogram[frequency_index]
    
    def smooth_signal(self, signal_data: np.ndarray, 
                     sigma: Optional[float] = None) -> np.ndarray:
        """
        Apply Gaussian smoothing to reduce noise.
        
        Args:
            signal_data: 1D signal array to smooth.
            sigma: Standard deviation for Gaussian filter. If None, uses config default.
            
        Returns:
            Smoothed signal array.
        """
        if sigma is None:
            sigma = self.config['filtering']['gaussian_sigma']
            
        smoothed = gaussian_filter1d(signal_data, sigma=sigma)
        
        logger.debug(f"Applied Gaussian smoothing with sigma={sigma}")
        
        return smoothed
    
    def normalize_signal(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply Z-score normalization to signal data.
        
        Args:
            signal_data: 1D signal array to normalize.
            
        Returns:
            Normalized signal array with mean=0, std=1.
        """
        mean_val = np.mean(signal_data)
        std_val = np.std(signal_data)
        
        if std_val == 0:
            logger.warning("Signal has zero standard deviation, returning original data")
            return signal_data
            
        normalized = (signal_data - mean_val) / std_val
        
        logger.debug(f"Normalized signal: mean={mean_val:.4f}, std={std_val:.4f}")
        
        return normalized
    
    def process_audio_file(self, file_path: str, 
                          smooth: bool = True,
                          normalize: bool = True) -> Dict[str, Any]:
        """
        Complete audio processing pipeline.
        
        Args:
            file_path: Path to the WAV file to process.
            smooth: Whether to apply Gaussian smoothing.
            normalize: Whether to apply Z-score normalization.
            
        Returns:
            Dictionary containing processed data and metadata.
        """
        # Load audio file
        audio_data, samplerate, duration = self.load_audio_file(file_path)
        
        # Compute spectrogram
        frequencies, times, spectrogram = self.compute_spectrogram(audio_data, samplerate)
        
        # Find dominant frequency
        freq_index, dominant_freq = self.find_dominant_frequency(spectrogram, frequencies)
        
        # Extract signal at dominant frequency
        signal_power = self.extract_frequency_signal(spectrogram, freq_index)
        
        # Apply optional preprocessing
        if smooth:
            signal_power = self.smooth_signal(signal_power)
            
        if normalize:
            signal_power = self.normalize_signal(signal_power)
        
        # Store results
        self.audio_data = audio_data
        self.samplerate = samplerate
        self.duration = duration
        
        return {
            'audio_data': audio_data,
            'samplerate': samplerate,
            'duration': duration,
            'frequencies': frequencies,
            'times': times,
            'spectrogram': spectrogram,
            'dominant_frequency': dominant_freq,
            'frequency_index': freq_index,
            'signal_power': signal_power
        }


