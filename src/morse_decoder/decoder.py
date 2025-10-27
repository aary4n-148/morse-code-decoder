import logging
import os
from typing import Optional, Dict, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt

from .signal_processor import SignalProcessor
from .hmm_analyzer import HMMAnalyzer
from .translator import MorseTranslator
from .constants import get_default_thresholds

logger = logging.getLogger(__name__)

class MorseDecoder:
    # Main decoder class
    
    def __init__(self, thresholds=None, signal_config=None, hmm_config=None):
        self.signal_processor = SignalProcessor(signal_config)
        self.hmm_analyzer = HMMAnalyzer(hmm_config)
        self.translator = MorseTranslator(thresholds)
        
        self.audio_file_path = None
        self.processed_data = None
        self.binary_sequence = None
        self.decoded_text = None
    
    def decode(self, file_path, method="hmm", save_results=False, output_dir=None):
        # Decode audio file to text
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.audio_file_path = file_path
        self.processed_data = self.signal_processor.process_audio_file(file_path)
        
        if method.lower() == "hmm":
            self.binary_sequence = self._decode_with_hmm()
        elif method.lower() == "threshold":
            self.binary_sequence = self._decode_with_threshold()
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.decoded_text = self.translator.decode_binary_sequence(self.binary_sequence)
        
        if save_results:
            self._save_results(output_dir)
        
        return self.decoded_text
    
    def _decode_with_hmm(self):
        signal_power = self.processed_data['signal_power']
        _, states = self.hmm_analyzer.fit_and_predict(signal_power)
        return states
    
    def _decode_with_threshold(self):
        signal_power = self.processed_data['signal_power']
        threshold = np.percentile(signal_power, 70)
        return (signal_power > threshold).astype(int)
    
    def _save_results(self, output_dir=None):
        if output_dir is None:
            output_dir = os.path.dirname(self.audio_file_path)
        
        base_name = os.path.splitext(os.path.basename(self.audio_file_path))[0]
        
        with open(os.path.join(output_dir, f"{base_name}_decoded.txt"), 'w') as f:
            f.write(self.decoded_text)
        
        if self.binary_sequence is not None:
            np.save(os.path.join(output_dir, f"{base_name}_binary.npy"), self.binary_sequence)
    
    def decode_to_file(self, file_path, output_file, method="hmm"):
        decoded_text = self.decode(file_path, method=method)
        with open(output_file, 'w') as f:
            f.write(decoded_text)
    
    def get_visualizations(self, save_plots=False, output_dir=None):
        # Generate plots
        if self.processed_data is None:
            raise ValueError("Run decode() first")
        
        figures = {}
        frequencies = self.processed_data['frequencies']
        times = self.processed_data['times']
        spectrogram = self.processed_data['spectrogram']
        signal_power = self.processed_data['signal_power']
        
        # Spectrogram
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        im = ax1.pcolormesh(times, frequencies, spectrogram, shading='gouraud')
        ax1.set_ylim(500, 2500)
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_xlabel('Time [sec]')
        ax1.set_title(f'Spectrogram of {os.path.basename(self.audio_file_path)}')
        plt.colorbar(im, ax=ax1, label='Power')
        figures['spectrogram'] = fig1
        
        # Signal power
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(times, signal_power, label='Signal Power', alpha=0.7)
        if self.binary_sequence is not None:
            ax2.step(times, self.binary_sequence, label='Binary', alpha=0.8, where='mid')
        ax2.set_xlabel('Time [sec]')
        ax2.set_ylabel('Signal Power')
        ax2.set_title(f'Signal Analysis of {os.path.basename(self.audio_file_path)}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        figures['signal_analysis'] = fig2
        
        # Frequency analysis
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        mean_power = np.mean(spectrogram, axis=1)
        ax3.plot(frequencies, mean_power)
        ax3.axvline(self.processed_data['dominant_frequency'], color='red', 
                   linestyle='--', label=f"Dominant: {self.processed_data['dominant_frequency']:.1f} Hz")
        ax3.set_xlabel('Frequency [Hz]')
        ax3.set_ylabel('Power')
        ax3.set_title('Frequency Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        figures['frequency_analysis'] = fig3
        
        if save_plots:
            if output_dir is None:
                output_dir = os.path.dirname(self.audio_file_path)
            base_name = os.path.splitext(os.path.basename(self.audio_file_path))[0]
            for name, fig in figures.items():
                filename = os.path.join(output_dir, f"{base_name}_{name}.png")
                fig.savefig(filename, dpi=300, bbox_inches='tight')
        
        return figures
    
    def get_decoding_info(self):
        if self.processed_data is None:
            return {}
        
        info = {
            'audio_file': self.audio_file_path,
            'sample_rate': self.processed_data['samplerate'],
            'duration': self.processed_data['duration'],
            'dominant_frequency': self.processed_data['dominant_frequency'],
            'decoded_text': self.decoded_text,
            'signal_length': len(self.processed_data['signal_power']),
        }
        
        if self.binary_sequence is not None:
            info['binary_length'] = len(self.binary_sequence)
            info['on_ratio'] = np.mean(self.binary_sequence)
        
        return info
    
    def set_thresholds(self, thresholds):
        self.translator.set_thresholds(thresholds)
    
    def get_thresholds(self):
        return self.translator.get_thresholds()
    
    def validate_thresholds(self):
        return self.translator.validate_thresholds()
    
    def reset(self):
        self.audio_file_path = None
        self.processed_data = None
        self.binary_sequence = None
        self.decoded_text = None
        self.hmm_analyzer.reset_model()
    
    def get_morse_dictionary(self):
        return self.translator.get_morse_dictionary()
    
    def add_morse_pattern(self, pattern, character):
        self.translator.add_morse_pattern(pattern, character)
    
    def remove_morse_pattern(self, pattern):
        return self.translator.remove_morse_pattern(pattern)


