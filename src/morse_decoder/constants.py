from typing import Dict, Tuple

# Morse code dictionary
MORSE_DICT = {
    # Letters
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E',
    '..-.': 'F', '--.': 'G', '....': 'H', '..': 'I', '.---': 'J',
    '-.-': 'K', '.-..': 'L', '--': 'M', '-.': 'N', '---': 'O',
    '.--.': 'P', '--.-': 'Q', '.-.': 'R', '...': 'S', '-': 'T',
    '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X', '-.--': 'Y',
    '--..': 'Z',
    
    # Numbers
    '-----': '0', '.----': '1', '..---': '2', '...--': '3', '....-': '4',
    '.....': '5', '-....': '6', '--...': '7', '---..': '8', '----.': '9',
    
    # Symbols
    '..--..': '?', '-...-': '=', '...-.': 'SN', '--.-.-.': 'QR'
}

TEXT_TO_MORSE = {v: k for k, v in MORSE_DICT.items()}

DEFAULT_THRESHOLDS = {
    'dot': (15, 30),
    'dash': (30, 90),
    'short_break': (None, None),
    'long_break': (15, 55),
    'word_break': (55, float('inf'))
}

AUDIO_CONFIG = {
    'default_samplerate': 44100,
    'spectrogram': {
        'nperseg': 512,
        'noverlap': 384,
        'window': 'hann',
        'threshold': 1.5e-6
    },
    'filtering': {
        'gaussian_sigma': 2
    }
}

HMM_CONFIG = {
    'n_components': 2,
    'covariance_type': 'diag',
    'n_iter': 100,
    'random_state': 42
}

MORSE_SEPARATORS = {
    'letter_break': "''",
    'word_break': '/'
}

def get_morse_dict():
    return MORSE_DICT.copy()

def get_text_to_morse_dict():
    return TEXT_TO_MORSE.copy()

def get_default_thresholds():
    return DEFAULT_THRESHOLDS.copy()

def get_audio_config():
    return AUDIO_CONFIG.copy()

def get_hmm_config():
    return HMM_CONFIG.copy()


