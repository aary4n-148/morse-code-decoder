# Morse Code Decoder

Decodes Morse code from WAV files using signal processing and HMM.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Decode a file:
```bash
python main.py audio/morsecode.wav
```

Save output to file:
```bash
python main.py audio/morsecode.wav --output decoded.txt
```

Generate plots:
```bash
python main.py audio/morsecode.wav --visualize
```

## How it works

1. Load audio file and compute spectrogram
2. Find dominant frequency
3. Extract signal power over time
4. Detect on/off states using HMM or threshold
5. Convert to Morse code patterns
6. Translate to text

## Methods

- **HMM**: Uses Hidden Markov Model for state detection (default)
- **threshold**: Simple thresholding method

## Files

- `decoder.py` - Main decoder class
- `signal_processor.py` - Audio processing
- `hmm_analyzer.py` - HMM implementation
- `translator.py` - Morse to text conversion
- `constants.py` - Configuration
