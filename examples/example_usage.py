#!/usr/bin/env python3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from morse_decoder import MorseDecoder


def example_basic_usage():
    print("=== Basic Usage ===")
    decoder = MorseDecoder()
    
    audio_dir = Path(__file__).parent.parent / "audio"
    if not audio_dir.exists():
        print("No audio directory found")
        return
    
    audio_files = list(audio_dir.glob("*.wav"))
    if not audio_files:
        print("No WAV files found")
        return
    
    audio_file = audio_files[0]
    print(f"Decoding: {audio_file.name}")
    
    try:
        decoded_text = decoder.decode(str(audio_file), method="hmm")
        print(f"Result: '{decoded_text}'")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    example_basic_usage()

