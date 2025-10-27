#!/usr/bin/env python3
# Morse Code Decoder CLI

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from morse_decoder import MorseDecoder

def setup_logging(verbose=False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format='%(levelname)s: %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Decode Morse code from WAV files")
    
    parser.add_argument("input_file", help="Input WAV file")
    parser.add_argument("--output", "-o", help="Output file")
    parser.add_argument("--method", "-m", choices=["hmm", "threshold"], default="hmm")
    parser.add_argument("--visualize", "-v", action="store_true", help="Save plots")
    parser.add_argument("--save-results", "-s", action="store_true")
    parser.add_argument("--output-dir", "-d", help="Output directory")
    parser.add_argument("--verbose", action="store_true")
    
    args = parser.parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(args.input_file):
        logger.error(f"File not found: {args.input_file}")
        sys.exit(1)
    
    try:
        decoder = MorseDecoder()
        decoded_text = decoder.decode(
            args.input_file,
            method=args.method,
            save_results=args.save_results,
            output_dir=args.output_dir
        )
        
        if args.output:
            with open(args.output, 'w') as f:
                f.write(decoded_text)
        else:
            print(decoded_text)
        
        if args.visualize:
            decoder.get_visualizations(save_plots=True, output_dir=args.output_dir)
        
    except Exception as e:
        logger.error(str(e))
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()