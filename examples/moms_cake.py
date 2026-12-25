#!/usr/bin/env python3
"""Example: render the "MOM'S CAKE!!" family story.

Usage:
    python examples/moms_cake.py --preview     # contact sheet + cover only
    python examples/moms_cake.py               # full video into ./output
    python examples/moms_cake.py --output out  # full video into ./out

The story beats, characters and timing are described in examples/story.json;
the animation itself lives in stick_tales/engine.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stick_tales.engine import main

if __name__ == "__main__":
    main()
