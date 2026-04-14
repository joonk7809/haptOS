#!/usr/bin/env python3
"""
Hello HAPTOS - Minimal Example

The simplest possible HAPTOS program.

Truthfulness note:
    This delegates to `haptos.demo()`, which currently uses the legacy public
    package path and may exit early if required demo assets/checkpoints are not
    present in the repo.
"""

import haptos

# Run built-in demo
if __name__ == "__main__":
    print("Hello HAPTOS!")
    print()
    haptos.demo(duration=1.0)
