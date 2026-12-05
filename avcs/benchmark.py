"""AVCS Benchmark CLI Entry Point."""
from __future__ import annotations

from forge.vision.cortex.benchmark_real_desktop import main as benchmark_main

def main() -> None:
    benchmark_main()

if __name__ == "__main__":
    main()

