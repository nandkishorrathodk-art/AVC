"""End-to-End System 2 (LLM) + System 1 (AVCS Eyes & Hands) Live Closed-Loop Demo.

Re-exports and launches the canonical demo in avcs.demo_system2.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avcs.demo_system2 import main, run_avcs_system2_demo

__all__ = ["main", "run_avcs_system2_demo"]


if __name__ == "__main__":
    main()
