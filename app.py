#!/usr/bin/env python3
"""
Garmin Wrapped - Main Entry Point

Instagram-style vertical story viewer for Garmin fitness data.
Run with: streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path if needed (though usually Python handles the local dir)
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import and run the main app
from src.app.wrapped_ui import main

if __name__ == "__main__":
    main()
