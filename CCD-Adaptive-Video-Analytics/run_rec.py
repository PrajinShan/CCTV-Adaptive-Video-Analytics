import os
import sys
from pathlib import Path

REPO = Path(r"C:\Users\praji\OneDrive\Documents\PROJECTS\CCTV project\CCD-Adaptive-Video-Analytics")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

# Verify the files we depend on exist before launching.
for name in ["config.py", "src", "src/engine.py", "src/glass.py",
             "src/webserver.py", "src/smart_source.py", "recorder.py"]:
    p = REPO / name
    if not p.exists():
        raise SystemExit(f"missing required file: {p}")

import recorder  # noqa: E402

if __name__ == "__main__":
    recorder.main()
