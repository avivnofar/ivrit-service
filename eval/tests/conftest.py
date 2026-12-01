import sys
from pathlib import Path

# run_eval.py imports `normalize` as a sibling module, the way it runs as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
