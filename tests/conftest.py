import sys
from pathlib import Path

# Make the project root importable (so `import agent` and `import config` work).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
