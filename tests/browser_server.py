"""Give each Playwright run its own port and let Playwright open the browser."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.server import serve

if __name__ == "__main__":
    serve(port=0, open_browser=False)
