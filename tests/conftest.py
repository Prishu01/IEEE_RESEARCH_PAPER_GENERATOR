import asyncio
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Ensure backend directory is in sys.path
backend_dir = Path(__file__).resolve().parents[1] / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Ensure portable dot binary in .venv is in PATH
local_dot_bin = Path(__file__).resolve().parents[1] / ".venv" / "graphviz" / "Graphviz-12.2.1-win64" / "bin"
if local_dot_bin.exists():
    bin_str = str(local_dot_bin)
    if bin_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
