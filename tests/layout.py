"""The loader must reject incomplete GGUF data before starting a conversation."""
from pathlib import Path
import struct
import subprocess
import tempfile
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from backend.library import identify

header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
with tempfile.TemporaryDirectory() as directory:
    model = Path(directory) / "malformed.gguf"
    # The catalog recognizes Dory2 by architecture, but a header without
    # tensors must never be accepted for inference.
    key = b"general.architecture"
    dory = (struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key)) + key
            + struct.pack("<IQ", 8, 5) + b"dory2")
    model.write_bytes(dory)
    assert identify(model) == (model, "dory")
    for data in (dory, b"", b"GGUF", header, header + bytes(63),
                 header + struct.pack("<Q", 2**64 - 1)):
        model.write_bytes(data)
        proc = subprocess.run([root / "build/cpu-worker", "lfm", model, "512"],
                              input=b"", capture_output=True, timeout=5)
        if proc.returncode != 1 or b"Unsupported" not in proc.stderr:
            raise RuntimeError((proc.returncode, proc.stderr))
print("Malformed GGUF checks passed")
