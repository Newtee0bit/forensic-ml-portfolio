"""Run inside a fresh Colab CPU session."""
import json
import subprocess
import sys
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "open-clip-torch"])
sys.path.insert(0, "/content")
from demo_gradio import PhotoGeolocator, Image

base = Path("/content")
locator = PhotoGeolocator(base/"geo_mlp_50k.pt", base/"geo_cells_1000.npz", device="cpu")
with Image.open(base/"street.jpg") as photo:
    summary, url, rows = locator.predict(photo)
import base64
payload = json.dumps(dict(summary=summary, url=url, top=rows)).encode()
print("RESULT_BEGIN" + base64.b64encode(payload).decode() + "RESULT_END", flush=True)
