"""Loopback portfolio host. Each explicit prediction runs in a temporary Colab CPU runtime."""
import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GEO_SRC = ROOT / "src" / "geolocation"
ARTIFACTS = ROOT / "artifacts" / "geolocation"
HOST = "127.0.0.1:8765"
WSL_DISTRO = os.environ.get("WSL_DISTRO", "Ubuntu")
COLAB_CLI = os.environ.get("COLAB_CLI", "$HOME/.local/bin/colab")
LOCK = threading.Lock()

PUBLIC = {"/web/index.html", "/web/styles.css", "/web/app.js", "/README.md"}
for href in re.findall(r'(?:href|src)="(\.\./[^"]+)"', (ROOT / "web" / "index.html").read_text(encoding="utf8")):
    PUBLIC.add("/" + href[3:])


def predict(data: bytes) -> dict:
    session = "photo-" + uuid.uuid4().hex[:12]

    def cli(action: str, *args: str) -> bytes:
        cmd = [
            "wsl.exe", "-d", WSL_DISTRO, "--", "bash", "-lc",
            f'exec /usr/bin/timeout 600 "{COLAB_CLI}" "$@"', "_",
            action, *([] if action == "sessions" else ["-s", session]), *args,
        ]
        return subprocess.run(
            cmd, cwd=ROOT, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
        ).stdout

    weights = ["geo_mlp_50k.pt", "geo_cells_1000.npz"]
    if not all((ARTIFACTS / name).is_file() for name in weights):
        raise FileNotFoundError(f"Missing checkpoint pair in {ARTIFACTS}")

    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
        temp = Path(folder)
        (temp / "street.jpg").write_bytes(data)

        def local(p: Path) -> str:
            return p.relative_to(ROOT).as_posix()

        try:
            cli("new")
            for p in [GEO_SRC / "demo_gradio.py", *(ARTIFACTS / f for f in weights), temp / "street.jpg"]:
                cli("upload", local(p), "/content/" + p.name)
            output = cli("exec", "--timeout", "480", "-f", local(GEO_SRC / "predict_cpu.py"))
            payload = output.split(b"RESULT_BEGIN")[-1].split(b"RESULT_END")[0]
            return json.loads(base64.b64decode(payload))
        finally:
            cli("stop")
            if session.encode() in cli("sessions"):
                raise RuntimeError("Colab session is still active")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_head(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.path = "/web/index.html"
            self.send_response(302)
            self.send_header("Location", "/web/index.html#demo-hub")
            self.end_headers()
            return
        if self.headers.get("Host") != HOST or path not in PUBLIC:
            return self.send_error(404)
        return super().send_head()

    def do_POST(self):
        if (
            self.path != "/predict"
            or self.headers.get("Origin") != "http://" + HOST
            or self.headers.get("Host") != HOST
            or self.headers.get("X-Use-Colab") != "yes"
            or self.headers.get("Content-Type") != "image/jpeg"
        ):
            return self.send_error(403)
        n = self.headers.get("Content-Length", "")
        if not n.isdecimal() or not 0 < int(n) <= 5_000_000:
            return self.send_error(413)
        if not LOCK.acquire(False):
            return self.send_error(409)
        try:
            self.connection.settimeout(15)
            data = self.rfile.read(int(n))
            if not data.startswith(b"\xff\xd8\xff") or len(data) != int(n):
                return self.send_error(400)
            result = json.dumps(predict(data)).encode()
        except Exception:
            import traceback
            traceback.print_exc()
            return self.send_error(502)
        finally:
            LOCK.release()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(result)


if __name__ == "__main__":
    print(f"Serving portfolio at http://{HOST}/")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()