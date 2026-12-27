"""Record or choose a sound, get `accepted.wav`. Runs only on this computer.
python -m component1.app [--port 8527] [--open]
Recordings are kept in component1/recordings until the person deletes them on the page."""
from __future__ import annotations
import argparse, re, shutil, socket, sys, threading, uuid, webbrowser
from pathlib import Path
from typing import Any, Optional
import anyio, uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
from . import prepare
HERE = Path(__file__).resolve().parent; KEEP = HERE.parent / "recordings"; MOST = 25 * 1024 * 1024; SID = re.compile(r"[0-9a-f]{16}")

def folder(sid: str) -> Optional[Path]: d = KEEP / sid; return d if SID.fullmatch(sid) and d.is_dir() else None
def bad(message: str, code: int = 400) -> JSONResponse: return JSONResponse({"error": message}, status_code=code)
async def page(_: Request) -> FileResponse: return FileResponse(HERE / "page.html", headers={"Cache-Control": "no-store"})
async def record(q: Request) -> JSONResponse:
    raw = bytearray()
    async for part in q.stream():
        raw += part
        if len(raw) > MOST: return bad("This file is too big. Please use one under 25 MB.", 413)
    if raw[:4] != b"RIFF": return bad("Please record your voice first.")
    sid = uuid.uuid4().hex[:16]; d = KEEP / sid; d.mkdir(parents=True); (KEEP / ".gitignore").write_text("*\n"); (d / "input.wav").write_bytes(raw)
    try: r = await anyio.to_thread.run_sync(prepare, d / "input.wav", d)
    except Exception as e: print(f"failed: {e!r}", file=sys.stderr); shutil.rmtree(d, ignore_errors=True); return bad("Something went wrong with this recording. Please try again.", 500)
    if not r["accepted_audio"]: shutil.rmtree(d, ignore_errors=True)
    return JSONResponse(dict(id=sid, ready=bool(r["accepted_audio"]), message=r["message"], warnings=r["warnings"], changes=len(r["changes"])))
async def sound(q: Request) -> Any:
    d, n = folder(q.path_params["sid"]), q.path_params["name"]; f = d and d / f"{n}.wav"
    return FileResponse(f, media_type="audio/wav", headers={"Cache-Control": "no-store"}) if f and n in ("input", "accepted") and f.is_file() else bad("That recording is no longer here.", 404)
async def forget(q: Request) -> JSONResponse:
    d = folder(q.path_params["sid"])
    if d: shutil.rmtree(d)
    return JSONResponse({"ok": True})
app = Starlette(routes=[Route("/", page), Route("/api/record", record, methods=["POST"]), Route("/api/{sid}/{name}.wav", sound), Route("/api/{sid}", forget, methods=["DELETE"])], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])])

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8527); a.add_argument("--open", action="store_true"); o = a.parse_args()
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", o.port)) == 0: sys.exit(f"Port {o.port} is already in use. Try another one with --port.")
    if o.open: threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{o.port}"]).start()
    print(f"Open http://127.0.0.1:{o.port}"); uvicorn.run(app, host="127.0.0.1", port=o.port, log_level="warning")
