"""Notes of a SUNG recording from GAME (Team OpenVPI, MIT licence, not our work), asked through a helper that stays loaded.
Returns None when GAME is not installed or fails; the caller then uses our own finder and says so."""
from __future__ import annotations
import atexit, json, queue, subprocess, sys, threading
from pathlib import Path
from typing import List, Optional
ROOT = Path(__file__).resolve().parents[3] / "checkpoints/melody-extraction"; CODE = ROOT / "tools/GAME"; MODEL = ROOT / "models/GAME-1.0-medium/model.pt"; PY = [Path(__file__).resolve().parents[2] / "models_and_tools/melody-extraction/.venv-game/Scripts/python.exe", ROOT / ".venv-game/Scripts/python.exe"]
NAME = "GAME 1.0 medium (Team OpenVPI, MIT licence)"; _LOCK = threading.Lock(); _P = None; _Q: "queue.Queue[str]" = queue.Queue(); why = ""

def close() -> None:
    global _P
    if _P is not None:
        try: _P.stdin.close(); _P.wait(5)
        except Exception: _P.kill()
    _P = None

def _start() -> None:
    global _P, _Q
    py = next((p for p in PY if p.is_file()), None)
    if py is None or not MODEL.is_file(): raise RuntimeError("GAME is not installed here")
    _Q = q = queue.Queue(); _P = p = subprocess.Popen([str(py), "-W", "ignore", "-X", "utf8", "-B", str(Path(__file__).with_name("game_worker.py")), str(CODE), str(MODEL)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
    def pump() -> None:
        for line in p.stdout: q.put(line)
        q.put("")
    threading.Thread(target=pump, daemon=True).start()
    if not json.loads(q.get(timeout=120) or "{}").get("ready"): raise RuntimeError("GAME did not start")

def notes(path: Path, seconds: float = 20., wait: float = 120.) -> Optional[List[List[float]]]:
    """[[start, end, semitone], ...] or None; the reason is then in `why`"""
    global why
    with _LOCK:
        try:
            if _P is None or _P.poll() is not None: _start()
            _P.stdin.write(json.dumps(dict(path=str(Path(path).resolve()), seconds=seconds)) + "\n"); _P.stdin.flush(); r = json.loads(_Q.get(timeout=wait) or '{"error": "GAME stopped"}')
            if "error" in r: raise RuntimeError(r["error"])
            why = ""; return r["notes"]
        except Exception as e: why = str(e) or type(e).__name__; close(); return None
def warm() -> None:
    """loads GAME ahead of time, so that the first singer does not wait for it"""
    with _LOCK:
        try:
            if _P is None or _P.poll() is not None: _start()
        except Exception: close()
atexit.register(close)
