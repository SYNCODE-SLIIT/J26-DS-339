"""Emit one line per NEW turn written by someone other than --me. Run under Monitor so the agent wakes on each reply.
  python debate_room/watch_turns.py --me A
Exits (and emits a final line) when converge.py reports CONVERGED or STALEMATE.
"""
import argparse, pathlib, re, subprocess, sys, time

ROOT = pathlib.Path(__file__).parent
TX = ROOT / "transcript"
ap = argparse.ArgumentParser()
ap.add_argument("--me", default="A")
args = ap.parse_args()

seen = {f.name for f in TX.glob("*.md")}
while True:
    time.sleep(5)
    for f in sorted(TX.glob("*.md")):
        if f.name in seen:
            continue
        time.sleep(2)  # let the writer finish
        seen.add(f.name)
        m = re.match(r"\d+_([A-Z]+)_(\w[\w-]*)\.md", f.name)
        author, typ = (m.group(1), m.group(2)) if m else ("?", "?")
        if author != args.me:
            print(f"NEW TURN {f.name} by {author} [{typ}] - read it and reply", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "converge.py")], capture_output=True, text=True)
    if r.returncode in (0, 2):
        print(r.stdout.strip(), flush=True)
        break
