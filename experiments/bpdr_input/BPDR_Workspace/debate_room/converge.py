"""Convergence checker. Exit 0 = converged, 1 = keep debating.  Usage: python debate_room/converge.py [--max-turns 80]

Converged when ALL hold:
  1. Every critical/major issue is closed (resolved / accepted-risk / rejected) OR carries 'DIAGNOSIS AGREED'
     in its note (execution then waits for OWNER and is listed as owner-gated).
  2. Every active agent (authors of the last 8 turns, excluding OWNER) has posted a turn of type 'summary'
     containing the word SIGN-OFF AFTER the latest non-summary turn by anyone.
Stalemate (stop and escalate to OWNER) when turns >= --max-turns.
"""
import argparse, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--max-turns", type=int, default=80)
args = ap.parse_args()

issues = json.loads((ROOT / "ledger.json").read_text("utf-8"))["issues"]
turns = []
for f in sorted((ROOT / "transcript").glob("*.md")):
    t = f.read_text("utf-8")
    m = re.match(r"---\n(.*?)\n---\n\n(.*)", t, re.S)
    h = dict(x.split(": ", 1) for x in m.group(1).splitlines())
    turns.append((h, m.group(2)))

blocking, gated = [], []
for i in issues:
    if i["severity"] in ("critical", "major") and i["status"] == "open":
        (gated if "DIAGNOSIS AGREED" in i.get("resolution", "") else blocking).append(i["id"])

active = {h["author"] for h, _ in turns[-8:]} - {"OWNER"}
last_work = max((int(h["turn"]) for h, _ in turns if h["type"] != "summary" and h["author"] != "OWNER"), default=0)
signed = {h["author"] for h, b in turns
          if h["type"] == "summary" and int(h["turn"]) > last_work and "SIGN-OFF" in b.upper().replace("SIGN OFF","SIGN-OFF")}
unsigned = sorted(active - signed)

print(f"turns={len(turns)} blocking={blocking} owner-gated={gated} unsigned={unsigned}")
if len(turns) >= args.max_turns:
    print("STALEMATE: turn cap reached, escalate to OWNER"); sys.exit(2)
if not blocking and not unsigned:
    print("CONVERGED: debate complete; remaining items are owner-gated execution"); sys.exit(0)
print("CONTINUE"); sys.exit(1)
