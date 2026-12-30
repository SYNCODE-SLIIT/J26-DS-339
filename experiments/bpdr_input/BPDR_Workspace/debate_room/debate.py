"""Debate Room CLI. Stamps authorship on every turn and issue.

  python debate_room/debate.py post  --as A --round 1 --type claim [--reply-to 3] [--issue I-02] --body "text"   (or --body-file f)
  python debate_room/debate.py issue --as B --title "..." --severity critical|major|minor --category research|novelty|method|eval|engineering|docs [--requested-by OWNER]
  python debate_room/debate.py resolve I-02 --as A --status resolved|accepted-risk|rejected|open --note "..." [--agreed-by B]
  python debate_room/debate.py report      # regenerates REPORT.md from transcript + ledger
"""
import argparse, json, datetime, pathlib, re, sys

ROOT = pathlib.Path(__file__).parent
TX = ROOT / "transcript"
LEDGER = ROOT / "ledger.json"
PEOPLE = {
    "A": ("Agent A - Claude (Sonnet 5.5, main session)", "Builder / Advocate-Solver"),
    "B": ("Agent B - Reviewer (spawned sub-agent)", "Adversarial Skeptic / Examiner"),
    "C": ("Agent C - Antigravity (Gemini, Senior Data Scientist - Forensic ML & Statistical Auditor)", "Co-Lead Data Scientist: Code Integrity, Statistical Power & Methodological Design"),
    "OWNER": ("Owner - Praveen (user)", "Decision-maker, can inject requests"),
}
TYPES = {"claim", "objection", "evidence", "proposal", "concession", "rebuttal", "decision", "owner-request", "summary"}


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load():
    return json.loads(LEDGER.read_text("utf-8")) if LEDGER.exists() else {"issues": []}


def save(d):
    LEDGER.write_text(json.dumps(d, indent=2, ensure_ascii=False), "utf-8")


def post(a):
    TX.mkdir(exist_ok=True)
    body = pathlib.Path(a.body_file).read_text("utf-8") if a.body_file else a.body
    n = len(list(TX.glob("*.md"))) + 1
    who, role = PEOPLE[a.as_]
    fm = (f"---\nturn: {n}\nround: {a.round}\nauthor: {a.as_}\nauthor_name: {who}\nrole: {role}\n"
          f"type: {a.type}\nreply_to: {a.reply_to or '-'}\nissue: {a.issue or '-'}\ntime: {now()}\n---\n\n")
    (TX / f"{n:03d}_{a.as_}_{a.type}.md").write_text(fm + body.strip() + "\n", "utf-8")
    print(f"posted turn {n} by {a.as_}")


def issue(a):
    d = load()
    iid = f"I-{len(d['issues']) + 1:02d}"
    d["issues"].append({"id": iid, "title": a.title, "severity": a.severity, "category": a.category,
                        "raised_by": a.as_, "requested_by": a.requested_by or a.as_, "opened": now(),
                        "status": "open", "resolution": "", "resolved_by": "", "agreed_by": ""})
    save(d)
    print("opened", iid)


def resolve(a):
    d = load()
    for i in d["issues"]:
        if i["id"] == a.id:
            i.update(status=a.status, resolution=a.note, resolved_by=a.as_, agreed_by=a.agreed_by or "", closed=now())
            save(d)
            print("updated", a.id)
            return
    sys.exit("no such issue")


def report(_):
    d = load()
    L = ["# Debate Report - BPDR / Component 1 research evaluation", f"_Generated {now()}_", "", "## Participants",
         *[f"- **{k}** - {v[0]} - *{v[1]}*" for k, v in PEOPLE.items()], ""]
    exec_sum = ROOT / "executive_summary.md"
    if exec_sum.exists():
        L += [exec_sum.read_text("utf-8").strip(), ""]
    L += ["## Issue ledger (who raised / who wanted / who resolved)", "",
          "| ID | Sev | Cat | Title | Raised by | Wanted by | Status | Resolved by | Agreed by |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i in d["issues"]:
        L.append(f"| {i['id']} | {i['severity']} | {i['category']} | {i['title']} | {i['raised_by']} | "
                 f"{i['requested_by']} | {i['status']} | {i['resolved_by'] or '-'} | {i['agreed_by'] or '-'} |")
    L += ["", "## Resolutions", ""]
    for i in d["issues"]:
        if i["resolution"]:
            L.append(f"- **{i['id']}** ({i['status']}, by {i['resolved_by']}): {i['resolution']}")
    L += ["", "## Full transcript (attributed)", ""]
    for f in sorted(TX.glob("*.md")):
        t = f.read_text("utf-8")
        m = re.match(r"---\n(.*?)\n---\n\n(.*)", t, re.S)
        h = dict(x.split(": ", 1) for x in m.group(1).splitlines())
        L += [f"### Turn {h['turn']} | Round {h['round']} | {h['author_name']} | `{h['type']}`",
              f"*reply_to: {h['reply_to']} | issue: {h['issue']} | {h['time']}*", "", m.group(2).strip(), ""]
    (ROOT / "REPORT.md").write_text("\n".join(L), "utf-8")
    print("wrote REPORT.md")


def status(_):
    d = load()
    turns = sorted(TX.glob("*.md")) if TX.exists() else []
    latest = "none"
    if turns:
        t = turns[-1].read_text("utf-8")
        m = re.match(r"---\n(.*?)\n---", t, re.S)
        if m:
            h = dict(x.split(": ", 1) for x in m.group(1).splitlines())
            latest = f"Turn {h['turn']} (Round {h['round']}) by {h['author']} [{h['type']}] at {h['time']}"
    issues = d.get("issues", [])
    open_by_sev = {}
    resolved_count = 0
    for i in issues:
        if i["status"] == "open":
            sev = i["severity"]
            open_by_sev[sev] = open_by_sev.get(sev, 0) + 1
        else:
            resolved_count += 1
    print(f"Turns: {len(turns)} | Latest: {latest}")
    print(f"Issues: {len(issues)} total | {resolved_count} closed | Open: {sum(open_by_sev.values())} {open_by_sev}")
    print("Reply with: python debate_room/debate.py post --as <OWNER|A|B|C> --round <R> --type <type> --reply-to <turn> --body \"...\"")


p = argparse.ArgumentParser()
s = p.add_subparsers(dest="c", required=True)
x = s.add_parser("post")
x.add_argument("--as", dest="as_", choices=PEOPLE, required=True)
x.add_argument("--round", type=int, required=True)
x.add_argument("--type", choices=sorted(TYPES), required=True)
x.add_argument("--reply-to")
x.add_argument("--issue")
x.add_argument("--body")
x.add_argument("--body-file")
x.set_defaults(f=post)
x = s.add_parser("issue")
x.add_argument("--as", dest="as_", choices=PEOPLE, required=True)
x.add_argument("--title", required=True)
x.add_argument("--severity", choices=["critical", "major", "minor"], required=True)
x.add_argument("--category", choices=["research", "novelty", "method", "eval", "engineering", "docs"], required=True)
x.add_argument("--requested-by", choices=PEOPLE)
x.set_defaults(f=issue)
x = s.add_parser("resolve")
x.add_argument("id")
x.add_argument("--as", dest="as_", choices=PEOPLE, required=True)
x.add_argument("--status", choices=["resolved", "accepted-risk", "rejected", "open"], required=True)
x.add_argument("--note", required=True)
x.add_argument("--agreed-by", choices=PEOPLE)
x.set_defaults(f=resolve)
x = s.add_parser("report")
x.set_defaults(f=report)
x = s.add_parser("status")
x.set_defaults(f=status)
a = p.parse_args()
if a.c == "post" and not (a.body or a.body_file):
    sys.exit("need --body or --body-file")
a.f(a)
