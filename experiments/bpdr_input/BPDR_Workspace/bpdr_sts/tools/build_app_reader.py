"""Put the models for the app in one file. python tools/build_app_reader.py FINDER.pt "KEY.pt,.." "BEAT.pt,.." [OUT.pt]"""
import sys
from pathlib import Path
import torch
from bpdr_sts import reader_app as A
f, ks, bs = sys.argv[1:4]; out = Path(sys.argv[4]) if len(sys.argv) > 4 else A.FILE; L = lambda p: torch.load(p, weights_only=False); c = L(f); out.parent.mkdir(parents=True, exist_ok=True)
torch.save(dict(finder=c["state"], cut=float(c["cut"]), key=[L(p)["state"] for p in ks.split(",")], beat=[L(p)["state"] for p in bs.split(",")], name=" | ".join(sys.argv[1:4])), out); A.Reader(torch.load(out, weights_only=True)); print(out, out.stat().st_size // 1000, "kB")
