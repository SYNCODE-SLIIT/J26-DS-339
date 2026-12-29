"""Notes written by the model that never heard the singer. Kept in results/reader/<tag>/notes.pkl. python tools/reader_notes.py [TAG]"""
import pickle, sys
import numpy as np, torch
import reader_data as RD, train_reader as T
from bpdr_sts import hum_reader as H
from bpdr_sts.full_speed import full_speed
def make(tag="loso"):
    p = RD.R / f"results/reader/{tag}/notes.pkl"
    if p.is_file(): return pickle.loads(p.read_bytes())
    full_speed(); torch.set_num_threads(4); out = {}
    for w in RD.WHO:
        c = torch.load(p.parent / f"finder_{w}0.pt", weights_only=False); M = H.HumReader(); M.load_state_dict(c["state"])
        for k in [k for q in ("train", "dev") for k in RD.ready(q) if k[:3] == w]:
            r = T.load(k); q = T.run(M, [r])[0]; out[k] = dict(bounds=H.to_notes(q[:, 0], q[:, 1], c["cut"]), start=q[:, 0], on=q[:, 1])
    p.write_bytes(pickle.dumps(out)); return out
if __name__ == "__main__": print(len(make(*sys.argv[1:])))
