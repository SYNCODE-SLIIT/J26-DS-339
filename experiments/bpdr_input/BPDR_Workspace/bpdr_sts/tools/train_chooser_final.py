"""The note chooser that goes into Component 1 2.3: arm A, 1,000 steps, 3 runs, all hums (after `test2` was spent). Its score cannot be measured on these hums again; the score to quote is the one of the left-out models. python tools/train_chooser_final.py  (graphics chip Python)"""
from chooser import *
torch.set_num_threads(1); L = [load(p.stem) for p in sorted((O16 / "notes").glob("*.npz"))]; print(len(L), "hums", sum(len(r["T"]) for r in L), "notes", flush=True)
for s in range(3):
    f = O16 / f"final_{s}.pt"
    if not f.is_file(): torch.save(learn(L, "A", 100 + s).state_dict(), f)
Z = {f"{s}.{k}": v.numpy() for s in range(3) for k, v in torch.load(O16 / f"final_{s}.pt", weights_only=True).items()}; np.savez_compressed(O16 / "note_choosers.npz", **Z); print("saved", len(Z))
