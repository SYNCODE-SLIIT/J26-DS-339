"""Reads the Jamendo voices for kind_fix.py, a share per process; a file that hangs or crashes is skipped and named. python tools/kind_jam.py part parts"""
import faulthandler, pickle, sys
import kind_fix as F
if __name__ == "__main__":
    a, n = int(sys.argv[1]), int(sys.argv[2]); d = F.OUT / "jam_parts"; d.mkdir(parents=True, exist_ok=True)
    for j in F.lists()["jam"][a::n]:
        f = d / f"{j[4]}.pkl"
        if f.is_file(): continue
        pickle.dump("stuck", open(f, "wb")); faulthandler.dump_traceback_later(20, exit=True); x = F.K.one(j); faulthandler.cancel_dump_traceback_later(); pickle.dump(x, open(f, "wb"))
