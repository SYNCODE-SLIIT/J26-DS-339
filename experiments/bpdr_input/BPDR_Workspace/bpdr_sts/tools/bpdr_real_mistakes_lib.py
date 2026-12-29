import numpy as np
def errors(r):
    """cents each hummed note is away from the written one, whole-tune shift taken out; not a number where no note was found"""
    T = r["T"]; on = np.array([x["on"] for x in r["notes"]]); c = 69 + np.array([x["cents"] for x in r["notes"]]) / 100; j = np.abs(T[:, 0][:, None] - on[None]).argmin(1); ok = np.abs(T[:, 0] - on[j]) < .1; d = (c[j] - T[:, 2]) * 100; d = d - np.median(d[ok]); return np.where(ok & (np.abs(d) < 600), d, np.nan)
