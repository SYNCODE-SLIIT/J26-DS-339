"""Tests bar-level chord rules against human Hooktheory annotations. Read-only: python -m p5a.bar_check"""
import json,pickle,collections
import numpy as np
from p5a.auto import DATA,load_hooktheory
from p5a.audit import matched_pairs
def bars(s):
    p,m=s["pos"],s["meter"]
    for a in np.flatnonzero(p==0):
        if a+4<=len(p) and (m[a:a+4]==4).all() and (p[a:a+4]==np.arange(4)).all(): yield a
def rule(s,kind):
    c=s["chord_abs"].copy()
    for a in bars(s):
        w=c[a:a+4].copy()
        if (w<0).any(): continue
        nxt=c[a+4] if a+4<len(c) else -9; prv=c[a-1] if a else -9
        x,y=w[0],w[3]
        if kind in("beat2","safe") and w[1]==w[2]==w[3]!=x: c[a]=w[1]                      # 0111 -> the chord arrived late
        if kind in("beat4","safe") and w[0]==w[1]==w[2]!=y and (kind=="beat4" or nxt!=y): c[a+3]=x   # 0001 (safe keeps an early start of the next bar's chord)
        if kind=="safe" and w[0]==w[2]!=w[1]: c[a+1]=x                                         # 010x blip
        if kind=="bar": 
            u,n=np.unique(w,return_counts=True)
            if n.max()>=3: c[a:a+4]=u[n.argmax()]
        if kind=="whole":  # any bar becomes its longest chord, including changes on beat 3
            c[a:a+4]=max(dict.fromkeys(w),key=lambda k:(w==k).sum())
    return c
def align(c,hc0):
    best=(0,)
    for r in(1,2,.5):
        hc=np.repeat(hc0,2) if r==2 else hc0[::2] if r==.5 else hc0
        n=len(hc)
        if n>len(c) or n<8: continue
        W=np.lib.stride_tricks.sliding_window_view(c,n); ok=(W>=0)&(hc>=0); m=max((hc>=0).sum(),1)
        z=((W//7==hc//7)&ok).sum(1)/m; i=int(z.argmax())
        if z[i]>best[0]: best=(float(z[i]),i,r,hc)
    return best
new=list(pickle.loads((DATA/"auto/songs.pkl").read_bytes()).values()); pairs=matched_pairs(new,load_hooktheory())
A=[(s,h,align(s["chord_abs"],h["chord_abs"])) for s,h in pairs]
A=[(s,h,b) for s,h,b in A if b[0]>=.7]   # keep reliable placements; placement is fixed on the ORIGINAL labels
print(len(pairs),"pairs,",len(A),"reliably aligned,",len({s["id"] for s,_,_ in A}),"songs")
base=None
for k in("none","beat2","beat4","safe","bar","whole"):
    R=[];X=[];F=[];chg=0;n=0;fix=brk=0
    for s,h,(q,i,r,hc) in A:
        c=rule(s,k) if k!="none" else s["chord_abs"]; w=c[i:i+len(hc)]; o=s["chord_abs"][i:i+len(hc)]; ok=(hc>=0)
        R.append(((w//7==hc//7)&(w>=0))[ok].mean()); X.append((w==hc)[ok].mean())
        d=(w!=o)&ok; chg+=d.sum(); n+=ok.sum(); fix+=(d&(w==hc)&(o!=hc)).sum(); brk+=(d&(o==hc)).sum()
    X=np.array(X); base=X if base is None else base
    rng=np.random.default_rng(0); b=[(X-base)[rng.integers(len(X),size=len(X))].mean() for _ in range(2000)]
    print(f"{k:6s} root {np.mean(R):.4f} exact {X.mean():.4f} diff {100*(X-base).mean():+.2f} [{100*np.quantile(b,.025):+.2f},{100*np.quantile(b,.975):+.2f}] | beats changed {chg/n:.3%}, fixed {fix}, broke {brk}")
