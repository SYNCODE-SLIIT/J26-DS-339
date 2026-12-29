import json,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
import check_one_tune as C, check_key_then_rules as K
E=C.E; SC=list(E.SCEN)
def one(k):
    from bpdr_sts import one_tune_data as D; from bpdr_sts.hum_tune import HumError,hum_notes,read_hum
    t,f,v,en=E.f0_of(k); ref,_=E.ref_notes(k); out=[]
    if len(ref)<4: return out
    c0=np.where(v,1200*np.log2(np.where(v,f,440.)/440.),np.nan); w=max(2,int(round(.1/np.median(np.diff(t)))))
    for si,s in enumerate(SC):
        c=c0 if E.SCEN[s] is None else E.degrade(t,c0,v,ref,E.SCEN[s],np.random.default_rng([339,si,*k.encode()])); H=hum_notes(t,440.*2**(np.nan_to_num(c)/1200),v,en)
        try: r=read_hum(H)
        except HumError: continue
        T,up=K.tune_shift(k,H,ref); kk,mo=D.tune_key(T['midi'],(T['off']-T['on']).astype(float)); ok=int((kk+up)%12==r['key_pc'] and mo==(r['mode']=='minor'))
        d=np.abs(c[w:]-c[:-w]); d=d[np.isfinite(d)]; h=np.array([x['cents'] for x in H]); L=np.array([x['off']-x['on'] for x in H]); z=np.exp(2j*np.pi*h/100); p=np.clip(r['key_probability'],1e-4,1-1e-4); song=[n['midi'] for n in r['versions']['song']]
        right=np.array([abs((m-69)*100-ref[int(np.argmax([min(b,x['off'])-max(a,x['on']) for a,b,_ in ref]))][2])<50 for m,x in zip(song,H)])
        out.append((k.split('_')[1],s,ok,[np.log(p/(1-p)),abs((z*L).sum()/L.sum()),np.mean(d<30),np.log(np.median(d)+1),np.log(len(H)),np.log(np.median(L)),np.log(p+1e-9)-np.log(r['keys_ranked'][1][2]+1e-9)],float(p),float(right.mean())))
    return out
def fit(X,y):
    m,s=X.mean(0),X.std(0)+1e-9; Z=np.c_[(X-m)/s,np.ones(len(X))]; w=np.zeros(Z.shape[1])
    for _ in range(3000): q=1/(1+np.exp(-Z@w)); w-=.3*(Z.T@(q-y)/len(y)+.005*np.r_[w[:-1],0])
    return lambda A:1/(1+np.exp(-np.c_[(A-m)/s,np.ones(len(A))]@w))
auc=lambda p,y:float(np.mean([(a>b)+.5*(a==b) for a in p[y==1] for b in p[y==0]]))
if __name__=='__main__':
    S=json.loads((C.OUT/'split.json').read_text()); allk=[k for k in sorted(p.name[:-8] for p in (E.H/'analysis').glob('*.ref.npz')) if k[:3] in ('F01','F02','F03','F04','F05','M01')]; tr=[k for k in allk if k.split('_')[1] in set(S['train'])]; tr=tr[::max(1,len(tr)//100)]; dv=[k for k in allk if k.split('_')[1] in set(S['dev'])]
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(one,tr+dv,chunksize=4))
    A=[r for q in R[:len(tr)] for r in q]; D=[r for q in R[len(tr):] for r in q]; X=lambda q:np.array([r[3] for r in q]); y=lambda q:np.array([r[2] for r in q],float); Y=y(D); who=np.array([r[0] for r in D]); sc=np.array([r[1] for r in D])
    P={'raw':np.array([r[4] for r in D]),'rescaled only':fit(X(A)[:,:1],y(A))(X(D)[:,:1]),'voice evidence':fit(X(A),y(A))(X(D))}; print('train',len(A),'dev',len(D),'key right',Y.mean().round(3))
    for n,p in P.items():
        b=np.clip((p*5).astype(int),0,4); ece=sum(abs(p[b==i].mean()-Y[b==i].mean())*np.mean(b==i) for i in range(5) if (b==i).any()); o=np.argsort(-p); print(f"{n:15s} brier {np.mean((p-Y)**2):.3f} ece {ece:.3f} auc {auc(p,Y):.3f} | keep surest 20/30/50%:",[round(100*Y[o[:int(len(Y)*q)]].mean()) for q in (.2,.3,.5)],'| says >=80%:',int((p>=.8).sum()),round(100*Y[p>=.8].mean()) if (p>=.8).any() else None,'| wrong but >=80% sure',int(((p>=.8)&(Y==0)).sum()))
    rng=np.random.default_rng(0); u=sorted(set(who)); g=[]
    for _ in range(1000):
        i=np.concatenate([np.flatnonzero(who==a) for a in rng.choice(u,len(u))]); g.append([np.mean((P['rescaled only'][i]-Y[i])**2)-np.mean((P['voice evidence'][i]-Y[i])**2),auc(P['voice evidence'][i],Y[i])-auc(P['rescaled only'][i],Y[i])] if _<300 else g[-1])
    print('evidence minus rescaled: brier gain, auc gain',np.percentile(np.array(g[:300]),[2.5,50,97.5],axis=0).round(3).tolist())
    for s in SC: q=sc==s; print(s,'key right',Y[q].mean().round(2),*[(n,'mean',p[q].mean().round(2)) for n,p in P.items()])
