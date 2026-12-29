import sys,json,glob,os,numpy as np,soundfile as sf
from concurrent.futures import ProcessPoolExecutor
root='datasets/nus48e/nus-smc-corpus_48'
def feat(a):
    p,i=a; from bpdr_sts.decomposition import extract_f0_independent as F
    inf=sf.info(p); n=8*inf.samplerate; st=int((inf.frames-n)*(i+1)/5)
    x,sr=sf.read(p,start=max(0,st),frames=n,dtype='float32'); x=x if x.ndim==1 else x.mean(1); t,f,v=F(x,sr)[:3]; v=np.asarray(v,bool)&(f>0)
    if v.sum()<40: return None
    c=1200*np.log2(np.where(v,f,440)/440); dt=np.median(np.diff(t)); w=max(2,int(.1/dt)); ok=v[w:]&v[:-w]; d=np.abs(c[w:]-c[:-w])[ok]; e=np.flatnonzero(np.diff(np.r_[0,v,0])); runs=(e[1::2]-e[::2])*dt; return [np.mean(d<30),np.mean(d<60),np.median(d),v.mean(),np.median(runs),np.max(runs),np.ptp(np.percentile(c[v],[5,95]))]
if __name__=='__main__':
    J=[(p,i) for p in sorted(glob.glob(root+'/*/*/*.wav')) for i in range(3)]
    with ProcessPoolExecutor(5) as ex: X=list(ex.map(feat,J,chunksize=4))
    k=[j for j,x in enumerate(X) if x]; P=[J[j][0].replace('\\','/').split('/') for j in k]; X=np.array([X[j] for j in k]); y=np.array([p[-2]=='sing' for p in P]).astype(float); who=np.array([p[-3] for p in P]); song=np.array([p[-1] for p in P])
    print('clips',len(y),'singers',len(set(who)),'songs',len(set(song)))
    def fit(X,y):
        m,s=X.mean(0),X.std(0)+1e-9; Z=np.c_[(X-m)/s,np.ones(len(X))]; w=np.zeros(Z.shape[1])
        for _ in range(500): q=1/(1+np.exp(-Z@w)); w-=.3*(Z.T@(q-y)/len(y)+.01*w)
        return lambda A:1/(1+np.exp(-np.c_[(A-m)/s,np.ones(len(A))]@w))
    pr=np.full(len(y),np.nan)
    for a in set(who):
        for b in set(song):
            te=(who==a)&(song==b); tr=(who!=a)&(song!=b)
            if te.any(): pr[te]=fit(X[tr],y[tr])(X[te])
    print('right on unseen singer and song: %.1f%%'%(100*np.mean((pr>.5)==y)),'speech',round(100*np.mean(pr[y==0]<.5),1),'singing',round(100*np.mean(pr[y==1]>.5),1)); [print(n,'speech',np.round(np.percentile(X[y==0,j],[10,50,90]),2),'sing',np.round(np.percentile(X[y==1,j],[10,50,90]),2)) for j,n in enumerate(['steady30','steady60','move','voiced','run','longest','range'])]
