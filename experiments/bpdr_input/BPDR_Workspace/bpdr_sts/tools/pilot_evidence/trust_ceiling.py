import sys,json,pickle,numpy as np
from concurrent.futures import ProcessPoolExecutor
import check_guide as G, check_one_tune as C, check_key_then_rules as K
E=C.E
if __name__=='__main__':
    S=json.loads((C.OUT/'split.json').read_text()); allk=[k for k in sorted(p.name[:-8] for p in (E.H/'analysis').glob('*.ref.npz')) if k[:3] in ('F01','F02','F03','F04','F05','M01')]
    tr=[k for k in allk if k.split('_')[1] in set(S['train'])]; tr=tr[::max(1,len(tr)//45)]; dv=[k for k in allk if k.split('_')[1] in set(S['dev'])]
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(G.one,[(k,True) for k in tr+dv],chunksize=1))
    A=[r for q in R[:len(tr)] for r in q]; D=[r for q in R[len(tr):] for r in q]; pickle.dump((A,D),open(sys.argv[1],'wb'))
    who=['both','chord_only','click_only','neither']; val=lambda r,kd,bd:np.mean([r[2][(g,r[3][g][0]<=kd,r[3][g][1]<=bd)] for g in who]); grid=[(a,b) for a in (-1,0,1,2,3,4,5,6,8,10,14,20,99) for b in (-1,0,.1,.2,.3,9)]
    best=lambda q:max(grid,key=lambda z:np.mean([val(r,*z) for r in q])); one=best(A); per={s:best([r for r in A if r[1]==s]) for s in G.SC}; rng=np.random.default_rng(0); print('train clips',len(tr),'dev',len(dv),'single',one,'per condition',per)
    for s in G.SC+['all']:
        q=[r for r in D if s in (r[1],'all')]; f=lambda r:val(r,*per[r[1]])-val(r,*one); o=lambda r:np.mean([max(r[2][(g,a,b)] for a in (True,False) for b in (True,False)) for g in who])-val(r,*one)
        print(s,'single',round(100*np.mean([val(r,*one) for r in q]),1),'gain if condition known',K.boot(q,f,lambda r:1,rng),'| perfect choice per take',K.boot(q,o,lambda r:1,rng))
