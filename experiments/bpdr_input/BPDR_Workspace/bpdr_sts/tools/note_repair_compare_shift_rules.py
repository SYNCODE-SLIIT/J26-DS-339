import numpy as np,sys
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,sys.argv[0].rsplit('/',1)[0] if '/' in sys.argv[0] else '.')
from note_repair_eval import *
import soundfile as sf
V=ROOT.parent/'datasets/vocadito';B=RepairConfig()
M={'hard':('hard',B),'avg':('context',B),'avg_p1.5':('context',replace(B,certainty_power=1.5)),'avg_sig50':('context',replace(B,sigma_abs_cents=50.)),'avg_key.5':('context',replace(B,key_weight=.5))}
def go(a):
    kind,k,sc=a
    if kind=='hum': t,f,v,en=f0_of(k);notes,_=ref_notes(k)
    else:
        from bpdr_sts.decomposition import extract_f0_independent
        x,sr=sf.read(V/f'Audio/{k}.wav',dtype='float32',frames=44100*12);t,f,v,_=extract_f0_independent(x,sr);en=frame_energy_db(x,sr,t)
        N=np.loadtxt(V/f'Annotations/Notes/{k}_notesA1.csv',delimiter=',');notes=[(s,s+d,1200*np.log2(h/440)) for s,h,d in N if s+d<12 and d>=.08]
    if len(notes)<4:return []
    c=np.where(v,1200*np.log2(np.where(v,f,440)/440),np.nan)
    if SCEN[sc]: c=degrade(t,c,v,notes,SCEN[sc],np.random.default_rng([339,*k.encode()]))
    fd=440*2**(np.nan_to_num(c)/1200);seg=segment_notes(t,c,v,en);raw=errs(t,c,v,notes);o=[(kind,sc,'unchanged',raw,raw)]
    if len(seg)<2:return []
    for n,(me,cf) in M.items(): o.append((kind,sc,n,raw,errs(t,c+plan_note_repair(t,fd,v,en,cf,method=me,segments=seg)['correction_cents'],v,notes)))
    return o
if __name__=='__main__':
    hk=sorted(q.name[:-8] for q in (H/'analysis').glob('*.ref.npz') if q.name[:3]!='M02')[5::10]
    J=[(k0,k,s) for s in('as_recorded','mild','bad') for k0,ks in(('hum',hk),('words',[f'vocadito_{i}' for i in range(2,41,2)])) for k in ks]
    with ProcessPoolExecutor(6) as ex:R=[r for q in ex.map(go,J) for r in q]
    for k0 in('hum','words'):
        for s in('as_recorded','mild','bad'):
            for n in('unchanged',*M):
                a=np.abs(np.concatenate([r[3] for r in R if r[:3]==(k0,s,n)]));e=np.abs(np.concatenate([r[4] for r in R if r[:3]==(k0,s,n)]));g=np.isfinite(a)&np.isfinite(e);a,e=a[g],e[g]
                print(f'{k0:5} {s:11} {n:10} right {np.mean(e<50):.3f} mean {e.mean():5.1f}c broken {np.mean(e[a<50]>=50):.3f} fixed {np.mean(e[a>=50]<50) if (a>=50).any() else 0:.3f}')
