import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
i=sys.argv[1]; m=sys.argv[2]; sys.argv=['x','none']
from hand_over_check import *
P=O/'blind'; P.mkdir(exist_ok=True)
if i!='all':
    for n in ONE[int(i)::int(m)]:
        p=P/f'{n}.json'
        if not p.is_file():
            q=json.loads((D/f'{n}/component1_report.json').read_text()); T=np.array(q['private']['inside_notes']); x,sr,*_=load(n)
            from scipy.signal import resample_poly
            y=resample_poly(x,1,2) if sr==44100 else x; y=y*min(1,.98/np.abs(y).max()); p.write_text(json.dumps(H.next_reader(y*H.gain(np.ones(len(T))*.5,T[:,0],len(y))).tolist()))
else:
    r=[]
    for n in ONE:
        c=load(n)[4]; f=lambda a: np.mean([f1(np.array(a).reshape(-1,3),np.c_[np.array(l)[:,:2],np.round(np.array(l)[:,2])]) for l in c['labels']]); s=json.loads((D/f'{n}/component1_report.json').read_text())['private']; r.append([f(s['read_before']),f(s['read_after']),f(json.loads((P/f'{n}.json').read_text()))])
    r=np.array(r); print('before, loop, blind after:',r.mean(0).round(1)); d=r[:,1]-r[:,2]; print('loop minus blind',d.mean().round(1),np.percentile(d[np.random.default_rng(0).integers(0,len(d),(4000,len(d)))].mean(1),[2.5,97.5]).round(1),'up/down',(d>0).sum(),(d<0).sum())
