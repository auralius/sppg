"""Training-only zero-phase filter variants, fixed labels, conservative peak audit.
No validation/test waveform is used to construct the augmentation bank.
"""
import csv, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter
from train import ROOT, load
from negative_training_data import CASES, PROBS, generate_record

FS=100; W=256
# Finite, reproducible grid; uniform draw among eligible filter variants.
SPECS=[('lp10','lowpass',10),('lp15','lowpass',15),('lp20','lowpass',20),
       ('hp01','highpass',.1),('hp03','highpass',.3),('hp05','highpass',.5),
       ('bp01_10','bandpass',(0.1,10)),('bp03_15','bandpass',(0.3,15)),('bp05_20','bandpass',(0.5,20)),
       ('sg5','sg',5),('sg7','sg',7),('sg9','sg',9)]
DOMAINS=('synthetic','max30102','ppgbp')
RADIUS=8; MAX_SHIFT=3

# Two-pass Butterworth has a squared magnitude response; order/cutoffs
# below are the single-pass design settings. SG is centered offline.
def variants(x):
    x=np.asarray(x,dtype=np.float64)
    for name,kind,arg in SPECS:
        if kind=='sg': f=savgol_filter(x,arg,3,mode='interp')
        else: f=sosfiltfilt(butter(2,arg,btype=kind,fs=FS,output='sos'),x)
        yield name,f

def norm(x,eps=1e-9):
    return ((x-x.mean())/(x.std()+eps)).astype(np.float32)

def nearest_peak(x,i):
    lo=max(1,i-RADIUS);hi=min(len(x)-2,i+RADIUS)
    c=[j for j in range(lo,hi+1) if x[j]>=x[j-1] and x[j]>x[j+1]]
    return min(c,key=lambda j:(abs(j-i),-x[j],j)) if c else None

def inspect(raw,filt,targets):
    # Only supervised positive heatmap centers enter audit; absence of targets
    # does not make an unsupervised class negative. This is a heuristic, not
    # a proof of physiological label preservation.
    shifts=[]; reasons=[]
    for c,i in targets:
        a=nearest_peak(raw,i); b=nearest_peak(filt,i)
        if a is None or b is None: reasons.append(c+'_peak_missing');continue
        d=abs(a-b);shifts.append(d)
        if d>MAX_SHIFT: reasons.append(c+'_shift')
        if abs(b-i)>(5 if c=='S' else 8):reasons.append(c+'_label_distance')
    return not reasons,max(shifts,default=0),';'.join(sorted(set(reasons)))

def targets_for(y,m,start=0):
    return [(c,int(i)+start) for k,c in enumerate(('S','D')) for i in np.flatnonzero((y[k]>=.999999)&(m[k]>0))]

def build(out=None):
    pools,_,_,_=load()
    bank=[np.zeros((len(p[0]),len(SPECS),1,W),np.float32) for p in pools]
    ok=[np.zeros(a.shape[:2],bool) for a in bank]; rows=[]
    def put(d,i,k,name,raw,filt,st,end,valid_len,targets,domain_id):
        good,shift,reason=inspect(raw,filt,targets)
        w=filt[st:end]; scale=float(np.std(w))
        if not np.isfinite(w).all() or scale<1e-8 or scale<.03*max(float(np.std(raw[st:end])),1e-8):
            good=False;reason+=';degenerate_or_severe_attenuation'
        if good:
            # Preserve original normalization rules (max30102 max(std,1e-6)).
            z=((w-w.mean())/max(scale,1e-6)).astype(np.float32) if d==1 else norm(w)
            bank[d][i,k,0,:valid_len]=z;ok[d][i,k]=True
        rows.append((DOMAINS[d],domain_id,i,name,int(good),len(targets),shift,reason.strip(';')))
    # Reproduce v19's generator sequence and verify raw windows against load().
    rng=np.random.default_rng(1007);cases=[CASES[i] for i in rng.choice(len(CASES),size=120,p=PROBS)]
    for i,c in enumerate(CASES):cases[i]=c
    rng.shuffle(cases); ix=0
    for rid,case in enumerate(cases):
        raw,s,d=generate_record(case,12,rng);fs=list(variants(raw))
        for start in range(0,len(raw)-W+1,64):
            assert np.array_equal(norm(raw[start:start+W]),pools[0][0][ix,0]),('synthetic reconstruction',ix)
            targets=targets_for(pools[0][1][ix],pools[0][2][ix],start)
            for k,(name,f) in enumerate(fs):put(0,ix,k,name,raw,f,start,start+W,W,targets,f'{rid}:{case}')
            ix+=1
    assert ix==len(pools[0][0])
    # Real: only the 18 original training recordings are packaged as raw IR.
    h=json.loads((ROOT/'baseline/training_metrics.json').read_text());ids=set(h['train_recordings'])
    rr=[r for r in csv.DictReader(open(ROOT/'data/real_256_windows_reviewed.csv')) if r['record_id']+'.CSV' in ids]
    with np.load(ROOT/'data/real_train_raw_ir.npz',allow_pickle=False) as z:
        assert set(z.files)==ids and not set(z.files)&set(h['heldout_recordings'])
        raw={key:-z[key].astype(np.float64) for key in z.files};fmap={key:list(variants(r)) for key,r in raw.items()}
    for i,r in enumerate(rr):
        key=r['record_id']+'.CSV';start=int(r['start_sample']);x=raw[key];w=x[start:start+W]
        assert np.allclose(((w-w.mean())/max(w.std(),1e-6)).astype(np.float32),pools[1][0][i,0],atol=1e-6,rtol=1e-6),('real reconstruction',i)
        targets=targets_for(pools[1][1][i],pools[1][2][i],start)
        for k,(name,f) in enumerate(fmap[key]):put(1,i,k,name,x,f,start,start+W,W,targets,key)
    assert len(rr)==len(pools[1][0])
    # PPG-BP: only normalized 100 Hz valid segments are available; filter before
    # zero padding, then normalize valid samples again. Never filter the pad.
    with np.load(ROOT/'data/train.npz',allow_pickle=False) as z:
        for i,(x,valid,s,n) in enumerate(zip(z['x'],z['valid'],z['s'],z['names'])):
            l=int(valid.sum());assert valid[:l].all() and not valid[l:].any() and np.all(x[0,l:]==0)
            raw=x[0,:l].astype(np.float64);targets=[('S',int(s))]
            for k,(name,f) in enumerate(variants(raw)):put(2,i,k,name,raw,f,0,l,l,targets,str(n))
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        with (out/'landmark_audit.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(('domain','record','window_index','filter','accepted','supervised_positive_centers','max_peak_shift_samples','rejection_reason'));w.writerows(rows)
        report={}
        for domain,a in zip(DOMAINS,ok):
            report[domain]={'windows':len(a),'variants':int(a.size),'accepted':int(a.sum()),'windows_with_variant':int(a.any(1).sum()),'by_filter':{s[0]:int(a[:,k].sum()) for k,s in enumerate(SPECS)}}
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        # Compact audit cache; regenerated from immutable inputs by prepare.py.
        np.savez_compressed(out/'bank.npz',**{f'{d}_{part}':v for d,b,o in zip(DOMAINS,bank,ok) for part,v in [('x',b),('ok',o)]})
        print(json.dumps(report,indent=2),flush=True)
    return bank,ok

def load_bank(path):
    with np.load(path,allow_pickle=False) as z:return ([z[f'{d}_x'] for d in DOMAINS],[z[f'{d}_ok'] for d in DOMAINS])

if __name__=='__main__': build(ROOT/'filter_audit')
