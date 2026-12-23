#!/usr/bin/env python3
"""Compare frozen v15 INT8 and overlap-loss INT8 on same held-out synthetic + unlabeled live CSV.

Synthetic S/D targets are simulated second component centers, not physiological ground truth.
Real counts below are unsupervised candidate counts, NOT accuracy measurements.
"""
import sys, re, json, argparse, tempfile, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from negative_training_data import generate_record
from ppg_synth import synth_record,FS,WIN
from evaluate_virtual_subjects import (shape_profile,scenario_profile,SCENARIOS,
                                       decode, match_events, CENTER_FIRST,CENTER_LAST,HOP)
from peaknet_quant_support import to_int8_input
ROOT=Path(__file__).resolve().parents[1]
SCEN_ALL=tuple(SCENARIOS)+('noise_only',)
MODELS=(('v15_original',ROOT/'v15_reference/include/peaknet_manifest.json',ROOT/'build/batch_v15'),
        ('overlap_lambda_020',ROOT/'include/peaknet_manifest.json',ROOT/'build/batch_overlap'),
        ('overlap_lambda_050',ROOT/'ablation/lambda_050/peaknet_manifest.json',ROOT/'build/batch_overlap_050'))

def rate(total,sec):return float(total)*60/max(float(sec),1e-9)

def run_model(X,manifest,exe):
    scale=json.loads(manifest.read_text())['input_scale']
    with tempfile.TemporaryDirectory(prefix='sppg_losstest_') as tmp:
        x=Path(tmp)/'in';y=Path(tmp)/'out'
        to_int8_input(X,scale).tofile(x)
        p=subprocess.run([str(exe),str(x),str(y)],capture_output=True,text=True,check=True)
        print(p.stderr.strip(),flush=True)
        return np.fromfile(y,np.int8).reshape(-1,2,256)

def add_record(records,windows,wave,s_gt,d_gt,record_id,scenario,bpm,subject,kind):
    starts=list(range(0,len(wave)-WIN+1,HOP))
    if not starts:return
    first=starts[0]+CENTER_FIRST;end=starts[-1]+CENTER_LAST
    r=dict(record_id=record_id,scenario=scenario,bpm=bpm,subject=subject,kind=kind,
           s_gt=s_gt,d_gt=d_gt,starts=starts,ids=[],first=first,end=end)
    for s in starts:
        w=wave[s:s+WIN].astype(np.float64)
        z=((w-w.mean())/(w.std()+1e-9)).astype(np.float32)
        r['ids'].append(len(windows));windows.append(z)
    records.append(r)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--subjects',type=int,default=4)
    p.add_argument('--seconds',type=int,default=12)
    p.add_argument('--seed',type=int,default=20261115)
    p.add_argument('--bpms',default='60,90,120')
    p.add_argument('--real-csv-dir',type=Path,default=None)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    records=[];windows=[]
    bpms=tuple(int(v) for v in args.bpms.split(','))
    for scenario in SCEN_ALL:
        for bpm in bpms:
            for subject in range(args.subjects):
                seed=args.seed+subject*100003+bpms.index(bpm)*1009+SCEN_ALL.index(scenario)*20011
                rng=np.random.default_rng(seed)
                if scenario=='noise_only':
                    wave,s,d=generate_record('noise_only',args.seconds,rng)
                else:
                    shape=scenario_profile(shape_profile(subject),scenario)
                    wave,s,d,_=synth_record(P=shape,noise0=80 if scenario=='high_noise' else 11.5,
                                            dur=args.seconds,rng=rng,hr=bpm,clean=(scenario=='clean'))
                    if scenario=='absent_diastolic':d=np.array([],np.int32)
                add_record(records,windows,np.asarray(wave),s,d,
                           f'sim_{scenario}_{bpm}_{subject}',scenario,bpm,subject,'synthetic')
    if args.real_csv_dir:
        for file in sorted(args.real_csv_dir.glob('PPG*.CSV')):
            if not re.fullmatch(r'PPG\d{4}\.CSV',file.name):continue
            try:
                df=pd.read_csv(file,comment='#')
                ir=df['ir'].to_numpy(dtype=float)
            except (ValueError,KeyError):continue
            add_record(records,windows,-ir,np.array([],np.int32),np.array([],np.int32),
                       file.name,'real_unlabelled',0,0,'real_unlabelled')
    X=np.asarray(windows,np.float32)
    print('Evaluation on',len(records),'recordings and',len(X),'windows',flush=True)
    rows=[]
    for model,man,exe in MODELS:
        outputs=run_model(X,man,exe)
        for r in records:
            pred={0:[],1:[]}
            for wid,start in zip(r['ids'],r['starts']):
                d=decode(outputs[wid],start)
                for ch in (0,1):pred[ch].extend(int(v) for v,score in d[ch])
            ns=len(pred[0]);nd=len(pred[1]);nclose=sum(any(abs(s-d)<=8 for s in pred[0]) for d in pred[1])
            sec=(r['end']-r['first'])/FS
            gold={0:[int(v) for v in r['s_gt'] if r['first']<=v<r['end']],
                  1:[int(v) for v in r['d_gt'] if r['first']<=v<r['end']]}
            hits={ch:match_events(gold[ch],pred[ch],10) if r['kind']=='synthetic' else None for ch in (0,1)}
            row=dict(model=model,record_id=r['record_id'],kind=r['kind'],scenario=r['scenario'],
                     bpm=r['bpm'],subject=r['subject'],seconds=sec,
                     S=ns,D=nd,overlap_80ms=nclose,
                     D_overlap_fraction=nclose/nd if nd else float('nan'))
            if r['kind']=='synthetic':
                for ch,name in ((0,'S'),(1,'D')):
                    for k,v in hits[ch].items():row[f'{name}_{k}']=v
            rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(args.out/'record_details.csv',index=False)
    grouped=[]
    for (kind,scenario,model),g in df.groupby(['kind','scenario','model']):
        r=dict(kind=kind,scenario=scenario,model=model,records=len(g),
               S_per_min=rate(g.S.sum(),g.seconds.sum()),D_per_min=rate(g.D.sum(),g.seconds.sum()),
               overlap_per_min=rate(g.overlap_80ms.sum(),g.seconds.sum()),
               D_overlap_fraction=g.overlap_80ms.sum()/g.D.sum() if g.D.sum() else float('nan'))
        if kind=='synthetic':
            for ch in ('S','D'):
                tp=g[f'{ch}_tp'].sum();fp=g[f'{ch}_fp'].sum();fn=g[f'{ch}_fn'].sum()
                r[ch+'_F1']=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else float('nan')
                r[ch+'_recall']=tp/(tp+fn) if (tp+fn) else float('nan')
        grouped.append(r)
    sm=pd.DataFrame(grouped)
    sm.to_csv(args.out/'summary.csv',index=False)
    print('\nSYNTHETIC independent-seed: D F1 / D overlap / D candidate rate, per scenario')
    print(sm[sm.kind=='synthetic'][['scenario','model','D_F1','D_recall','D_per_min','overlap_per_min','D_overlap_fraction']].to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    if args.real_csv_dir:
        print('\nREAL (UNLABELED; detection frequency only, NOT accuracy)')
        print(sm[sm.kind=='real_unlabelled'][['model','S_per_min','D_per_min','overlap_per_min','D_overlap_fraction']].to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    (args.out/'settings.json').write_text(json.dumps(dict(subjects=args.subjects,seconds=args.seconds,seed=args.seed,
                   models=[x[0] for x in MODELS],input='100 Hz 256 samples raw/inverted normalized',
                   decoder='SPPG same center 96:224 and threshold 0, same-class MINSEP 35',
                   overlap='D candidate within +/-8 samples of S candidate, counted once per D',
                   caveat='synthetic labels are second Gaussian centers; real unlabeled metrics are NOT accuracy'),indent=2)+'\n')
if __name__=='__main__':main()
