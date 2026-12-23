#!/usr/bin/env python3
"""Reproducible virtual-subject stress test of original FP32 and actual Noodle2 INT8.

Labels are SYNTHETIC pulse-template landmarks (not clinician-verified physiology).
The model was trained on the same family of synthetic generator; familiar-mode
metrics are therefore generator-domain tests, not independent clinical evidence.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from ppg_synth import FS, WIN, P_DEFAULT, synth_record  # noqa: E402
from peaknet_quant_support import PeakNet, to_int8_input  # noqa: E402

BPM_DEFAULT=(45,60,75,90,105,120)
SCENARIOS=('clean','familiar','high_noise','weak_diastolic','shifted_morphology','absent_diastolic')
HOP=128
CENTER_FIRST=96
CENTER_LAST=224


def shape_profile(index: int):
    """One stable mathematical waveform profile per virtual subject."""
    p=P_DEFAULT.copy()
    mod=index%8
    if mod==1:
        p[:,0]*=1.25; p[:,2]*=.80
    elif mod==2:
        p[:,0]*=.88; p[:,2]*=1.25
    elif mod==3:
        p[:,3]*=1.65; p[:,4]+=.02
    elif mod==4:
        p[:,3]*=.60; p[:,4]+=.04
    elif mod==5:
        p[:,5]*=.75; p[:,4]-=.04
    elif mod==6:
        p[:,6]*=1.18; p[:,8]*=1.18
    elif mod==7:
        p[:,1]+=.012; p[:,7]+=.04; p[:,3]*=.80
    return p


def scenario_profile(base, scenario):
    p=base.copy()
    if scenario=='weak_diastolic':
        p[:,3]*=.12; p[:,4]+=.05
    if scenario=='absent_diastolic':
        p[:,3]=0.0  # remove labeled second Gaussian
        p[:,6]=0.0  # remove broad later component too: single-peak negative control
    if scenario=='shifted_morphology':
        p[:,2]*=1.45; p[:,4]+=.075; p[:,5]*=1.45; p[:,7]-=.04
        p[:,3]*=.50
    return p


def decode(output, start: int):
    """Mirror peaknet_live::extract_candidates(), including central decoding.
    output: [2,256] float logits or int8 logits, threshold >=0.
    """
    candidates={0:[],1:[]}
    for channel in (0,1):
        last=-1000
        for i in range(CENTER_FIRST,CENTER_LAST):
            score=float(output[channel,i]); trace=output[channel]
            if score<0 or score<float(trace[i-1]) or score<=float(trace[i+1]):
                continue
            arr=candidates[channel]
            if arr and last>=0 and i-last<35:
                if score>arr[-1][1]:
                    arr[-1]=(start+i,score)
                    last=i
                continue
            arr.append((start+i,score));last=i
    return candidates


def match_events(target, predicted, tolerance=10):
    target=np.asarray(target,dtype=int)
    predicted=np.asarray(predicted,dtype=int)
    pairs=[]
    for i,t in enumerate(target):
        for j,p in enumerate(predicted):
            dist=abs(int(t)-int(p))
            if dist<=tolerance:pairs.append((dist,i,j))
    used_t=set();used_p=set();error=[]
    for dist,i,j in sorted(pairs):
        if i in used_t or j in used_p:continue
        used_t.add(i);used_p.add(j);error.append(dist)
    tp=len(used_t);fp=len(predicted)-tp;fn=len(target)-tp
    return dict(tp=tp,fp=fp,fn=fn,mae_ms=float(np.mean(error)*1000/FS) if error else float('nan'))


def aggregates(df,columns):
    rows=[]
    for key,g in df.groupby(columns,dropna=False,sort=True):
        key=(key,) if not isinstance(key,tuple) else key
        r=dict(zip(columns,key))
        tp=int(g.tp.sum());fp=int(g.fp.sum());fn=int(g.fn.sum())
        r.update(tp=tp,fp=fp,fn=fn,
                 precision=tp/(tp+fp) if (tp+fp) else 0.,
                 recall=tp/(tp+fn) if (tp+fn) else 0.,
                 f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.,
                 subjects=int(g.subject.nunique()),
                 records=int(g.record_id.nunique()))
        rows.append(r)
    return pd.DataFrame(rows)


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bpms=[int(v) for v in args.bpms.split(',')]
    scenarios=[v.strip() for v in args.scenarios.split(',')]
    if any(v not in SCENARIOS for v in scenarios):
        raise ValueError('Available scenarios: '+','.join(SCENARIOS))
    if args.seconds<6:raise ValueError('--seconds must be >=6')
    args.output.mkdir(parents=True, exist_ok=True)
    rng_records=[];inputs=[];window_meta=[];example=None
    for scenario in scenarios:
        for bpm in bpms:
            for subject in range(args.subjects):
                # Unique deterministic subject × scenario × HR seed.
                seed=args.seed+subject*100003+bpms.index(bpm)*1009+SCENARIOS.index(scenario)*20011
                rng=np.random.default_rng(seed)
                template=scenario_profile(shape_profile(subject),scenario)
                signal,sys_gt,dia_gt,shoulder=synth_record(
                    P=template,noise0=80 if scenario=='high_noise' else 11.5,
                    dur=args.seconds,rng=rng,hr=bpm,clean=(scenario=='clean'))
                n=len(signal);starts=list(range(0,n-WIN+1,HOP))
                coverage_start=starts[0]+CENTER_FIRST
                coverage_end=starts[-1]+CENTER_LAST
                if scenario=='absent_diastolic':
                    dia_gt=np.empty(0,dtype=int)  # explicit negative control, no D component
                rid=f'{scenario}_{bpm:03d}_v{subject:02d}'
                rec=dict(record_id=rid,scenario=scenario,bpm=bpm,subject=subject,
                         sys_gt=sys_gt,dia_gt=dia_gt,
                         coverage_start=coverage_start,coverage_end=coverage_end,
                         signal=signal,starts=starts,window_ids=[])
                rng_records.append(rec)
                for start in starts:
                    w=signal[start:start+WIN]
                    z=((w-w.mean())/(w.std()+1e-9)).astype(np.float32)
                    window_meta.append((len(rng_records)-1,start))
                    rec['window_ids'].append(len(inputs))
                    inputs.append(z)
                if example is None and scenario=='familiar' and bpm==60 and subject==0:
                    example=rid
    xs=np.asarray(inputs,dtype=np.float32)
    scales=json.loads((ROOT/'include/peaknet_manifest.json').read_text())
    inp_scale=float(scales['input_scale'])
    qinputs=to_int8_input(xs,inp_scale)
    if not (ROOT/'build/batch_noodle2').exists():
        subprocess.run(['make','-C',str(ROOT)],check=True)
    with tempfile.TemporaryDirectory(prefix='virtual_ppg_') as tmp:
        input_file=Path(tmp)/'input.int8'
        output_file=Path(tmp)/'output.int8'
        qinputs.tofile(input_file)
        p=subprocess.run([str(ROOT/'build/batch_noodle2'),str(input_file),str(output_file)],
                         capture_output=True,text=True,check=True)
        print(p.stderr.strip(),flush=True)
        outint=np.fromfile(output_file,dtype=np.int8).reshape(-1,2,WIN)
    if len(outint)!=len(qinputs):raise RuntimeError('Noodle2 output count mismatch')
    # Independently run FP32 baseline on the *identical* normalized input windows.
    model=PeakNet()
    model.load_state_dict(torch.load(ROOT/'assets/peaknet_ppg.pt',map_location='cpu',weights_only=True))
    model.eval()
    outfp=[]
    with torch.no_grad():
        for i in range(0,len(xs),args.batch_size):
            output=model(torch.from_numpy(xs[i:i+args.batch_size,None,:]))
            outfp.append(output.numpy())
    outfp=np.concatenate(outfp,axis=0)
    if outfp.shape!=outint.shape:raise RuntimeError('FP32 shape mismatch')
    predictions={'Noodle2 INT8':outint,'Original FP32':outfp}
    metrics=[]; example_plot=None
    for ri,rec in enumerate(rng_records):
        first=rec['coverage_start'];end=rec['coverage_end']
        gold={0:[int(i) for i in rec['sys_gt'] if first<=i<end],
              1:[int(i) for i in rec['dia_gt'] if first<=i<end]}
        if not len(gold[0]) and not len(gold[1]):continue
        for name,outputs in predictions.items():
            pred={0:[],1:[]}
            for wi in rec['window_ids']:
                _,start=window_meta[wi]
                d=decode(outputs[wi],start)
                pred[0].extend([idx for idx,_ in d[0]])
                pred[1].extend([idx for idx,_ in d[1]])
            for ch in (0,1):
                a=match_events(gold[ch],pred[ch],args.tolerance_samples)
                metrics.append(dict(record_id=rec['record_id'],scenario=rec['scenario'],
                                   bpm=rec['bpm'],subject=rec['subject'],model=name,
                                   coverage_sec=(end-first)/FS,
                                   landmark=('S' if ch==0 else 'D'),**a))
            if name=='Noodle2 INT8' and rec['record_id']==example:
                example_plot=(rec,pred,gold)
    records=pd.DataFrame(metrics)
    by_hr=aggregates(records,['scenario','bpm','model','landmark'])
    by_scenario=aggregates(records,['scenario','model','landmark'])
    by_subject=aggregates(records,['scenario','subject','model','landmark'])
    # D class is absent by construction in this negative control; its F1 is undefined.
    for frame in (by_hr,by_scenario,by_subject):
        mask=(frame.scenario=='absent_diastolic') & (frame.landmark=='D')
        frame.loc[mask,['recall','f1']]=float('nan')
    neg=records[(records.scenario=='absent_diastolic') & (records.landmark=='D')]
    if len(neg):
        fp_summary=neg.groupby('model',as_index=False).agg(false_d=('fp','sum'),
                                covered_seconds=('coverage_sec','sum'))
        fp_summary['false_d_per_minute']=fp_summary.false_d*60/fp_summary.covered_seconds
        fp_summary.to_csv(args.output/'negative_control.csv',index=False)
        print('Absent-diastolic negative control (false D predictions per minute):')
        print(fp_summary.to_string(index=False,float_format=lambda x:f'{x:.2f}'))
    records.to_csv(args.output/'records.csv',index=False)
    by_hr.to_csv(args.output/'summary_by_hr.csv',index=False)
    by_scenario.to_csv(args.output/'summary_by_scenario.csv',index=False)
    by_subject.to_csv(args.output/'summary_by_subject.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for landmark in ('S','D'):
        fig,ax=plt.subplots(figsize=(10,5))
        for scenario in scenarios:
            if scenario=='absent_diastolic' and landmark=='D': continue
            z=by_hr[(by_hr.scenario==scenario)&(by_hr.model=='Noodle2 INT8')&
                    (by_hr.landmark==landmark)].sort_values('bpm')
            ax.plot(z.bpm,z.f1,marker='o',label=scenario)
        ax.set_ylim(0,1.05);ax.set_xticks(bpms)
        ax.set_xlabel('Synthetic BPM');ax.set_ylabel('Detection F1 (±'+str(args.tolerance_samples*10)+' ms)')
        ax.set_title(f'PeakNet Noodle2 INT8: synthetic {landmark}-class landmark F1')
        if ax.lines:ax.legend()
        ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(args.output/f'f1_{landmark.lower()}_by_bpm.png',dpi=150);plt.close(fig)
    if example_plot:
        rec,pred,gold=example_plot
        fig,ax=plt.subplots(figsize=(12,4.5))
        t=np.arange(len(rec['signal']))/FS
        z=(rec['signal']-rec['signal'].mean())/(rec['signal'].std()+1e-9)
        ax.plot(t,z,label='Simulated PPG (normalized)',linewidth=1.2)
        top=ax.get_ylim()[1]
        for ch,clr,name in ((0,'C2','S'),(1,'C3','D')):
            gt=np.asarray(gold[ch]); pr=np.asarray(pred[ch]);
            ax.scatter(gt/FS,np.interp(gt/FS,t,z),marker=('o' if ch==0 else 's'),
                       facecolors='none',edgecolors=clr,s=55,label=f'{name} synthetic targets')
            ax.scatter(pr/FS,np.interp(pr/FS,t,z),marker=('x' if ch==0 else '+'),
                       color=clr,s=32,label=f'{name}? NN candidates')
        ax.set_xlim(rec['coverage_start']/FS,rec['coverage_end']/FS)
        ax.set_xlabel('Time (s)');ax.set_ylabel('Normalized amplitude')
        ax.set_title('Virtual subject example — NN markers versus generated targets')
        ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(args.output/'example_virtual_recording.png',dpi=150);plt.close(fig)
    setup=dict(seed=args.seed,bpm=bpms,scenarios=scenarios,
               subject_count=args.subjects,record_seconds=args.seconds,
               total_records=len(rng_records),total_windows=len(xs),
               tolerance_samples=args.tolerance_samples,fs_hz=FS,
               decoder='exact Python translation of SPPG v13 peaknet_live.h; logit threshold 0; center 96:224; same-class separation 35',
               evaluation='generated synthetic S center: actual local template peak, D center: Gaussian-template location',
               caveat='Synthetic tests do not validate real physiological landmarks, diverse human subjects, or clinical performance')
    (args.output/'study_settings.json').write_text(json.dumps(setup,indent=2)+'\n')
    print('\n=== Noodle2 INT8 results by scenario, ±%d ms ===' %(args.tolerance_samples*10))
    print(by_scenario[by_scenario.model=='Noodle2 INT8'][['scenario','landmark','precision','recall','f1']].to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    return by_scenario,by_hr,setup

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261115)
    p.add_argument('--subjects',type=int,default=8)
    p.add_argument('--seconds',type=int,default=16)
    p.add_argument('--bpms',default='45,60,75,90,105,120')
    p.add_argument('--scenarios',default=','.join(SCENARIOS))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--tolerance-samples',type=int,default=10)
    p.add_argument('--output',type=Path,default=ROOT/'results')
    run(p.parse_args())
