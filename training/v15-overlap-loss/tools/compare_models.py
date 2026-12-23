#!/usr/bin/env python3
"""Compare baseline and negative-aware FP32/INT8 under identical held-out virtual recordings.

Uses real Noodle2 C++ tiled graph for both INT8 variants, never a PyTorch
pseudo-quantized inference approximation. D labels are SYNTHETIC template centers.
"""
import argparse, json, subprocess, tempfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from peaknet_quant_support import PeakNet,to_int8_input
from negative_training_data import generate_record
from ppg_synth import FS,WIN,synth_record
from evaluate_virtual_subjects import (SCENARIOS,shape_profile,scenario_profile,
                                       decode,match_events,aggregates,CENTER_FIRST,CENTER_LAST,HOP)
ROOT=Path(__file__).resolve().parents[1]
SCEN_ALL=tuple(SCENARIOS)+('noise_only',)

def run_bin(command,quantized):
    with tempfile.TemporaryDirectory(prefix='sppg_comp_') as t:
        inp=Path(t)/'input.bin';out=Path(t)/'output.bin'
        quantized.tofile(inp)
        sub=subprocess.run([str(command),str(inp),str(out)],check=True,capture_output=True,text=True)
        print(sub.stderr.strip(),flush=True)
        return np.fromfile(out,np.int8).reshape(-1,2,WIN)

def main(args):
    torch.set_num_threads(args.threads)
    bpms=[int(x) for x in args.bpms.split(',')]
    scenarios=[x.strip() for x in args.scenarios.split(',')]
    for s in scenarios:
        if s not in SCEN_ALL:raise ValueError('unknown scenario '+s)
    args.output.mkdir(parents=True,exist_ok=True)
    records=[]; windows=[]; example=None
    for scenario in scenarios:
        for bpm in bpms:
            for subject in range(args.subjects):
                seed=args.seed+subject*100003+bpms.index(bpm)*1009+SCEN_ALL.index(scenario)*20011
                rng=np.random.default_rng(seed)
                if scenario=='noise_only':
                    wave,s_gt,d_gt=generate_record('noise_only',args.seconds,rng)
                else:
                    shape=scenario_profile(shape_profile(subject),scenario)
                    wave,s_gt,d_gt,_=synth_record(P=shape,noise0=80 if scenario=='high_noise' else 11.5,
                                                   dur=args.seconds,rng=rng,hr=bpm,clean=(scenario=='clean'))
                    if scenario=='absent_diastolic': d_gt=np.array([],dtype=int)
                starts=list(range(0,len(wave)-WIN+1,HOP))
                if not starts:raise ValueError('seconds too short')
                r=dict(scenario=scenario,bpm=bpm,subject=subject,record_id=f'{scenario}_{bpm}_{subject}',
                       s_gt=s_gt,d_gt=d_gt,starts=starts,indices=[],
                       coverage_start=starts[0]+CENTER_FIRST,
                       coverage_end=starts[-1]+CENTER_LAST)
                for start in starts:
                    w=wave[start:start+WIN];z=(w-w.mean())/(w.std()+1e-9)
                    r['indices'].append(len(windows));windows.append(z.astype(np.float32))
                records.append(r)
    X=np.asarray(windows,np.float32)
    print('Simulation: records=',len(records),'windows=',len(X),flush=True)
    base_man=json.loads((ROOT/'baseline/include/peaknet_manifest.json').read_text())
    new_man=json.loads((ROOT/'include/peaknet_manifest.json').read_text())
    qbase=to_int8_input(X,base_man['input_scale'])
    qnew=to_int8_input(X,new_man['input_scale'])
    old_int=run_bin(ROOT/'build/batch_baseline',qbase)
    new_int=run_bin(ROOT/'build/batch_noodle2',qnew)
    old_model=PeakNet()
    old_model.load_state_dict(torch.load(ROOT/'assets/peaknet_ppg.pt',map_location='cpu',weights_only=True))
    new_model=PeakNet()
    new_model.load_state_dict(torch.load(ROOT/'include/peaknet_negative_fp32.pt',map_location='cpu',weights_only=True))
    def fp32_predict(model):
        model.eval();l=[]
        with torch.no_grad():
            for i in range(0,len(X),args.batch_size):
                l.append(model(torch.from_numpy(X[i:i+args.batch_size,None,:])).numpy())
        return np.concatenate(l)
    allpred={'Original FP32':fp32_predict(old_model),
             'Original INT8':old_int,
             'Negative-aware FP32':fp32_predict(new_model),
             'Negative-aware INT8':new_int}
    table=[]
    for r in records:
        first=r['coverage_start'];end=r['coverage_end']
        truth={0:[int(t) for t in r['s_gt'] if first<=t<end],
               1:[int(t) for t in r['d_gt'] if first<=t<end]}
        for model_name,o in allpred.items():
            predicted={0:[],1:[]}
            for idx,start in zip(r['indices'],r['starts']):
                dd=decode(o[idx],start)
                predicted[0].extend(p for p,_ in dd[0]);predicted[1].extend(p for p,_ in dd[1])
            for ch in (0,1):
                mat=match_events(truth[ch],predicted[ch],args.tolerance_samples)
                table.append(dict(record_id=r['record_id'],scenario=r['scenario'],
                                  subject=r['subject'],bpm=r['bpm'],model=model_name,
                                  landmark='S' if ch==0 else 'D',coverage_sec=(end-first)/FS,**mat))
    detail=pd.DataFrame(table)
    summary=aggregates(detail,['scenario','model','landmark'])
    for f in (summary,):
        mask=(f.scenario.isin(['noise_only','absent_diastolic']))&(f.landmark=='D')
        f.loc[mask,['f1','recall']]=float('nan')
        mask=(f.scenario=='noise_only')&(f.landmark=='S')
        f.loc[mask,['f1','recall']]=float('nan')
    neg=detail[((detail.scenario=='absent_diastolic')&(detail.landmark=='D'))|
               ((detail.scenario=='noise_only')&(detail.landmark.isin(['D','S'])))]
    fps=neg.groupby(['scenario','model','landmark'],as_index=False).agg(fp=('fp','sum'),sec=('coverage_sec','sum'))
    fps['fp_per_min']=fps.fp*60/fps.sec
    detail.to_csv(args.output/'records.csv',index=False)
    summary.to_csv(args.output/'summary.csv',index=False)
    fps.to_csv(args.output/'negative_controls.csv',index=False)
    print('\nSYNTHETIC negative controls: false predictions per minute',flush=True)
    print(fps[['scenario','landmark','model','fp_per_min']].to_string(index=False,float_format=lambda x:f'{x:.2f}'),flush=True)
    print('\nPositive-present F1 (landmarks generated by simulator):',flush=True)
    sel=summary[summary.scenario.isin(['clean','familiar','high_noise','weak_diastolic','shifted_morphology'])]
    print(sel.pivot_table(index=['scenario','landmark'],columns='model',values='f1').round(3).to_string(),flush=True)
    settings=dict(seed=args.seed,subjects=args.subjects,seconds=args.seconds,bpm=bpms,
                  scenarios=scenarios,num_windows=len(X),num_records=len(records),
                  decoder='SPPG v13 candidate decoder; no new thresholds',
                  tolerance_samples=args.tolerance_samples,
                  limitations='Synthetic waveforms; D target = synthetic component center. Not independent real-subject generalization.')
    (args.output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sub=fps[(fps.scenario=='absent_diastolic')&(fps.landmark=='D')].set_index('model')
    labels=['Original FP32','Original INT8','Negative-aware FP32','Negative-aware INT8']
    vals=[float(sub.loc[l,'fp_per_min']) for l in labels]
    fig,ax=plt.subplots(figsize=(8,4.5));ax.barh(labels,vals);ax.invert_yaxis()
    ax.set(xlabel='False D-class predictions/minute',title='Synthetic absent-secondary negative control')
    for i,v in enumerate(vals):ax.text(v+.5,i,f'{v:.1f}',va='center')
    ax.set_xlim(0,max(vals)*1.21+1);fig.tight_layout()
    fig.savefig(args.output/'false_d_per_min.png',dpi=160);plt.close(fig)
    return summary,fps
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261115)
    p.add_argument('--subjects',type=int,default=8)
    p.add_argument('--seconds',type=int,default=16)
    p.add_argument('--bpms',default='45,60,75,90,105,120')
    p.add_argument('--scenarios',default=','.join(SCEN_ALL))
    p.add_argument('--tolerance-samples',type=int,default=10)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--output',type=Path,default=ROOT/'results')
    main(p.parse_args())
