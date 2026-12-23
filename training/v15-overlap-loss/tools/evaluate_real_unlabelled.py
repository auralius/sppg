#!/usr/bin/env python3
"""Inference-only comparison on actual SPPG CSVs, NO labeled accuracy claims.

Reports predictions/minute from old and new exported Noodle2 models. Does NOT
claim predictions are valid systolic/diastolic physiological landmarks.
"""
import argparse, json, subprocess, tempfile, re
from pathlib import Path
import numpy as np
import pandas as pd
from peaknet_quant_support import to_int8_input
from evaluate_virtual_subjects import decode,FS,WIN,CENTER_FIRST,CENTER_LAST,HOP
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'results/real_unlabelled.csv')
    args=p.parse_args()
    files=[f for f in sorted(args.csv_dir.glob('PPG*.CSV')) if re.fullmatch(r'PPG\d{4}\.CSV',f.name)]
    if not files:raise SystemExit('No PPG*.CSV files found')
    records=[]; windows=[]
    for f in files:
        try:
            df=pd.read_csv(f,comment='#')
            # Physically the IR photodiode waveform is inverted for the model.
            raw=-df['ir'].to_numpy(dtype=float)
        except Exception as e:
            print('skip',f,e);continue
        starts=list(range(0,len(raw)-WIN+1,HOP))
        if not starts:continue
        r=dict(file=f.name,starts=starts,ids=[],coverage_sec=(starts[-1]+CENTER_LAST-starts[0]-CENTER_FIRST)/FS)
        for s in starts:
            w=raw[s:s+WIN];z=((w-w.mean())/(w.std()+1e-9)).astype(np.float32)
            r['ids'].append(len(windows));windows.append(z)
        records.append(r)
    x=np.asarray(windows,dtype=np.float32)
    if not len(x):raise SystemExit('No usable windows')
    outputs={}
    for model,header,exe in [('Original INT8',ROOT/'baseline/include/peaknet_manifest.json',ROOT/'build/batch_baseline'),
                             ('Negative-aware INT8',ROOT/'include/peaknet_manifest.json',ROOT/'build/batch_noodle2')]:
        scale=json.loads(header.read_text())['input_scale']
        q=to_int8_input(x,scale)
        with tempfile.TemporaryDirectory() as t:
            inp=Path(t)/'x';out=Path(t)/'y'
            q.tofile(inp)
            s=subprocess.run([str(exe),str(inp),str(out)],text=True,capture_output=True,check=True)
            print(s.stderr.strip())
            outputs[model]=np.fromfile(out,np.int8).reshape(-1,2,WIN)
    rows=[]
    for record in records:
        for model,o in outputs.items():
            pred={0:[],1:[]}
            for idx,start in zip(record['ids'],record['starts']):
                peaks=decode(o[idx],start)
                for cls in (0,1):pred[cls].extend(t for t,_ in peaks[cls])
            for cls in (0,1):
                rows.append(dict(record=record['file'],model=model,channel='S?' if cls==0 else 'D?',
                                 candidate_count=len(pred[cls]),
                                 coverage_sec=record['coverage_sec'],
                                 candidates_per_min=len(pred[cls])*60/record['coverage_sec']))
    frame=pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.output,index=False)
    print('\nUNLABELLED real SPPG — candidate detections/minute (NOT accuracy):')
    print(frame.groupby(['model','channel']).agg(count=('candidate_count','sum'),sec=('coverage_sec','sum'))
          .assign(per_min=lambda d:d['count']*60/d['sec']).to_string(float_format=lambda f:f'{f:.2f}'))
    print('Saved',args.output)
if __name__=='__main__':main()
