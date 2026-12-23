#!/usr/bin/env python3
"""Make reproducible plots from compare_models.py CSV results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results/full')
    args=p.parse_args();out=args.results
    summary=pd.read_csv(out/'summary.csv')
    all_s=['clean','familiar','high_noise','weak_diastolic','shifted_morphology']
    nn=summary[(summary.scenario.isin(all_s))&(summary.landmark=='D')&
               (summary.model.isin(['Original INT8','Negative-aware INT8']))]
    pivot=nn.pivot(index='scenario',columns='model',values='f1').reindex(all_s)
    fig,ax=plt.subplots(figsize=(10,4.9))
    x=np.arange(len(pivot));w=.36
    ax.bar(x-w/2,pivot['Original INT8'],w,label='Original QAT INT8')
    ax.bar(x+w/2,pivot['Negative-aware INT8'],w,label='Negative-aware QAT INT8')
    ax.set_xticks(x,labels=['Clean','Familiar','High noise','Weak secondary','Shifted shape'])
    ax.set_ylim(0,1.06);ax.set_ylabel('Synthetic D-class F1 (±100 ms)')
    ax.set_title('Secondary-component detection after negative-aware QAT')
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/'detection_f1_comparison.png',dpi=180);plt.close(fig)
    print('Created',out/'detection_f1_comparison.png')
if __name__=='__main__':main()
