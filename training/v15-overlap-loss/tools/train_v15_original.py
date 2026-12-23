#!/usr/bin/env python3
"""Supervised FP32 adaptation followed by QAT, same six Conv1D layers.

Export Noodle2 INT8 & exact C++ golden vectors. These are synthetic waveform labels.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from negative_training_data import CASES,make_negative_windows
from peaknet_quant_support import (PeakNet,calibrate,checkpoint_vector_test,
                                save_artifacts,real_windows)

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fp32-epochs',type=int,default=6)
    p.add_argument('--qat-epochs',type=int,default=6)
    p.add_argument('--train-records',type=int,default=120)
    p.add_argument('--val-records',type=int,default=40)
    p.add_argument('--record-seconds',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--fp32-lr',type=float,default=1e-4)
    p.add_argument('--qat-lr',type=float,default=3e-5)
    p.add_argument('--seed',type=int,default=1007)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--real-data-dir',type=Path,default=None,help='Unlabeled recordings for scale calibration ONLY')
    p.add_argument('--output',type=Path,default=ROOT/'include')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    args.checkpoint=ROOT/'assets/peaknet_ppg.pt'
    args.testvector=ROOT/'assets/peaknet_ppg_testvector.h'
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);np.random.seed(args.seed)
    model=PeakNet()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    orig_test,checkerr=checkpoint_vector_test(model,args.testvector)
    X,Y,cases=make_negative_windows(args.train_records,args.record_seconds,args.seed)
    VX,VY,vcases=make_negative_windows(args.val_records,args.record_seconds,args.seed+91919)
    print('Training windows:',len(X),'validation windows:',len(VX),'train cases:',
          {c:int((cases==c).sum()) for c in CASES},flush=True)
    def loss(x,y):
        return F.binary_cross_entropy_with_logits(x,y,weight=1+9*y)
    def eval_losses():
        model.eval();total=0.;count=0
        group={c:[0.,0] for c in CASES}
        with torch.no_grad():
            for i in range(0,len(VX),args.batch_size):
                t=torch.from_numpy(VX[i:i+args.batch_size,None,:]);
                a=torch.from_numpy(VY[i:i+args.batch_size]);out=model(t)
                l=F.binary_cross_entropy_with_logits(out,a,weight=1+9*a,reduction='none').mean(dim=(1,2)).numpy()
                for j,v in enumerate(l):
                    c=vcases[i+j];group[c][0]+=float(v);group[c][1]+=1
                    total+=float(v);count+=1
        return total/count,{c:round(v[0]/v[1],5) if v[1] else None for c,v in group.items()}
    before,by_case_before=eval_losses()
    print('Original FP32 validation weighted BCE:',round(before,5),by_case_before,flush=True)
    history=[]
    def stage(label,epochs,lr):
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1.e-4)
        best=1e9; best_dict=None
        for ep in range(epochs):
            model.train();order=torch.randperm(len(X));s=0.;t0=time.monotonic()
            for a in range(0,len(X),args.batch_size):
                ids=order[a:a+args.batch_size].numpy()
                x=torch.from_numpy(X[ids,None,:]);y=torch.from_numpy(Y[ids]);
                if label=='QAT': x=x+torch.randn_like(x)*.015
                o=model(x);l=loss(o,y)
                opt.zero_grad();l.backward();opt.step();s+=float(l)*len(ids)
            val,groups=eval_losses()
            history.append(dict(stage=label,epoch=ep+1,train_loss=s/len(X),val_loss=val,by_case=groups))
            print(f'{label} {ep+1}/{epochs} train={s/len(X):.5f} val={val:.5f} cases={groups} elapsed={time.monotonic()-t0:.1f}s',flush=True)
            if val<best:best=val;best_dict={k:v.detach().clone() for k,v in model.state_dict().items()}
        if best_dict:model.load_state_dict(best_dict)
        return eval_losses()[0]
    model.qat=False
    fp32_loss=stage('FP32',args.fp32_epochs,args.fp32_lr)
    torch.save(model.state_dict(),args.output/'peaknet_negative_fp32.pt')
    real=real_windows(args.real_data_dir,limit=96) if args.real_data_dir else np.empty((0,256),np.float32)
    calib=np.concatenate([X[:min(len(X),96)],real],axis=0)
    scales,stats=calibrate(model,calib)
    model.scales=scales;model.qat=True
    start_qat,qat_cases_before=eval_losses()
    qat_loss=stage('QAT',args.qat_epochs,args.qat_lr)
    metrics=dict(original_fp32_weighted_bce=before,negative_aware_fp32_weighted_bce=fp32_loss,
                 initial_fakequant_weighted_bce=start_qat,final_qat_weighted_bce=qat_loss,
                 train_windows=len(X),val_windows=len(VX),cases_train={c:int((cases==c).sum()) for c in CASES},
                 cases_val={c:int((vcases==c).sum()) for c in CASES},
                 real_unlabelled_calibration_windows=len(real),training_history=history,
                 original_testvector_fp32_error=checkerr,
                 caution='Synthetic generator domain. D means the SECOND GAUSSIAN component center; not a clinically verified diastolic wave.')
    meta=save_artifacts(args,model,scales,stats,metrics,orig_test)
    torch.save({'state_dict':model.state_dict(),'activation_scales':scales,'metrics':metrics},args.output/'peaknet_negative_qat.pt')
    (args.output/'training_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('EXPORT COMPLETE parameter_bytes=',meta['parameter_bytes'],'golden=',len(meta['golden_names']),flush=True)
if __name__=='__main__':main()
