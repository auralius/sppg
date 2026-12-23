#!/usr/bin/env python3
"""SPPG v15 exact 4-case synthetic generator + optional cross-class exclusion regularization.

Retains v15's pretrained checkpoint, train/val generation seeds, six-layer
architecture, weighted BCE, FP32/QAT epochs, AdamW settings and Noodle2 export.
Only objective differs when --overlap-lambda > 0.

Penalty = mean(sigmoid(D) * maxpool(sigmoid(S), +/- guard) * (1-D_target)).
The label mask avoids explicitly penalizing a known positive D target.
No D is ever forced to occur, and maximizing S-to-D separation is NOT the goal.
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from negative_training_data import CASES, make_negative_windows
from peaknet_quant_support import (PeakNet,calibrate,checkpoint_vector_test,
                                   save_artifacts,real_windows)
ROOT=Path(__file__).resolve().parents[1]

def exclusion(o,y,guard):
    ps=torch.sigmoid(o[:,0:1,:]);pd=torch.sigmoid(o[:,1:2,:])
    close_s=F.max_pool1d(ps,kernel_size=guard*2+1,stride=1,padding=guard)
    # The true D label is a Gaussian heatmap; never penalize its own positive region.
    return (pd*close_s*(1.0-y[:,1:2,:])).mean()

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
    p.add_argument('--overlap-lambda',type=float,default=.2)
    p.add_argument('--guard',type=int,default=8,help='S/D exclusion radius in samples, 8=80 ms at 100 Hz')
    p.add_argument('--real-data-dir',type=Path,default=None,help='UNLABELED scale calibration only')
    p.add_argument('--output',type=Path,default=ROOT/'include')
    args=p.parse_args()
    assert args.guard>=0 and args.overlap_lambda>=0
    args.output.mkdir(parents=True,exist_ok=True)
    args.checkpoint=ROOT/'assets/peaknet_ppg.pt'
    args.testvector=ROOT/'assets/peaknet_ppg_testvector.h'
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);np.random.seed(args.seed)
    model=PeakNet()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    orig_test,checkerr=checkpoint_vector_test(model,args.testvector)
    X,Y,cases=make_negative_windows(args.train_records,args.record_seconds,args.seed)
    VX,VY,vcases=make_negative_windows(args.val_records,args.record_seconds,args.seed+91919)
    digest=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    fingerprints=dict(train_X_sha256=digest(X),train_Y_sha256=digest(Y),
                      val_X_sha256=digest(VX),val_Y_sha256=digest(VY))
    print('TRAIN DATA v15 4-case generator fingerprints:',fingerprints,flush=True)
    print('Training windows:',len(X),'validation windows:',len(VX),'train cases:',
          {c:int((cases==c).sum()) for c in CASES},flush=True)
    def weighted_bce(o,y):
        return F.binary_cross_entropy_with_logits(o,y,weight=1+9*y)
    def objective(o,y):
        return weighted_bce(o,y)+args.overlap_lambda*exclusion(o,y,args.guard)
    def eval_losses():
        model.eval();tot=0.;total_bce=0.;total_ex=0.;count=0
        group={c:[0.,0] for c in CASES}
        with torch.no_grad():
            for i in range(0,len(VX),args.batch_size):
                t=torch.from_numpy(VX[i:i+args.batch_size,None,:])
                a=torch.from_numpy(VY[i:i+args.batch_size]);out=model(t)
                bb=F.binary_cross_entropy_with_logits(out,a,weight=1+9*a,reduction='none').mean(dim=(1,2))
                ee=(torch.sigmoid(out[:,1:2,:])*F.max_pool1d(torch.sigmoid(out[:,0:1,:]),
                     kernel_size=2*args.guard+1,stride=1,padding=args.guard)*(1-a[:,1:2,:])).mean(dim=(1,2))
                for j,v in enumerate(bb.tolist()):
                    c=vcases[i+j];group[c][0]+=v;group[c][1]+=1
                    total_bce+=v;total_ex+=float(ee[j]);count+=1
        return (total_bce/count+args.overlap_lambda*total_ex/count,total_bce/count,
                total_ex/count,{c:round(v[0]/v[1],5) if v[1] else None for c,v in group.items()})
    before=eval_losses()
    print('Original FP32 validation: total=%.5f BCE=%.5f overlap=%.5f'%before[:3],before[3],flush=True)
    history=[]
    def stage(label,epochs,lr):
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1.e-4)
        best=1e9;best_dict=None
        for ep in range(epochs):
            model.train();order=torch.randperm(len(X));s=0.;t0=time.monotonic()
            for a in range(0,len(X),args.batch_size):
                ids=order[a:a+args.batch_size].numpy()
                x=torch.from_numpy(X[ids,None,:]);y=torch.from_numpy(Y[ids])
                if label=='QAT': x=x+torch.randn_like(x)*.015
                o=model(x);l=objective(o,y)
                opt.zero_grad();l.backward();opt.step();s+=float(l)*len(ids)
            val,bce,ov,groups=eval_losses()
            history.append(dict(stage=label,epoch=ep+1,train_objective=s/len(X),
                                val_objective=val,val_bce=bce,val_overlap=ov,by_case=groups))
            print(f'{label} {ep+1}/{epochs} train={s/len(X):.5f} val_obj={val:.5f} '
                  f'val_BCE={bce:.5f} overlap={ov:.5f} groups={groups} elapsed={time.monotonic()-t0:.1f}s',flush=True)
            if val<best:best=val;best_dict={k:v.detach().clone() for k,v in model.state_dict().items()}
        if best_dict:model.load_state_dict(best_dict)
        return eval_losses()
    model.qat=False
    fp=stage('FP32',args.fp32_epochs,args.fp32_lr)
    torch.save(model.state_dict(),args.output/'peaknet_negative_fp32.pt')
    real=real_windows(args.real_data_dir,limit=96) if args.real_data_dir else np.empty((0,256),np.float32)
    calib=np.concatenate([X[:min(len(X),96)],real],axis=0)
    scales,stats=calibrate(model,calib)
    model.scales=scales;model.qat=True
    initial_qat=eval_losses()
    qat=stage('QAT',args.qat_epochs,args.qat_lr)
    metrics=dict(experiment='v15_negative_aware_plus_cross_class_exclusion',
                 overlap_lambda=args.overlap_lambda,guard_samples=args.guard,
                 train_fingerprints=fingerprints,
                 original_fp32_validation=dict(total=before[0],bce=before[1],overlap=before[2]),
                 final_fp32_validation=dict(total=fp[0],bce=fp[1],overlap=fp[2]),
                 initial_qat_validation=dict(total=initial_qat[0],bce=initial_qat[1],overlap=initial_qat[2]),
                 final_qat_validation=dict(total=qat[0],bce=qat[1],overlap=qat[2]),
                 train_windows=len(X),val_windows=len(VX),
                 cases_train={c:int((cases==c).sum()) for c in CASES},
                 cases_val={c:int((vcases==c).sum()) for c in CASES},
                 real_unlabelled_calibration_windows=len(real),training_history=history,
                 original_testvector_fp32_error=checkerr,
                 caution='D is the generator second Gaussian center, not adjudicated physiological diastolic peak')
    meta=save_artifacts(args,model,scales,stats,metrics,orig_test)
    torch.save({'state_dict':model.state_dict(),'activation_scales':scales,'metrics':metrics},args.output/'peaknet_negative_qat.pt')
    (args.output/'training_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('EXPORT COMPLETE parameter_bytes=',meta['parameter_bytes'],'golden=',len(meta['golden_names']),flush=True)
if __name__=='__main__':main()
