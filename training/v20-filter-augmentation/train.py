import argparse,csv,json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tools'))
from peaknet_quant_support import PeakNet,save_artifacts,parse_testvector
from negative_training_data import make_negative_windows
from finetune_real import data_from_csv
MIX={'a':(24,8,0),'b':(18,6,8),'c':(12,4,16)}
KEYS=('synthetic_S_bce','synthetic_D_bce','real_dev_S_bce','real_dev_D_bce','ppgbp_S_bce')
def load():
    x,y,m,rec,_=data_from_csv(ROOT/'data/real_256_windows_reviewed.csv');x=x[:,None,:];m=np.broadcast_to(m[:,:,None],y.shape).copy()
    h=json.loads((ROOT/'baseline/training_metrics.json').read_text());v=np.isin(rec,h['heldout_recordings']);assert set(rec[~v])==set(h['train_recordings']) and v.sum()==35 and (~v).sum()==126
    def source(split):
        with np.load(ROOT/'data'/f'{split}.npz',allow_pickle=False) as z:xx=z['x'];s=z['s'];valid=z['valid'].astype(bool);names=z['names']
        delta=np.arange(256)[None,:]-s[:,None];yy=np.zeros((len(s),2,256),np.float32);mm=yy.copy();yy[:,0]=np.exp(-.5*(delta/3)**2);mm[:,0]=valid&(abs(delta)<=12)
        assert valid[np.arange(len(s)),s].all() and len(s)=={'train':127,'val':18}[split]
        return (xx,yy,mm),s,names
    tr,_,tn=source('train');va,vs,vn=source('val');assert not set(tn)&set(vn)
    def synth(n,seed):
        xx,yy,case=make_negative_windows(n_records=n,dur=12,seed=seed);return (xx[:,None,:],yy,np.ones_like(yy)),case
    st,_=synth(120,1007);sv,cases=synth(40,92926)
    return [st,(x[~v],y[~v],m[~v]),tr],[sv,(x[v],y[v],m[v]),va],vs,cases

def loss_parts(o,y,m):
    n=m.sum(-1);present=(n>0).float();b=F.binary_cross_entropy_with_logits(o,y,weight=1+9*y,reduction='none');b=(b*m).sum(-1)/n.clamp_min(1)
    bce=(b*present).sum()/present.sum().clamp_min(1)
    near=F.max_pool1d(torch.sigmoid(o[:,0:1]),17,stride=1,padding=8)
    per=(torch.sigmoid(o[:,1:2])*near*(1-y[:,1:2])*m[:,1:2]).sum((1,2))/n[:,1].clamp_min(1)
    return bce,(per*present[:,1]).sum()/present[:,1].sum().clamp_min(1)

def peaks(a):
    out=[]
    for i in range(96,224):
        if a[i]<0 or a[i]<a[i-1] or a[i]<=a[i+1]:continue
        if out and i-out[-1]<35:
            if a[i]>a[out[-1]]:out[-1]=i
        else:out.append(i)
    return out

def match(ref,pred,tol=5):
    a=sorted(ref);b=sorted(pred);i=j=0;err=[]
    while i<len(a) and j<len(b):
        if b[j]<a[i]-tol:j+=1
        elif a[i]<b[j]-tol:i+=1
        else:err.append(abs(a[i]-b[j]));i+=1;j+=1
    return err

def evaluate(model,pools,source_s,cases):
    model.eval();result={}
    with torch.no_grad():
        for name,(x,y,m) in zip(('synthetic','real_dev','ppgbp'),pools):
            o=torch.cat([model(torch.from_numpy(x[i:i+48])) for i in range(0,len(x),48)])
            yt=torch.from_numpy(y);mt=torch.from_numpy(m);n=mt.sum(-1);ok=n>0
            b=F.binary_cross_entropy_with_logits(o,yt,weight=1+9*yt,reduction='none');ch=(b*mt).sum(-1)/n.clamp_min(1)
            for c,label in enumerate(('S','D')):
                if ok[:,c].any():result[f'{name}_{label}_bce']=float(ch[ok[:,c],c].mean())
            if name=='ppgbp':
                errs=[]
                for row,s in zip(o.numpy()[:,0],source_s):
                    cand=[i for i in range(max(1,int(s)-5),min(255,int(s)+6)) if row[i]>=0 and row[i]>=row[i-1] and row[i]>row[i+1]]
                    if cand:errs.append(abs(max(cand,key=lambda i:row[i])-s)*10)
                result.update(ppgbp_S_ref_hits=len(errs),ppgbp_S_ref_total=len(source_s),ppgbp_S_mae_ms=float(np.mean(errs)) if errs else None)
            else:
                counts=np.zeros((2,4),int);noise=0;seconds=0.
                for k,log in enumerate(o.numpy()):
                    sp=peaks(log[0]);dp=[p for p in peaks(log[1]) if all(abs(p-s)>8 for s in sp)]
                    for c,pred in enumerate((sp,dp)):
                        if not ok[k,c]:continue
                        ref=[i for i in range(96,224) if y[k,c,i]>=.999999];errors=match(ref,pred,5 if c==0 else 10);t=len(errors);counts[c]+=[t,len(pred)-t,len(ref)-t,sum(errors)]
                    if name=='synthetic' and cases[k]=='noise_only':noise+=len(sp);seconds+=1.28
                for c,label in enumerate(('S','D')):
                    t,f,n,e=counts[c];p=f'{name}_{label}_';result.update({p+'tp':int(t),p+'fp':int(f),p+'fn':int(n),p+'f1':float(2*t/max(1,2*t+f+n)),p+'mae_ms':float(10*e/t) if t else None})
                if name=='synthetic':result['synthetic_noise_S_fp_per_min']=60*noise/max(seconds,1e-9)
    return result

def score(m,base):
    r=[m[k]/max(base[k],1e-9) for k in KEYS];return ((r[0]+r[1])/2+(r[2]+r[3])/2+r[4])/3

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=MIX,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--steps',type=int,default=48);p.add_argument('--threads',type=int,default=2);p.add_argument('--out',type=Path,default=ROOT/'runs_v19');a=p.parse_args();assert min(a.epochs,a.steps,a.threads)>0
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    pools,dev,ss,cases=load();ck=torch.load(ROOT/'baseline/v18_weights.pt',map_location='cpu',weights_only=True);model=PeakNet();model.load_state_dict(ck['state_dict']);model.scales=ck['activation_scales'];model.qat=True
    out=a.out/f'{a.arm}_{a.seed}';out.mkdir(parents=True,exist_ok=True);opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    baseline=evaluate(model,dev,ss,cases);best=baseline;best_score=1.;best_epoch=0
    def save():torch.save(dict(state_dict=model.state_dict(),activation_scales=model.scales),out/'best.pt')
    save();history=[dict(epoch=0,train_loss=None,score=1.,eligible=True,**baseline)];print(a.arm,a.seed,'epoch 0',baseline,flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();total=0.;t0=time.monotonic()
        for _ in range(a.steps):
            batches=[]
            for pool,n in zip(pools,MIX[a.arm]):
                if n:
                    idx=rng.choice(len(pool[0]),n,replace=False);batches.append(tuple(v[idx] for v in pool))
            x,y,m=[torch.from_numpy(np.concatenate(v)) for v in zip(*batches)];x=x+torch.randn_like(x)*.015
            opt.zero_grad();b,e=loss_parts(model(x),y,m);loss=b+.5*e;loss.backward();opt.step();total+=loss.item()
        metrics=evaluate(model,dev,ss,cases);s=score(metrics,baseline);eligible=all(metrics[k]<=1.05*baseline[k] for k in KEYS[:4])
        if eligible and s<best_score:best_score=s;best_epoch=epoch;best=metrics;save()
        history.append(dict(epoch=epoch,train_loss=total/a.steps,score=s,eligible=eligible,**metrics));print(a.arm,a.seed,'epoch',epoch,'score',round(s,5),'eligible',eligible,'best',best_epoch,'S F1 synth',round(metrics['synthetic_S_f1'],4),'sec',round(time.monotonic()-t0,1),flush=True)
        with (out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True)['state_dict']);manifest=json.loads((ROOT/'baseline/peaknet_manifest.json').read_text());vector,_=parse_testvector(ROOT/'tools/peaknet_ppg_testvector.h')
    summary=dict(arm=a.arm,seed=a.seed,batch_mix=MIX[a.arm],epochs=a.epochs,steps=a.steps,best_epoch=best_epoch,baseline=baseline,best=best,best_score=best_score,checkpoint_sha256=hashlib.sha256((ROOT/'baseline/v18_weights.pt').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');export=out/'export';man=save_artifacts(SimpleNamespace(output=export,real_data_dir=None),model,model.scales,manifest['calibration'],summary,vector);man.update(source='frozen v18 continued QAT, PeakNet v19',status='experimental; requires exactness and independent validation');(export/'peaknet_manifest.json').write_text(json.dumps(man,indent=2)+'\n');print('DONE',out,flush=True)
if __name__=='__main__':main()
