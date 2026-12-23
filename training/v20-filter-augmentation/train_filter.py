"""Matched-seed filter augmentation study, continuing the deployed v19 B1009."""
import argparse,csv,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from train import ROOT,PeakNet,load,loss_parts,evaluate,score,KEYS,save_artifacts,parse_testvector
from filter_augment import DOMAINS,SPECS,load_bank
FRACTIONS={'a':0.,'b':.10,'c':.25,'d':.50}
MIX=(18,6,8)

def batch(pools,bank,ok,rng,aug_rng,p):
    parts=[]; stats=np.zeros((3,4),np.int64);fcounts=np.zeros((3,len(SPECS)),np.int64)
    for d,(pool,n) in enumerate(zip(pools,MIX)):
        idx=rng.choice(len(pool[0]),n,replace=False)
        x,y,m=(v[idx].copy() for v in pool)
        # Always draw random choices for each slot, even in A. Separate stream
        # from index sampling so paired arms see the same original windows.
        u=aug_rng.random(n); v=aug_rng.random(n)
        for j,i in enumerate(idx):
            stats[d,0]+=1
            if u[j]>=p:continue
            stats[d,1]+=1
            choices=np.flatnonzero(ok[d][i]);
            if len(choices)==0:stats[d,3]+=1;continue
            k=choices[min(int(v[j]*len(choices)),len(choices)-1)];x[j]=bank[d][i,k];stats[d,2]+=1;fcounts[d,k]+=1
        parts.append((x,y,m))
    return [torch.from_numpy(np.concatenate(v)) for v in zip(*parts)],stats,fcounts

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=FRACTIONS,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--steps',type=int,default=48);p.add_argument('--threads',type=int,default=2);p.add_argument('--out',type=Path,default=ROOT/'runs_v20');a=p.parse_args()
    assert min(a.epochs,a.steps,a.threads)>0
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);aug_rng=np.random.default_rng(a.seed+700001)
    pools,dev,ss,cases=load();bank,ok=load_bank(ROOT/'filter_audit/bank.npz')
    for d in range(3):assert bank[d].shape==(len(pools[d][0]),len(SPECS),1,256) and ok[d].shape==bank[d].shape[:2]
    ck=torch.load(ROOT/'start_v19/best.pt',map_location='cpu',weights_only=True);model=PeakNet();model.load_state_dict(ck['state_dict']);model.scales=ck['activation_scales'];model.qat=True
    # All arms/seed pairs begin at same checkpoint, not optimizer continuation.
    base=evaluate(model,dev,ss,cases);v18=json.loads((ROOT/'start_v19/summary.json').read_text())['baseline'];
    expected=json.loads((ROOT/'start_v19/summary.json').read_text())['best'];assert all(abs(base[k]-expected[k])<.01 for k in KEYS), 'baseline validation differs unexpectedly'
    out=a.out/f'{a.arm}_{a.seed}';out.mkdir(parents=True,exist_ok=True);opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    best=base;best_score=1.;best_epoch=0;total_stats=np.zeros((3,4),np.int64);total_f=np.zeros((3,len(SPECS)),np.int64)
    def save():torch.save(dict(state_dict=model.state_dict(),activation_scales=model.scales),out/'best.pt')
    save();history=[dict(epoch=0,train_loss=None,score=1.,eligible=True,requested=0,applied=0,raw_fallback=0,filtered_fraction=0.,**base)]
    print(a.arm,a.seed,'epoch 0',base,flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();total=0.;stats=np.zeros((3,4),np.int64);fc=np.zeros((3,len(SPECS)),np.int64);t0=time.monotonic()
        for _ in range(a.steps):
            (x,y,m),st,f=batch(pools,bank,ok,rng,aug_rng,FRACTIONS[a.arm]);stats+=st;fc+=f
            x=x+torch.randn_like(x)*.015 # identical old Gaussian noise across matched arms
            opt.zero_grad();b,e=loss_parts(model(x),y,m);loss=b+.5*e;loss.backward();opt.step();total+=loss.item()
        total_stats+=stats;total_f+=fc;metrics=evaluate(model,dev,ss,cases);s=score(metrics,base)
        # Relative retention for both reference checkpoints, on original domains.
        eligible=all(metrics[k]<=1.05*min(base[k],v18[k]) for k in KEYS[:4])
        if eligible and s<best_score:best_score=s;best_epoch=epoch;best=metrics;save()
        row=dict(epoch=epoch,train_loss=total/a.steps,score=s,eligible=eligible,requested=int(stats[:,1].sum()),applied=int(stats[:,2].sum()),raw_fallback=int(stats[:,3].sum()),filtered_fraction=float(stats[:,2].sum()/stats[:,0].sum()),**metrics);history.append(row)
        print(a.arm,a.seed,'epoch',epoch,'score',round(s,5),'eligible',eligible,'best',best_epoch,'filter frac',round(row['filtered_fraction'],4),'sec',round(time.monotonic()-t0,1),flush=True)
        with (out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True)['state_dict']);manifest=json.loads((ROOT/'baseline/peaknet_manifest.json').read_text());vector,_=parse_testvector(ROOT/'tools/peaknet_ppg_testvector.h')
    exposure={d:dict(zip(('draws','requested','applied','raw_fallback'),map(int,total_stats[i])))|{'by_filter':dict(zip([s[0] for s in SPECS],map(int,total_f[i])))} for i,d in enumerate(DOMAINS)}
    summary=dict(arm=a.arm,seed=a.seed,batch_mix=MIX,filter_probability=FRACTIONS[a.arm],actual_filter_fraction=float(total_stats[:,2].sum()/total_stats[:,0].sum()),exposure=exposure,epochs=a.epochs,steps=a.steps,best_epoch=best_epoch,baseline=base,v18=v18,best=best,best_score=best_score,checkpoint_sha256=hashlib.sha256((ROOT/'start_v19/best.pt').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');export=out/'export';man=save_artifacts(SimpleNamespace(output=export,real_data_dir=None),model,model.scales,manifest['calibration'],summary,vector);man.update(source='v19 B1009 continued QAT, PeakNet v20 filter augmentation',status='experimental; requires exactness and independent validation');(export/'peaknet_manifest.json').write_text(json.dumps(man,indent=2)+'\n');print('DONE',out,flush=True)
if __name__=='__main__':main()
