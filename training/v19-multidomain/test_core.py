import torch,numpy as np
from train import load,loss_parts,PeakNet,ROOT,MIX,match
torch.set_num_threads(2)
p,v,s,c=load();assert [len(a[0]) for a in p]==[1800,126,127];assert [len(a[0]) for a in v]==[600,35,18]
assert not p[2][2][:,1].any();assert (p[2][2][:,0].sum(1)<=25).all()
x,y,m=p[2];o=torch.zeros((2,2,256),requires_grad=True);b,e=loss_parts(o,torch.from_numpy(y[:2]),torch.from_numpy(m[:2]));(b+.5*e).backward();assert e.item()==0 and not o.grad[:,1].any() and not o.grad[torch.from_numpy(m[:2])==0].any()
assert all(sum(v)==32 for v in MIX.values());assert len(match([10,16],[5,12]))==2
ck=torch.load(ROOT/'baseline/v18_weights.pt',weights_only=True);model=PeakNet();model.load_state_dict(ck['state_dict']);model.scales=ck['activation_scales'];model.qat=True;assert model(torch.zeros(1,1,256)).shape==(1,2,256)
print('PASS: dataset counts, masks, zero D/ignored-position gradients, matching, original checkpoint, topology')
