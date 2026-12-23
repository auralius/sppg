import numpy as np
import torch
from train import load,ROOT
from filter_augment import load_bank,inspect,variants
from train_filter import batch
p,_,_,_=load();bank,ok=load_bank(ROOT/'filter_audit/bank.npz')
for d in range(3):assert np.isfinite(bank[d]).all() and ok[d].any()
# zero padding of source must remain intact before the inherited Gaussian augmentation
with np.load(ROOT/'data/train.npz') as z:
 for i,m in enumerate(z['valid']):assert not bank[2][i,:,0,int(m.sum()):].any()
# Rejected variants cannot replace training inputs; pairing preserves labels.
a,sa,_=batch(p,bank,ok,np.random.default_rng(1007),np.random.default_rng(9007),0.)
b,sb,_=batch(p,bank,ok,np.random.default_rng(1007),np.random.default_rng(9007),1.)
assert torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]);assert sa[:,2].sum()==0 and sb[:,2].sum()>0
assert (sb[:,1]==sb[:,2]+sb[:,3]).all()
x=np.exp(-.5*((np.arange(256)-120)/6)**2);assert inspect(x,x,[('S',120)])[0];assert not inspect(x,np.roll(x,6),[('S',120)])[0]
assert not inspect(x,np.zeros(256),[('D',120)])[0]
for _,y in variants(x):assert np.isfinite(y).all()
print('PASS: filtered variants, padding, paired sampling, unchanged masks/labels, rejection and audit')
