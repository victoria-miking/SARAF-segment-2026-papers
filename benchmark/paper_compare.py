"""Same-window benchmark adapter for released 2026 VPNet and MixLinear code."""
import argparse, hashlib, importlib.util, json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT=Path(__file__).resolve().parents[1]
PAPERS=ROOT/'external'
OUT=ROOT/'paper_runs'
L=720; HORIZONS=(96,192,336,720); SEEDS=(0,)
DATASETS=json.loads((ROOT/'benchmark/expanded_datasets.json').read_text())

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
class Windows(Dataset):
    def __init__(self,values,mask,raw,start,end,h):
        self.values=values;self.mask=mask;self.raw=raw;self.h=h
        origins=np.arange(start+L,end-h+1)
        hist=np.array([mask[o-L:o].mean()>=.8 for o in origins])
        fut=np.array([mask[o:o+h].mean()>=.8 for o in origins])
        self.origins=origins[hist&fut]
        if not len(self.origins):raise ValueError('no valid windows')
    def __len__(self):return len(self.origins)
    def __getitem__(self,i):
        o=self.origins[i]
        return i,self.values[o-L:o],self.values[o:o+self.h]
    def batch_mask(self,idx):return torch.as_tensor(np.stack([self.mask[self.origins[i]:self.origins[i]+self.h] for i in idx]))
def data(name,h):
    x=pd.read_csv(ROOT/'data'/f'{name}.csv');m=pd.read_csv(ROOT/'data'/f'{name}_observed.csv')
    cols=[c for c in x.columns if c!='date'];raw=x[cols].to_numpy(np.float64);mask=m[cols].to_numpy(bool);n=len(x);a=int(n*.7);b=n-int(n*.2)
    count=mask[:a].sum(0);mean=(raw[:a]*mask[:a]).sum(0)/np.maximum(count,1)
    z=np.where(mask[:a],raw[:a]-mean,0);scale=np.sqrt((z*z).sum(0)/np.maximum(count,1));scale=np.where(scale<1e-8,1,scale)
    values=((raw-mean)/scale).astype('float32')
    return [Windows(values,mask,raw,0,a,h),Windows(values,mask,raw,a-L,b,h),Windows(values,mask,raw,b-L,n,h)],mean,scale,cols
def make_model(paper,h,c,lpf=1):
    if paper=='VPNet':
        p=PAPERS/'VPNet/models/VPNet.py';spec=importlib.util.spec_from_file_location('vpnet_model',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        cfg=SimpleNamespace(seq_len=L,pred_len=h,enc_in=c,slice_len=8,middle_len=512,hidden_len=96,slice_stride=1,encoder_dropout=.1,var_tcn_blocks=2,kernel_vars=7,kernel_patches=3,var_ff_ratio=4,var_dropout=.1,use_revin=False,d_ff=256)
        return mod.Model(cfg).cuda(),{'lr':1e-4,'batch':32,'epochs':10,'slice_len':8,'middle_len':512,'hidden_len':96}
    base=PAPERS/'MixLinear';sys.path.insert(0,str(base));p=base/'models/MixLinear.py'
    spec=importlib.util.spec_from_file_location('mixlinear_model',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    cfg=SimpleNamespace(seq_len=L,pred_len=h,enc_in=c,period_len=24,lpf=lpf,alpha=.95)
    return mod.Model(cfg).cuda(),{'lr':.03,'batch':256,'epochs':10,'period_len':24,'alpha':.95,'lpf':lpf}
def predict(model,paper,x):
    out=model(x)
    return out[0] if paper=='VPNet' else out
def evaluate(model,paper,ds,mean,scale,target):
    model.eval();se=ae=n=rtse=rta=rn=0.
    with torch.no_grad():
        for ix,x,y in DataLoader(ds,batch_size=128,shuffle=False,num_workers=0):
            x=x.cuda();y=y.cuda();mask=ds.batch_mask(ix.numpy()).cuda();pred=predict(model,paper,x);err=pred-y
            se+=(err.square()*mask).sum().item();ae+=(err.abs()*mask).sum().item();n+=mask.sum().item()
            orig=np.stack([ds.raw[ds.origins[i]:ds.origins[i]+ds.h] for i in ix.numpy()]).astype('float32')
            yp=pred.cpu().numpy()*scale+mean;diff=yp[:,:,target]-orig[:,:,target]
            tm=mask[:,:,target].cpu().numpy().astype(bool);rtse+=(diff[tm]**2).sum();rta+=np.abs(diff[tm]).sum();rn+=tm.sum()
    return {'mse':se/n,'mae':ae/n,'target_raw_mse':rtse/rn,'target_raw_mae':rta/rn,'valid_elements':int(n),'target_elements':int(rn),'windows':len(ds)}
def run(paper,name,h,seed,lpf=1):
    seed_all(seed);job=f'{paper}_{name}_h{h}_s{seed}'+(f'_lpf{lpf}' if paper=='MixLinear' else '')
    out=OUT/job;out.mkdir(parents=True,exist_ok=True)
    sets,mean,scale,cols=data(name,h);train,val,test=sets;target=cols.index(DATASETS[name][0]);model,hp=make_model(paper,h,len(cols),lpf)
    dl=DataLoader(train,batch_size=hp['batch'],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed));opt=torch.optim.Adam(model.parameters(),lr=hp['lr'])
    best=float('inf');best_ep=0;history=[];best_path=out/'best.pt'
    for ep in range(hp['epochs']):
        model.train();ls=[]
        for ix,x,y in dl:
            x=x.cuda();y=y.cuda();m=train.batch_mask(ix.numpy()).cuda();err=predict(model,paper,x)-y
            loss=(err.square()*m).sum()/m.sum().clamp_min(1);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ls.append(loss.item())
        valr=evaluate(model,paper,val,mean,scale,target);history.append({'epoch':ep+1,'train_mse':float(np.mean(ls)),'validation':valr})
        if valr['mse']<best:best=valr['mse'];best_ep=ep+1;torch.save(model.state_dict(),best_path)
        print('EPOCH',job,ep+1,round(valr['mse'],7),flush=True)
    model.load_state_dict(torch.load(best_path,map_location='cuda',weights_only=True));digest=sha(best_path)
    commits={'VPNet':'1bca622e599c9ae8d7bf1c1cd10e471aa95ba9d0','MixLinear':'42dbb98a5bbe64c13bc75b3cc07a9dc4acf20106'}
    lock={'checkpoint_sha256':digest,'source_commit':commits[paper],'hp':hp,'best_epoch':best_ep}
    (out/'lock.json').write_text(json.dumps(lock,indent=2))
    result=evaluate(model,paper,test,mean,scale,target);result.update({'paper':paper,'dataset':name,'horizon':h,'seed':seed,'best_epoch':best_ep,'lpf':lpf,'complete':True,'checkpoint_sha256':digest,'validation_history':history})
    (out/'test_result.json').write_text(json.dumps(result,indent=2));print('DONE',job,json.dumps(result),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--paper',choices=['VPNet','MixLinear'],required=True);p.add_argument('--dataset',choices=sorted(DATASETS),required=True);p.add_argument('--horizon',type=int,choices=HORIZONS,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--lpf',type=int,default=1);a=p.parse_args();run(a.paper,a.dataset,a.horizon,a.seed,a.lpf)
if __name__=='__main__':main()
