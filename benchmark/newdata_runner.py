"""Train SARAF and its best MSE fusion (segment) on new chronological datasets.

Protocol: L=720, H in {96,192,336,720}, chronological 70/10/20 split,
three seeds. SARAF trains for ten fixed epochs. Segment starts from those
trained mappings, trains for at most ten epochs, and selects by validation MSE.
The test set is opened only after both checkpoint hashes are locked.
"""
import argparse, hashlib, json, random, sys, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

SARAF_SRC = Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0, str(SARAF_SRC))
import saraf_runtime as rt
from unified_mapping import UnifiedMapping
from utils.tools import adjust_learning_rate

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT/'data', ROOT/'runs'
LENGTH, HORIZONS, SEEDS = 720, (96,192,336,720), (0,42,2021)
DATASETS = json.loads((ROOT/'benchmark/expanded_datasets.json').read_text())
_compute_periods = rt.retrieval.RetrievalTool._compute_time_periods
def _periods(self, freq):
    if freq == '10min': return (144, 144*365)
    return _compute_periods(self, freq)
rt.retrieval.RetrievalTool._compute_time_periods = _periods

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def config(h,seed,channels,freq):
    c=rt.config('weather',h,seed)
    c.data='custom';c.features='M';c.target='OT';c.root_path=str(DATA);c.data_path=''
    c.model_id='newdata_720_{}'.format(h);c.seq_len=LENGTH;c.label_len=max(1,h//2);c.pred_len=h
    c.enc_in=c.dec_in=c.c_out=channels;c.freq=freq;c.timeenc=0;c.scale=True
    c.batch_size=32;c.train_epochs=10;c.num_workers=0;c.augmentation_ratio=0
    c.learning_rate=0.001;c.lradj='type1';c.topm=20;c.n_period=1;c.time_aware_weight=0.5
    c.gpu=0;c.use_gpu=True
    return c

class WindowData(Dataset):
    def __init__(self,values,mask,marks,raw,start,end,L,H,primary,mean,scale,phase):
        self.seq_len=L;self.pred_len=H;self.label_len=max(1,H//2);self.primary=primary
        self.mean=mean.astype(np.float32);self.scale=scale.astype(np.float32);self.phase=phase
        self.values=values[start:end];self.mask=mask[start:end];self.marks=marks[start:end];self.raw=raw[start:end]
        # Each partition includes exactly L rows of left context, so target starts
        # begin at local offset L in every phase.
        lo=L;hi=len(self.values)-H+1
        origins=np.arange(lo,hi,dtype=np.int64)
        if len(origins):
            hist_ok=np.array([self.mask[o-L:o].mean()>=.8 for o in origins])
            fut_ok=np.array([self.mask[o:o+H].mean()>=.8 for o in origins])
            origins=origins[hist_ok&fut_ok]
        self.origins=origins;self.possible=max(0,hi-lo);self.candidate_starts=origins-L
        if not len(origins):raise ValueError('{} has no valid horizon-{} windows'.format(phase,H))
    def __len__(self):return len(self.origins)
    def __getitem__(self,i):
        o=int(self.origins[i]);s=o-self.seq_len;r=o-self.label_len
        return i,self.values[s:o],self.values[r:o+self.pred_len],self.marks[s:o],self.marks[r:o+self.pred_len]
    def future_mask(self,indices):
        origins=self.origins[np.asarray(indices,dtype=np.int64).reshape(-1)]
        return torch.from_numpy(np.stack([self.mask[o:o+self.pred_len] for o in origins]).astype(np.float32))

def load_arrays(name):
    frame=pd.read_csv(DATA/(name+'.csv'));mf=pd.read_csv(DATA/(name+'_observed.csv'))
    date=pd.to_datetime(frame.date);cols=[c for c in frame.columns if c!='date']
    raw=frame[cols].to_numpy(np.float64);observed=mf[cols].to_numpy(bool);N=len(frame)
    ntrain=int(N*.70);nval=N-int(N*.20);count=observed[:ntrain].sum(0)
    mean=np.where(count>0,(raw[:ntrain]*observed[:ntrain]).sum(0)/np.maximum(count,1),0.)
    delta=np.where(observed[:ntrain],raw[:ntrain]-mean,0.)
    scale=np.sqrt((delta**2).sum(0)/np.maximum(count,1));scale=np.where(scale<1e-8,1.,scale)
    values=((raw-mean)/scale).astype(np.float32)
    marks=np.column_stack([date.dt.year,date.dt.month,date.dt.day,date.dt.dayofweek,date.dt.hour,date.dt.minute]).astype(np.float32)
    primary_name=DATASETS[name][0]
    meta={'rows':N,'columns':cols,'primary_target':primary_name,'target_index':cols.index(primary_name),
          'frequency':DATASETS[name][1],'split':[ntrain,nval,N],
          'missing_fraction':{c:float(1-observed[:,i].mean()) for i,c in enumerate(cols)},
          'scaler_fit':'observed train-prefix rows only','data_sha256':sha(DATA/(name+'.csv')),
          'mask_sha256':sha(DATA/(name+'_observed.csv'))}
    return raw,observed,values,marks,mean.astype(np.float32),scale.astype(np.float32),meta

def make_data(name,h):
    raw,mask,values,marks,mean,scale,meta=load_arrays(name);ntrain,nval,N=meta['split'];L=LENGTH;p=meta['target_index']
    train=WindowData(values,mask,marks,raw,0,ntrain,L,h,p,mean,scale,'train')
    val=WindowData(values,mask,marks,raw,ntrain-L,nval,L,h,p,mean,scale,'val')
    meta['windows']={'train':len(train),'valid':len(val)}
    meta['excluded_windows']={'train':train.possible-len(train),'valid':val.possible-len(val)}
    return train,val,meta,mean,scale

def loader(ds,shuffle=False,seed=0):
    return DataLoader(ds,batch_size=32,shuffle=shuffle,num_workers=0,drop_last=False,
                      generator=torch.Generator().manual_seed(seed),pin_memory=True)

def mask_overlapping_train_windows(self,sim,index,bsz,x):
    # Indexes address the filtered dataset/cache; map them back to real timeline starts.
    starts=self.train_candidate_starts.to(sim.device);query=starts[index.to(sim.device).long()]
    overlap=(starts[None,:] < (query[:,None]+self.seq_len+self.pred_len)) & \
            ((starts[None,:]+self.seq_len+self.pred_len) > query[:,None])
    return sim.masked_fill_(overlap.unsqueeze(0),float('-inf'))

def score(model,base,ds,mode,h,mean,scale):
    model.eval();se=ae=n=tnse=tnae=tn=0.;rse=rae=rn=0.;dev='cuda'
    with torch.no_grad():
        for ix,x,y,mark,_ in loader(ds):
            x=x.float().to(dev);y=y[:,-h:].float().to(dev)
            raw=base.retrieval_temporal_dict[mode][0,ix].to(dev);pred=model(x,raw)
            mask=ds.future_mask(ix.numpy()).to(dev);err=pred-y
            se+=(err.square()*mask).sum().item();ae+=(err.abs()*mask).sum().item();n+=mask.sum().item()
            tm=mask[:,:,ds.primary];te=err[:,:,ds.primary]
            tnse+=(te.square()*tm).sum().item();tnae+=(te.abs()*tm).sum().item();tn+=tm.sum().item()
            pp=pred[:,:,ds.primary].cpu().numpy()*scale[ds.primary]+mean[ds.primary]
            yy=y[:,:,ds.primary].cpu().numpy()*scale[ds.primary]+mean[ds.primary]
            diff=(pp-yy)[tm.cpu().numpy().astype(bool)];rse+=float((diff**2).sum());rae+=float(np.abs(diff).sum());rn+=len(diff)
    return {'mse':se/n,'mae':ae/n,'valid_elements':int(n),'target_normalized_mse':tnse/tn,
            'target_normalized_mae':tnae/tn,'target_raw_mse':rse/rn,'target_raw_mae':rae/rn,
            'target_elements':int(rn),'windows':len(ds)}

def train_epoch(model,base,ds,h,opt,seed,freeze_inherited=False):
    model.train();se=n=0.;inherited=model.inherited_parameters()
    for p in inherited:p.requires_grad_(not freeze_inherited)
    for ix,x,y,mark,_ in loader(ds,True,seed):
        x=x.float().cuda();y=y[:,-h:].float().cuda();mask=ds.future_mask(ix.numpy()).cuda()
        raw=base.retrieval_temporal_dict['train'][0,ix].cuda();pred=model(x,raw)
        loss=((pred-y).square()*mask).sum()/mask.sum().clamp_min(1.)
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite train loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        se+=loss.item()*mask.sum().item();n+=mask.sum().item()
    return se/n

def run(a):
    assert torch.__version__=='2.4.0+cu121',torch.__version__;assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.cuda.set_device(0);seed_all(a.seed)
    name=a.dataset;h=a.horizon;job='{}_h{}_s{}'.format(name,h,a.seed);out=OUT/job;out.mkdir(parents=True,exist_ok=True)
    if (out/'test_result.json').exists():raise RuntimeError('result exists; refusing overwrite')
    train,val,meta,mean,scale=make_data(name,h);cfg=config(h,a.seed,len(meta['columns']),meta['frequency']);cfg.data_path=name+'.csv'
    base=rt.SARAF(cfg).float().cuda();base.rt.prepare_dataset(train)
    base.rt.train_candidate_starts=torch.as_tensor(train.candidate_starts,dtype=torch.long)
    base.rt.masked_sim=types.MethodType(mask_overlapping_train_windows,base.rt)
    base.retrieval_temporal_dict={}
    for mode,ds in [('train',train),('valid',val)]:
        cache=base.rt.retrieve_all(ds,train=(mode=='train'),device=base.device).detach().cpu()
        if not torch.isfinite(cache).all():raise FloatingPointError('nonfinite retrieval')
        base.retrieval_temporal_dict[mode]=cache
    protocol={'job':job,'args':vars(a),'data':meta,'config':vars(cfg),'L':LENGTH,'H':h,'seed':a.seed,
        'runtime':{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name()},
        'source_sha256':{p.name:sha(p) for p in [Path(__file__),SARAF_SRC/'unified_mapping.py',SARAF_SRC/'saraf_runtime.py']}}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    # Original SARAF baseline, trained from scratch for ten fixed epochs.
    saraf=UnifiedMapping(base).cuda();opt=torch.optim.Adam(saraf.inherited_parameters(),lr=cfg.learning_rate)
    baseline_history=[]
    for ep in range(10):
        loss=train_epoch(saraf,base,train,h,opt,a.seed+ep);baseline_history.append(loss)
        adjust_learning_rate(opt,ep+1,cfg);print('BASE',job,ep+1,loss,flush=True)
    base.linear_x.load_state_dict(saraf.history_map.state_dict())
    base.retrieval_pred[0].load_state_dict(saraf.retrieval_map.state_dict())
    base.linear_pred_2.load_state_dict(saraf.decoder.state_dict())
    baseline_val=score(saraf,base,val,'valid',h,mean,scale);torch.save(saraf.state_dict(),out/'saraf.pt')
    # Best MSE fusion in the completed old final-test matrix: segment interaction.
    seed_all(a.seed+23);fused=UnifiedMapping(base,interaction=True).cuda()
    inherited=fused.inherited_parameters();new=fused.new_parameters()
    opt=torch.optim.Adam([{'params':new,'lr':1e-4},{'params':inherited,'lr':1e-5}],weight_decay=1e-5)
    best=score(fused,base,val,'valid',h,mean,scale);best_epoch=0
    torch.save(fused.state_dict(),out/'segment.pt');history=[]
    for ep in range(10):
        loss=train_epoch(fused,base,train,h,opt,a.seed+ep,freeze_inherited=ep<2)
        row=score(fused,base,val,'valid',h,mean,scale);history.append({'epoch':ep+1,'train_mse':loss,'validation':row})
        print('SEGMENT',job,ep+1,json.dumps(row),flush=True)
        if row['mse']<best['mse']:
            best=row;best_epoch=ep+1;torch.save(fused.state_dict(),out/'segment.pt')
    fused.load_state_dict(torch.load(out/'segment.pt',map_location='cuda',weights_only=True))
    checkpoints={'saraf':sha(out/'saraf.pt'),'segment':sha(out/'segment.pt')}
    (out/'checkpoint_lock.json').write_text(json.dumps(checkpoints,indent=2),encoding='utf-8')
    # Test data is first windowed after both checkpoint hashes have been locked.
    raw,mask,values,marks,_,_,_=load_arrays(name);ntrain,nval,N=meta['split']
    test=WindowData(values,mask,marks,raw,nval-LENGTH,N,LENGTH,h,meta['target_index'],mean,scale,'test')
    meta['windows']['test']=len(test);meta['excluded_windows']['test']=test.possible-len(test)
    base.retrieval_temporal_dict['test']=base.rt.retrieve_all(test,train=False,device=base.device).detach().cpu()
    if not torch.isfinite(base.retrieval_temporal_dict['test']).all():raise FloatingPointError('nonfinite test retrieval')
    del base.rt;torch.cuda.empty_cache()
    baseline_test=score(saraf,base,test,'test',h,mean,scale);segment_test=score(fused,base,test,'test',h,mean,scale)
    result={'dataset':name,'horizon':h,'seed':a.seed,'best_segment_epoch':best_epoch,'epochs':10,
        'baseline_validation':baseline_val,'segment_validation':best,'baseline_test':baseline_test,'segment_test':segment_test,
        'improvement':{k:100*(baseline_test[k]-segment_test[k])/baseline_test[k] for k in
            ['mse','mae','target_normalized_mse','target_normalized_mae','target_raw_mse','target_raw_mae']},
        'windows':meta['windows'],'excluded_windows':meta['excluded_windows'],'checkpoint_sha256':checkpoints,
        'protocol_sha256':sha(out/'protocol.json'),'complete':True}
    (out/'test_result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('DONE',json.dumps(result,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=sorted(DATASETS),required=True)
    p.add_argument('--horizon',choices=HORIZONS,type=int,required=True);p.add_argument('--seed',choices=SEEDS,type=int,required=True)
    a=p.parse_args();run(a)
if __name__=='__main__':main()
