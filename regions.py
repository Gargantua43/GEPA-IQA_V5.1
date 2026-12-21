"""Fixed, image-local pooling. No learned statistics and no label access."""
from common import *
import numpy as np, shutil
GRIDS={'grid4':(4,4),'grid8':(8,8),'grid12x16':(12,16)}
def pool(raw,mode):
    h,w=GRIDS[mode]
    x=raw[:,1:].reshape(2,h,48//h,w,64//w,768)
    return np.concatenate((raw[:,:1],x.mean((2,4)).reshape(2,h*w,768)),1)
def path(key):
    return HERE/'regions-v1'/(hashlib.sha256(key.encode()).hexdigest()+'.npy')
def read_grid(key,mode):
    n=1
    for k,(h,w) in GRIDS.items():
        if mode==k:
            x=np.load(path(key),allow_pickle=False)
            return np.concatenate((x[:,:1],x[:,n:n+h*w]),1).astype('f')
        n+=h*w
    raise KeyError(mode)
def write_grid(key,raw):
    raw=raw.astype('f2').astype('f')
    if raw.shape!=(2,3073,768) or not np.isfinite(raw).all():raise ValueError('bad tokens')
    x=np.concatenate([raw[:,:1]]+[pool(raw,k)[:,1:] for k in GRIDS],1)
    p=path(key);p.parent.mkdir(exist_ok=True)
    tmp=p.with_suffix('.tmp.npy')
    np.save(tmp,x.astype('f2'));tmp.replace(p)
def build(limit,minutes):
    import fcntl,datetime as dt
    from features import data,Features
    from zoneinfo import ZoneInfo
    lock=open(HERE/'.build.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    x,y,ids,n=data(False)
    source=Features(x,ids,dict(fake=False,features='online',device='cuda'))
    now=dt.datetime.now(ZoneInfo('Asia/Shanghai'))
    end=min(time.time()+60*min(minutes,300),now.replace(hour=19,minute=30,second=0,microsecond=0).timestamp())
    dest=HERE/'regions-v1'
    missing=[i for i,key in enumerate(ids) if not path(key).exists()]
    if not missing:return save(dest/'ready.json',dict(count=len(ids),ids=digest(ids.tolist())))
    import torch
    from PIL import Image
    from features import DATA
    from concurrent.futures import ThreadPoolExecutor
    def load(i):
        with Image.open(DATA/'1024x768'/ids[i]) as im:return np.array(im.convert('RGB'))
    if time.time()>=end or (HERE/'pause-cache').exists():return
    source.raw(missing[0])
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    with ThreadPoolExecutor(4) as pooler,torch.no_grad():
        for j in range(0,min(limit,len(missing)),8):
            if time.time()>=end or (HERE/'pause-cache').exists() or shutil.disk_usage(HERE).free<5*1024**3:break
            group=missing[j:min(j+8,limit)]
            imgs=torch.from_numpy(np.stack(list(pooler.map(load,group)))).cuda()
            t=((imgs.float()/255-mean)/std).permute(0,3,1,2)
            layers=source.net.get_intermediate_layers(t,n=[5,11],norm=True,return_class_token=True)
            raw=torch.stack([torch.cat([c[:,None],p],1) for p,c in reversed(layers)],1).half().float()
            grids=[raw[:,:,:1]]
            for h,w in GRIDS.values():
                grids.append(raw[:,:,1:].reshape(len(group),2,h,48//h,w,64//w,768).mean((3,5)).flatten(2,3))
            values=torch.cat(grids,2).half().cpu().numpy()
            if not np.isfinite(values).all():raise ValueError('bad tokens')
            dest.mkdir(exist_ok=True)
            for i,z in zip(group,values):
                p=path(ids[i]);tmp=p.with_suffix('.tmp.npy')
                np.save(tmp,z);tmp.replace(p)
            if j%200==0:
                err=np.max(abs(read_grid(ids[group[0]],'grid4')-pool(raw[0].cpu().numpy(),'grid4')))
                print(j+len(group),'new images, max grid4 rounding error',float(err),flush=True)
    left=sum(not path(k).exists() for k in ids)
    print('remaining',left)
    if not left:save(dest/'ready.json',dict(count=len(ids),ids=digest(ids.tolist())))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=10073)
    p.add_argument('--minutes',type=int,default=290)
    a=p.parse_args();build(a.limit,a.minutes)
