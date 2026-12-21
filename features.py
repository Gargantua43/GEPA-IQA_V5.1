from common import *
from regions import GRIDS,read_grid
import csv,numpy as np,shutil
ROOT=HERE.parent
CACHE=ROOT/'DINOv3-IQA/output_block6_block12_concat/features'
DATA=ROOT/'Dataset/KonIQ-10k'
def data(fake):
    if fake:
        y=np.arange(360)%90+.5
        x=np.random.default_rng(7).normal(size=(360,3072)).astype('f')
        x[:,:50]+=y[:,None]/15
        return x,y, np.arange(len(y)).astype(str),270
    names=[];mos=[];xs=[]
    for part in ['train','val','test']:
        a=list(csv.DictReader((DATA/f'splits/koniq_{part}_split0.csv').open(encoding='utf-8-sig')))
        b=list(csv.DictReader((CACHE/f'{part}_rows.csv').open()))
        x=np.load(CACHE/f'{part}.npy',mmap_mode='r')
        if x.shape!=(len(a),3072) or len(a)!=len(b):raise ValueError('shape mismatch')
        for u,v in zip(a,b):
            if u['Image name']!=v['image_id'] or float(u['MOS'])!=float(v['mos']):raise ValueError('row mismatch')
            names.append(v['image_id']);mos.append(float(v['mos']))
        xs.append(x)
    if len(set(names))!=10073 or len(names)!=10073 or [len(x) for x in xs]!=[7051,1007,2015]:raise ValueError('split overlap')
    return np.concatenate(xs),np.array(mos),np.array(names),8058
class Features:
    def __init__(self,x,ids,cfg):
        self.x,self.ids,self.cfg=x,ids,cfg
        self.mode=cfg['features']
        self.cache=HERE/'tokens-v1'
        self.net=None
        self.loaded={}
        if self.mode in GRIDS and not cfg['fake']:
            info=read(HERE/'regions-v1/ready.json',{})
            if info.get('ids')!=digest(ids.tolist()):raise RuntimeError('region cache incomplete')
    def raw(self,i):
        if self.cfg['fake']:return np.repeat(self.x[i].reshape(2,2,768),2,axis=1)
        key=self.ids[i]
        if self.mode in GRIDS:
            if i not in self.loaded:self.loaded[i]=read_grid(key,self.mode).astype('f2')
            return self.loaded[i].astype('f')
        f=self.cache/(hashlib.sha256(key.encode()).hexdigest()+'.npy')
        use=self.mode=='token_cache'
        if use and f.exists():return np.load(f).astype('f')
        import torch,sys
        from PIL import Image
        if self.net is None:
            sys.path.insert(0,str(ROOT/'DINOv3-IQA'))
            from train_dinov3_iqa import build_frozen_backbone
            repo=ROOT/'DINOv3-main'
            self.net=build_frozen_backbone(repo,repo/'weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',self.cfg['device'])
        img=np.asarray(Image.open(DATA/'1024x768'/key).convert('RGB'),dtype='f')/255
        img=(img-[.485,.456,.406])/[.229,.224,.225]
        with torch.no_grad():
            t=torch.tensor(img,dtype=torch.float32,device=self.cfg['device']).permute(2,0,1)[None]
            layers=self.net.get_intermediate_layers(t,n=[5,11],norm=True,return_class_token=True)
            out=torch.stack([torch.cat([c[:,None],p],1)[0] for p,c in reversed(layers)]).cpu().numpy()
        if use:
            f.parent.mkdir(exist_ok=True)
            if not hasattr(self,'space'):self.space=sum(p.stat().st_size for p in self.cache.glob('*.npy'))
            if self.space+out.size*2<self.cfg['cache_gb']*1024**3 and shutil.disk_usage(HERE).free>4*1024**3:
                tmp=f.with_suffix('.tmp.npy');np.save(tmp,out.astype('f2'));tmp.replace(f);self.space+=f.stat().st_size
            out=out.astype('f2').astype('f')
        return out
    def batch(self,idx,mu,sd):
        if self.mode=='pooled_cache':return ((self.x[idx]-mu)/sd).astype('f').reshape(len(idx),2,2,768)
        if self.mode in GRIDS and not self.cfg['fake']:
            for i in idx:
                if i not in self.loaded:self.raw(i)
            return np.stack([self.loaded[i] for i in idx]).astype('f')
        return np.stack([self.raw(i) for i in idx])
