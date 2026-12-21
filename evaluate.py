from common import *
from features import data,Features
import sys,subprocess,io,math,csv,resource
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

def metrics(y,p):
    e=p-y
    if not np.isfinite(p).all() or not np.ptp(p):raise ValueError('invalid prediction')
    def group(mask):
        a,b=y[mask],p[mask];d=b-a
        if not len(d):return {'n':0}
        return dict(n=len(a),bias=d.mean(),mae=abs(d).mean(),rmse=np.sqrt((d*d).mean()),
            over=np.maximum(d,0).mean(),maximum=abs(d).max(),cross10=int((b>=10).sum()),
            cross_rate=float((b>=10).mean()),coverage={str(k):int((abs(d)<=k).sum()) for k in [1,1.5,2,3]},
            srcc=float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a) and np.ptp(b) else None)
    bins={str(k):group((y>=k)&(y<k+10 if k<90 else y<=100)) for k in range(0,100,10)}
    slope,intercept=np.polyfit(y,p,1)
    return dict(**group(y>=0),plcc=np.corrcoef(y,p)[0,1],slope=slope,intercept=intercept,
        bins=bins,low=bins['0'],bands={str(k):group(y<k) for k in [20,30,40]})

def report(path,y,p,ids,ref=None):
    m=metrics(y,p)
    rows=[['image_id','mos','prediction','error','baseline','absolute_improvement']]
    for i,z in enumerate(p):
        rows.append([ids[i],y[i],z,z-y[i],ref[i] if ref is not None else '',abs(ref[i]-y[i])-abs(z-y[i]) if ref is not None else ''])
    for suffix,values in [('.csv',rows),('_low.csv',[rows[0]]+[r for r in rows[1:] if r[1]<10])]:
        with open(str(path)+suffix,'w') as f:csv.writer(f).writerows(values)
    if ref is not None:
        sel=y<10;d=(abs(ref-y)-abs(p-y))[sel]
        m['paired_low_mae_gain']=d.mean()
        m['ci95']=np.quantile(np.random.default_rng(42).choice(d,(4000,len(d))).mean(1),[.025,.975]).tolist()
        m['leave_one_out_gain']=((d.sum()-d)/(len(d)-1)).tolist()
    from charts import plot
    plot(path.with_suffix('.svg'),m)
    save(path.with_suffix('.json'),m)
    return m

class Worker:
    def __init__(self,cfg,seed,ck=None):
        self.p=subprocess.Popen([sys.executable,'-I',str(HERE/'worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
           cwd='/tmp',env={'CUDA_MODULE_LOADING':'EAGER','OMP_NUM_THREADS':'1','PYTHONFAULTHANDLER':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PATH':'/usr/bin:/bin','PYTHONDONTWRITEBYTECODE':'1'})
        self.send(dict(code=cfg['code'],device=cfg['device'] if cfg['kind']!='diagnostic' else 'cpu',seed=seed,kind=cfg['kind'],trusted=cfg['trusted'],restore=bool(ck)))
        if ck:self.send(ck.read_bytes())
        if cfg['kind']!='diagnostic':self.receive()
    def send(self,d):
        if not isinstance(d,bytes):d=json.dumps(d).encode()
        if self.p.poll() is not None: raise RuntimeError(self.p.returncode,self.p.stdout.read(500))
        try:self.p.stdin.write(len(d).to_bytes(8,'little')+d);self.p.stdin.flush()
        except BrokenPipeError:raise RuntimeError('worker exit',self.p.wait(),self.p.stdout.read(500))
    def receive(self,binary=False):
        n=int.from_bytes(self.p.stdout.read(8),'little')
        if not 0<n<=(256*1024**2 if binary else 1024**2):raise ValueError(('invalid worker reply',n,self.p.wait(timeout=3)))
        buf=self.p.stdout.read(n)
        if len(buf)!=n:raise EOFError("incomplete worker frame")
        if binary:return buf
        v=json.loads(buf)
        if isinstance(v,dict) and 'error' in v:raise ValueError(v)
        return v
    def close(self):
        self.p.kill();self.p.wait()

def main(folder):
    cfg=read(folder/'job.json')
    root=Path(cfg.get('root',folder.parent))
    x,y,ids,n=data(cfg['fake'])
    if cfg['device']=='cuda' and not Path('/dev/nvidia0').exists() and not list(Path('/dev').glob('nvidia[1-9]*')):
        raise RuntimeError('No GPU; use a GPU instance or --device cpu')
    source=Features(x,ids,cfg)
    splits=list(StratifiedKFold(3,shuffle=True,random_state=42).split(x[:n],y[:n]//10))
    def guard(eta=0):
        if (root/'pause').exists() or time.time()+eta>cfg['deadline']:
            save(folder/'deferred.json',dict(eta=eta,time=time.time()));sys.exit(75)
    if cfg['kind']=='diagnostic':
        if cfg['features']=='pooled_cache':
            # Probe the exact schema. A small slice may lack valid statistics.
            ix=np.concatenate([np.flatnonzero((y[:n]//10)==k)[:9] for k in range(10)])
            b=io.BytesIO()
            np.savez(b,x=x[ix],y=y[ix],oof=np.load(root/'base/42/oof.npy')[ix],folds=np.arange(len(ix))%3)
            probe=Worker(cfg,42)
            try:
                probe.send(b.getvalue());probe.receive()
            except ValueError as e:
                if 'boolean index did not match' in str(e) and '3072' in str(e):
                    raise ValueError('x[N,3072] requires np.split(x,4,axis=1) before row selection: '+str(e))
                print('小样本探测不确定，继续完整诊断',str(e)[:120])
            finally:probe.close()
        w=Worker(cfg,42)
        try:
            buf=io.BytesIO()
            extra={}
            if cfg['features'] in ('online','token_cache'):
                # One random low and one comparison image. Bound raw diagnostic payload.
                extra['indices']=np.array([np.flatnonzero(y[:n]<10)[0],np.flatnonzero(y[:n]>=10)[0]])
                extra['tokens']=np.stack([source.raw(i) for i in extra['indices']])
            np.savez(buf,x=x[:n],y=y[:n],oof=np.load(root/'base/42/oof.npy'),**extra,
                     folds=np.array([next(i for i,(_,v) in enumerate(splits) if j in v) for j in range(n)]))
            w.send(buf.getvalue());save(folder/'result.json',dict(diagnostic=w.receive()))
        finally:w.close()
        return
    results=[]
    bs=cfg['batch']
    epochs=cfg['epochs']
    pilot=cfg.get('pilot',False)
    if pilot:splits=splits[:1]
    for seed in cfg['seeds']:
        out=folder/str(seed);out.mkdir(exist_ok=True)
        oof=np.empty(n);test=[]
        for fold,(tr,va) in enumerate(splits):
            d=out/str(fold);d.mkdir(exist_ok=True)
            if not (d/'pred.npz').exists():
                guard()
                mu=x[tr].mean(0);sd=x[tr].std(0).clip(1e-6)
                mean=float(y[tr].mean());std=float(y[tr].std())
                np.savez(d/'norm.npz',mu=mu,sd=sd,mean=mean,std=std)
                ep=read(d/'epoch.json',0)
                ck=d/f'{ep}.pt' if ep else None
                setup=time.monotonic()
                w=Worker(cfg,seed,ck)
                startup=time.monotonic()-setup
                def step(ix,mode):
                    z=source.batch(ix,mu,sd)
                    cmd=dict(mode=mode,shape=z.shape,mean=mean,std=std)
                    if mode=='train':cmd['y']=y[ix].tolist()
                    w.send(cmd);w.send(z.tobytes())
                    pred=np.array(w.receive(),float)
                    if pred.shape!=(len(ix),) or not np.isfinite(pred).all():raise ValueError('bad output')
                    return pred*std+mean
                def predict(idx):
                    return np.concatenate([step(idx[j:j+bs],'eval') for j in range(0,len(idx),bs)])
                try:
                    if not ep:
                        if cfg['features'] in ('grid4','grid8','grid12x16') and not cfg['fake']:
                            # Fixed image-only inputs. Preload once, excluding disk warm-up from steady-state ETA.
                            for offset in range(0,len(y),128):
                                guard()
                                for i in range(offset,min(offset+128,len(y))):
                                    if i not in source.loaded:source.raw(i)
                        step(tr[:bs],'check')
                        t=time.monotonic()
                        steps=min(len(tr)//bs,8 if not cfg['fake'] else 2)
                        probe=np.random.default_rng(42).permutation(tr)
                        for j in range(steps):step(probe[j*bs:(j+1)*bs],'train')
                        sec=(time.monotonic()-t)/steps
                        w.send(dict(mode="reset"));w.receive()
                        key=digest([cfg['features'],cfg['device'],bs,cfg['fake'],cfg['trusted'],len(cfg['code'])//500])
                        hist=read(root/'timing.json',{})
                        rate=max(sec,hist.get(key,0)*.7)
                        estimate=cfg['factor']*(2*startup+rate*(epochs*math.ceil(len(tr)/bs)+math.ceil(len(y)/bs)))*(len(splits)-fold+3*(len(cfg['seeds'])-cfg['seeds'].index(seed)-1))
                        save(d/'estimate.json',dict(seconds=estimate,step=sec))
                        if estimate>cfg['limit'] and not cfg['fake']:
                            save(folder/'over_budget.json',dict(seconds=estimate));sys.exit(76)
                        guard(estimate)
                    for epoch in range(ep,epochs):
                        guard()
                        start=time.monotonic()
                        w.send(dict(mode='order',seed=seed+epoch));w.send(y[tr].astype('f').tobytes())
                        order=w.receive()
                        if order and (len(order)!=len(tr) or min(order)<0 or max(order)>=len(tr)):raise ValueError('bad sampler')
                        ix=tr[order] if order else np.random.default_rng(seed+epoch).permutation(tr)
                        for j in range(0,len(ix),bs):
                            if j%(bs*32)==0:guard()
                            step(ix[j:j+bs],'train')
                        w.send(dict(mode='save'))
                        save(d/f'{epoch+1}.pt',w.receive(True));save(d/'epoch.json',epoch+1)
                        if epoch:(d/f'{epoch}.pt').unlink(missing_ok=True)
                        elapsed=time.monotonic()-start
                        eta=elapsed*(epochs-epoch-1+len(y)/len(tr))+startup
                        save(d/'eta.json',dict(epoch=epoch+1,remaining=eta))
                        if not ep:
                            hist[key]=elapsed/math.ceil(len(ix)/bs);save(root/'timing.json',hist)
                        print(seed,fold,epoch+1,'eta fold',round(eta),flush=True)
                        guard(eta)
                    step(tr[:bs],'check')
                    train=predict(tr)
                    save(d/'train.json',metrics(y[tr],train))
                    # Inference process has no prior batches or labels.
                    w.close();w=Worker(cfg,seed,d/f'{epochs}.pt')
                    val=predict(va)
                    historical=[] if pilot else predict(np.arange(n,len(y)))
                    np.savez(d/'tmp.npz',val=val,test=historical)
                    (d/'tmp.npz').replace(d/'pred.npz')
                finally:w.close()
            with np.load(d/'pred.npz') as z:
                oof[va]=z['val'];test.append(z['test'])
            if pilot:
                save(folder/'result.json',dict(screen=metrics(y[va],oof[va]),epochs=epochs,fold=fold,seed=seed))
                return
            report(d/'historical',y[n:],test[-1],ids[n:])
        result={'seed':seed,'train':[read(out/str(i)/'train.json')['low'] for i in range(3)]}
        for label,p,sl in [('oof',oof,slice(0,n)),('historical',np.mean(test,0),slice(n,None))]:
            np.save(out/(label+'.npy'),p)
            ref=root/'base'/str(seed)/(label+'.npy')
            result[label]=report(out/label,y[sl],p,ids[sl],np.load(ref) if folder.name!='base' else None)
        results.append(result)
    save(folder/'result.json',results)
if __name__=='__main__':main(Path(sys.argv[1]))
