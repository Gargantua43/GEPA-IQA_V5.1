"""Isolated numerical worker. No filesystem after bootstrap. Parent supplies batches."""
import os,sys,ctypes as C,resource,json,io,struct,traceback
import torch,numpy as np
import numpy.ma,numpy.linalg,numpy.random
def warmup():
    x=np.eye(3)
    np.unique(x);np.percentile(x,50);np.histogram(x);np.corrcoef(x)
    np.linalg.solve(x,x);np.linalg.svd(x);np.linalg.norm(x)

from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
def jail(device):
    lib=C.CDLL('libseccomp.so.2',use_errno=True)
    ptr=C.c_void_p
    lib.seccomp_init.restype=ptr
    lib.seccomp_syscall_resolve_name.restype=C.c_int
    ctx=ptr(lib.seccomp_init(0x50001))
    if not ctx:raise RuntimeError('seccomp')
    def check(r):
        if r: raise RuntimeError('seccomp error '+str(r))
    check(lib.seccomp_attr_set(ctx,4,1)) # TSYNC
    for name in 'poll ppoll select pselect6 epoll_wait epoll_pwait read write close fstat lseek brk mmap mprotect munmap mremap madvise futex clock_gettime clock_nanosleep nanosleep sched_yield getpid gettid getrandom rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group sched_getaffinity gettimeofday time restart_syscall'.split():
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr>=0:check(lib.seccomp_rule_add(ctx,0x7fff0000,nr,0))
    if device=='cuda':
        # Only GPU driver descriptors opened during trusted initialization.
        class Cmp(C.Structure):
            _fields_=[('arg',C.c_uint),('op',C.c_uint),('a',C.c_uint64),('b',C.c_uint64)]
        nr=lib.seccomp_syscall_resolve_name(b'ioctl')
        for fd in os.listdir('/proc/self/fd'):
            try:target=os.readlink('/proc/self/fd/'+fd)
            except FileNotFoundError:continue
            if target.startswith('/dev/nvidia'):
                check(lib.seccomp_rule_add_array(ctx,0x7fff0000,nr,1,C.byref(Cmp(0,4,int(fd),0))))
    if os.getuid()==0:
        os.setgroups([]);os.setgid(65534);os.setuid(65534)
    if os.getuid()==0:raise RuntimeError('uid')
    limit=int(open('/proc/self/statm').read().split()[0])*4096+8192*1024**2
    resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    check(lib.seccomp_load(ctx))
def take():
    size=int.from_bytes(sys.stdin.buffer.read(8),'little')
    if not size:raise RuntimeError('zero frame')
    return sys.stdin.buffer.read(size)
def send(data):
    if not isinstance(data,bytes):data=json.dumps(data,allow_nan=False).encode()
    sys.stdout.buffer.write(len(data).to_bytes(8,'little')+data);sys.stdout.buffer.flush()
class Adam:
    def __init__(self,params):
        self.params=list(params)
        self.state=dict(step=0,m=[torch.zeros_like(p) for p in self.params],v=[torch.zeros_like(p) for p in self.params])
    def zero_grad(self):
        for p in self.params:p.grad=None
    @torch.no_grad()
    def step(self):
        self.state['step']+=1
        i=self.state['step']
        for p,m,v in zip(self.params,self.state['m'],self.state['v']):
            if p.grad is None:continue
            m.lerp_(p.grad,.1);v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            p.mul_(1-.0003*.0001).addcdiv_(m,(v.sqrt()/(1-.999**i)**.5).add_(1e-8),value=-.0003/(1-.9**i))
    def state_dict(self):return self.state
    def load_state_dict(self,x):self.state=x
def _dummy():
    b=io.BytesIO();np.savez(b,x=np.ones(1));return b.getvalue()
def main():
    cfg=json.loads(take())
    device=cfg['device']
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    # Warm up lazy torch imports before closing filesystem.
    t=nn.Linear(2,1).to(device)
    o=Adam(t.parameters())
    torch.autograd.grad(t(torch.ones(2,2,device=device)).sum(),t.weight)
    torch.autograd.set_multithreading_enabled(False)
    t(torch.ones(2,2,device=device)).sum().backward();o.step()
    torch.save({},io.BytesIO())
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    import encodings.cp437
    np.load(io.BytesIO(_dummy())).close()
    if device=='cuda':
        # Initialize CUDA transfer paths and reserve a reusable arena before dropping privileges.
        host=torch.empty(12*1024*1024,pin_memory=True)
        sample=torch.ones(64,3072).cuda()
        probe=nn.Linear(3072,512).cuda()
        probe(sample).square().mean().backward()
        probe.weight.grad.cpu()
        arena=torch.empty(128*1024*1024,device=device)
        small=[torch.empty(250000,device=device) for _ in range(48)]
        medium=[torch.empty(1600000,device=device) for _ in range(16)]
        del small,medium
        del arena,probe,sample
        torch.cuda.synchronize()
        torch.manual_seed(cfg['seed'])
    warmup()
    jail(device)
    g=dict(torch=torch,nn=nn,F=F,np=np)
    exec(compile(cfg['code'],'candidate','exec'),g)
    if cfg['kind']=='diagnostic':
        arrays=np.load(io.BytesIO(take()),allow_pickle=False)
        data=dict(arrays)
        n=data['y'].size
        if data['x'].shape!=(n,3072) or any(data[k].shape!=(n,) for k in ('y','folds','oof')):
            raise ValueError('Expected x[N,3072], y/oof/folds[N]')
        send(g['diagnose'](**data));return
    model=g['Model']().to(device)
    opt=g.get('optimizer',lambda params:Adam(params))(model.parameters())
    if cfg['restore']:
        ck=torch.load(io.BytesIO(take()),map_location=device,weights_only=True)
        model.load_state_dict(ck['head']);opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        ns=ck['numpy']
        np.random.set_state((ns[0],np.array(ns[1],dtype='uint32'),*ns[2:]))
        if device.startswith('cuda'):torch.cuda.set_rng_state(ck['gpu'].cpu())
    send({'params':sum(p.numel() for p in model.parameters())})
    while True:
        cmd=json.loads(take())

        mode=cmd['mode']
        if mode=='reset':
            torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
            model=g['Model']().to(device)
            opt=g.get('optimizer',lambda params:Adam(params))(model.parameters())
            send(True);continue
        if mode=='save':
            f=io.BytesIO()
            ns=np.random.get_state()
            torch.save(dict(numpy=(ns[0],ns[1].tolist(),*ns[2:]),head=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                       gpu=torch.cuda.get_rng_state() if device.startswith('cuda') else None),f)
            send(f.getvalue());continue
        if mode=='order':
            y=np.frombuffer(take(),dtype='float32').copy()
            send(list(map(int,g['sample'](y,cmd['seed']))) if 'sample' in g else []);continue
        arr=torch.from_numpy(np.frombuffer(take(),dtype='float32').reshape(cmd['shape']).copy())
        if device=='cuda':
            buf=host[:arr.numel()].view_as(arr)
            buf.copy_(arr)
            x=buf.cuda()
        else:x=arr
        train=mode=='train'
        model.train(train)
        with torch.set_grad_enabled(train or mode=='check'):
            if mode=='check':x.requires_grad_()
            pred=model(x[:,1,0],x[:,1,1:],x[:,0,0],x[:,0,1:]).reshape(-1)
            if len(pred)!=len(x) or not torch.isfinite(pred).all():raise ValueError('Invalid model output')
            if train:
                mos=torch.tensor(cmd['y'])
                if device=='cuda':mos=host[:len(mos)].copy_(mos).cuda()
                target=(mos-cmd['mean'])/cmd['std']
                loss=g.get('loss',lambda p,t,y:F.mse_loss(p,t))(pred,target,mos)
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1e4,error_if_nonfinite=True);opt.step()
            if mode=='check':
                grads=torch.autograd.grad(pred.sum(),x)[0]
                if not all(grads[:,i].abs().sum()>0 for i in [0,1]):raise ValueError('both B6/B12 must contribute')
        send(pred.detach().cpu().tolist())
if __name__=='__main__':
    try:main()
    except Exception as e:
        send(dict(error=str(e)[:500],where=[(f.filename,f.lineno) for f in traceback.extract_tb(e.__traceback__)[-4:]]))
