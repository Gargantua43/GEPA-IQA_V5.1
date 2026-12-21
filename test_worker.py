from evaluate import *
import tempfile
code=Path('baseline.py').read_text().replace('512','32')
code+="""
import os
try:
    open('/etc/hostname')
except PermissionError: pass
else: raise ValueError('file access was allowed')
import socket
try:
    socket.socket()
except PermissionError: pass
else: raise ValueError('network access was allowed')
"""
cfg=dict(code=code,kind='model',trusted=False,device='cpu')
w=Worker(cfg,42)
x=np.ones((2,2,2,768),dtype='f')
def step(mode):
    w.send(dict(mode=mode,shape=x.shape,y=[5.,6.],mean=5.,std=1.))
    w.send(x.tobytes())
    return w.receive()
step('train')
a=step('check')
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'ck.pt'
    w.send(dict(mode='save'));p.write_bytes(w.receive(True))
    w.close()
    w=Worker(cfg,42,p)
    assert step('eval')==a
    w.close()
print('PASS denied file/network and checkpoint reload')
