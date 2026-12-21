from common import *
from recovery import screen
import tempfile,sys
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    job=dict(kind='model',features='pooled_cache',batch=16,id='case',code=Path('baseline.py').read_text())
    cfg=dict(job,root=str(root),trusted=False,fake=True,epochs=30,seeds=[42],device='cpu',deadline=time.time()+200,factor=1.25,limit=200)
    result=screen(root,root/'case',job,cfg,sys.executable,sys.exit)
    pair=result['deferred']['screen_only']
    assert pair['base']==pair['candidate'] and not (root/'history.json').exists()
    print('PASS paired screening',pair)
