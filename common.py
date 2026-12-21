import json,os,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    if isinstance(obj,bytes): tmp.write_bytes(obj)
    else: tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def append(path,obj):
    with path.open('a') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
