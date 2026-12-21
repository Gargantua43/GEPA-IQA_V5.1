from common import *
import subprocess,signal,tempfile
CODEX='/root/.local/opt/codex-0.172.0/bin/codex'
def quota():
    p=subprocess.Popen([CODEX,'app-server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    def request(id,method,params):
        p.stdin.write(json.dumps(dict(id=id,method=method,params=params))+'\n');p.stdin.flush()
        for line in p.stdout:
            r=json.loads(line)
            if r.get('id')==id:return r['result']
        raise RuntimeError('app-server closed')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError()))
    signal.alarm(25)
    try:
        request(1,'initialize',dict(clientInfo=dict(name='iqa',version='1.0')))
        p.stdin.write('{"method":"initialized"}\n')
        r=request(2,'account/rateLimits/read',{})
        buckets=r.get('rateLimitsByLimitId') or {'codex':r['rateLimits']}
        windows={}
        for b in buckets.values():
            for k in ('primary','secondary'):
                v=b.get(k)
                if v and v.get('windowDurationMins') in (300,10080):
                    key=str(v['windowDurationMins'])
                    if key not in windows or v['usedPercent']>=windows[key]['usedPercent']:windows[key]=v
        return windows
    finally:
        signal.alarm(0);p.kill();p.wait()
def protect(windows,a):
    for key,cap in [('300',a.max_5h_used_percent),('10080',a.max_weekly_used_percent)]:
        used=windows.get(key,{}).get('usedPercent')
        if type(used) not in (float,int) or not 0<=used<=100 or not 0<cap<=100:
            raise RuntimeError('quota unavailable '+key)
        print('五小时' if key=='300' else '周额度',f'剩余 {100-used:g}%  保留 {100-cap}%')
        if used>=cap:raise RuntimeError('quota threshold '+key)
def ask(root,a,prompt,category='proposal'):
    if (root/'unaccounted').exists():raise RuntimeError('check unaccounted Codex request')
    total=read(root/'usage.json',0)
    print('累计 tokens',total,'仅统计，无本地上限')
    windows=quota()
    append(root/'quota_history.jsonl',dict(at=time.time(),windows=windows))
    protect(windows,a)
    props={k:dict(type='string') for k in ['review','hypothesis','prediction','plan','code','parent','evidence']}
    props.update(kind=dict(type='string',enum=['model','diagnostic','confirm','pause']),features=dict(type='string',enum=['pooled_cache','online','token_cache','grid4','grid8','grid12x16']),batch=dict(type='integer'))
    props['targets']=dict(type='array',items=dict(type='object',properties=dict(metric=dict(type='string'),op=dict(type='string',enum=['le','ge']),threshold=dict(type='number')),required=['metric','op','threshold'],additionalProperties=False))
    props['reviewed_id']=dict(type='string')
    props['decision']=dict(type='string',enum=['change','refine','replicate','pause'])
    from direction import FIELDS
    props['direction']=dict(type='string',enum=['loss','fusion','scoring','sampling','optimizer','diagnostic','other'])
    props['direction_review']=dict(type='object',properties={k:dict(type='string') for k in FIELDS},required=FIELDS,additionalProperties=False)
    schema=dict(type='object',properties=props,required=list(props),additionalProperties=False)
    with tempfile.TemporaryDirectory() as tmp:
        save(Path(tmp)/'schema.json',schema)
        save(root/'unaccounted','Check usage before retry')
        env={k:v for k,v in os.environ.items() if k not in ['OPENAI_API_KEY','CODEX_API_KEY']}
        res=subprocess.run([CODEX,'exec','--ephemeral','--skip-git-repo-check','--sandbox','read-only','-c','forced_login_method="chatgpt"','-c',f'model_reasoning_effort="{a.codex_effort}"','--json','--model',a.codex_model,'--output-schema','schema.json','--output-last-message','reply','-'],cwd=tmp,env=env,input=prompt,text=True,stdout=subprocess.PIPE,timeout=300)
        events=[json.loads(l) for l in res.stdout.splitlines() if l.startswith('{')]
        usage=[e['usage'] for e in events if e.get('type')=='turn.completed']
        if not usage:raise RuntimeError('missing usage')
        save(root/'usage.json',total+sum(u['input_tokens']+u['output_tokens'] for u in usage))
        append(root/'usage_history.jsonl',dict(at=time.time(),category=category,usage=usage,total=read(root/'usage.json')))
        (root/'unaccounted').unlink()
        res.check_returncode()
        return read(Path(tmp)/'reply')
if __name__=='__main__':print(quota())
