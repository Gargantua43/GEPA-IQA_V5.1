"""Engineering history and paired, low-cost screens outside formal rankings."""
from common import *
import subprocess,signal,sys
def engineering(root,job,message):
    kind='CODE_ERROR'
    advice='检查候选实现、张量维度和接口'
    if 'numpy.ma' in message or 'No module named' in message:
        kind='ENVIRONMENT_ERROR';advice='隔离前预加载允许模块，使用兼容操作'
    elif 'allocate' in message or 'out of memory' in message:
        kind='MEMORY_LIMIT';advice='分块计算，避免大距离矩阵及隐式 float64 副本'
    elif 'boolean index' in message:
        advice='x 是 [N,3072]，按 axis=1 切为四路'
    elif 'budget' in message or 'time cap' in message:
        kind='TIME_LIMIT';advice='检查空间缓存与匹配对照的预实验，不否定假设'
    append(root/'engineering.jsonl',dict(time=time.time(),id=job['id'],kind=kind,attempt=job.get('attempt',0),error=message[-500:],advice=advice))
    return kind
def defer(root,job,reason,**extra):
    p=root/'deferred_experiments.json'
    q=read(p,{})
    q[job['id']]=dict(reason=reason,plan=job.get('plan'),hypothesis=job.get('hypothesis'),features=job['features'],status='DEFERRED',**extra)
    save(p,q)
    return {'error':reason,'deferred':q[job['id']]}
def feedback(root):
    log=root/'engineering.jsonl'
    return json.dumps(dict(issues=[json.loads(x) for x in log.read_text().splitlines()[-6:]] if log.exists() else [],
        deferred=read(root/'deferred_experiments.json',{}),grid_ready=(HERE/'regions-v1/ready.json').exists()),ensure_ascii=False)
def screen(root,work,job,j,python,stop,epochs=3):
    """Compare same seed, split, batch and epochs. Do not touch historical test or GEPA ranking."""
    estimate=read(work/'over_budget.json',{})
    result=defer(root,job,'TIME_LIMIT',estimate=estimate)
    if job['kind']!='model' or len(j['seeds'])!=1:return result
    pair={}
    for role,code,mode in [('candidate',job['code'],job['features']),('base',(HERE/'baseline.py').read_text(),'pooled_cache')]:
        d=work/f'screen-{epochs}'/role
        d.mkdir(parents=True,exist_ok=True)
        config=dict(j,pilot=True,epochs=min(epochs,j['epochs']),features=mode,code=code,limit=min(j['limit'],max(0,j['deadline']-time.time())))
        save(d/'job.json',config)
        if not (d/'result.json').exists():
            with (d/'training.log').open('a') as f:
                p=subprocess.Popen([python,'-u','evaluate.py',str(d)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                try:rc=p.wait(timeout=max(1,j['deadline']-time.time()+5))
                except (KeyboardInterrupt,subprocess.TimeoutExpired):
                    os.killpg(p.pid,signal.SIGKILL);p.wait();rc=75
            if rc==75:stop('PAUSED_MANUAL' if (root/'pause').exists() else 'PAUSED_TIME')
            if rc:
                err='over budget' if rc==76 else (d/'training.log').read_text()[-500:]
                engineering(root,job,err)
                return defer(root,job,'TIME_LIMIT',estimate=estimate,screen_error=err)
        m=read(d/'result.json')['screen']
        pair[role]=dict(low_mae=m['low']['mae'],n=m['low']['n'],srcc=m['srcc'],plcc=m['plcc'])
    save(work/f'screen-{epochs}/pair.json',pair)
    if epochs==3 and j['epochs']>=10 and pair['candidate']['low_mae']<pair['base']['low_mae'] and pair['candidate']['srcc']>=pair['base']['srcc']-.01:
        start=max(0,j['deadline']-time.time())
        first=read(work/'screen-3/candidate/42/0/estimate.json',{}).get('seconds',j['limit'])
        if first*4<start:
            return screen(root,work,job,j,python,stop,10)
    return defer(root,job,'TIME_LIMIT',estimate=estimate,screen_only=pair,fold=0,epochs=config['epochs'])
def queue_job(root,rows):
    done={r.get('recovery_key') for r in rows}
    q=read(root/'recovery_queue.json',[])
    for item in q:
        if item['key'] in done:continue
        parent=item['parent']
        job=read(root/parent/'proposal.json')
        job.update(id=f'trial-{len(rows):03}',recovery_key=item['key'],parent=parent,reviewed_id=rows[-1]['id'],
                   review='执行迁移时登记的本地研究任务',attempt=0,decision='replicate',plan=item['plan'])
        if item['key']=='grid003':
            if not (HERE/'regions-v1/ready.json').exists():return 'WAIT_GRID'
            job.update(features='grid4',batch=64,direction='fusion')
        else:
            job.update(kind='confirm',direction='other',code='',hypothesis='在第二个种子复验相对基线的低分改善',prediction='检查两个种子上是否均改善')
        return job
