from common import *
from memory import update,compact,front
from quota import ask
from verdict import judge
import direction,recovery
import argparse,subprocess,fcntl,sys,datetime as dt,signal,shutil
from zoneinfo import ZoneInfo
from gepa.optimize_anything import optimize_anything,EngineConfig,ReflectionConfig,GEPAConfig
PYTHON='/root/miniconda3/envs/dinov3/bin/python'
def args():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['baseline','mock','local','autonomous','real-demo'],default='baseline')
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    for name,default in dict(epochs=30,max_proposals=3,max_metric_calls=60,shutdown_buffer_minutes=30,max_5h_used_percent=80,max_weekly_used_percent=85,cache_gb=8,max_repairs=3).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    for name,default in dict(session_hours=12.,runtime_safety_factor=1.25,max_experiment_hours=5.).items():
        p.add_argument('--'+name.replace('_','-'),type=float,default=default)
    for flag in ['pause','pause-at-checkpoint','pause-after-experiment','resume-after-review']:
        p.add_argument('--'+flag,action='store_true')
    p.add_argument('--timezone',default='Asia/Shanghai')
    p.add_argument('--shutdown-at')
    p.add_argument('--codex-effort',choices=['low','medium','high'],default='low')
    p.add_argument('--codex-model',default='gpt-6.2-sol')
    p.add_argument('--resume',choices=['auto'],default='auto')
    return p.parse_args()
a=args()
root=a.run_dir.resolve();root.mkdir(parents=True,exist_ok=True)
os.chdir(HERE)
if a.pause or a.pause_at_checkpoint or a.pause_after_experiment:
    save(root/('after' if a.pause_after_experiment else 'pause'),'1');sys.exit()
lock=open(root/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
from archive import register
snapshot=register(root,a.timezone)
demo=a.mode=='real-demo'
if demo:
    a.max_proposals=1
    a.max_repairs=0
fake=a.mode=='mock'
if fake:a.epochs=1
assert a.epochs>0 and a.runtime_safety_factor>=1 and 0<a.max_experiment_hours<=5 and a.session_hours>0
end=time.time()+3600*a.session_hours
if a.shutdown_at:
    now=dt.datetime.now(ZoneInfo(a.timezone))
    h,m=map(int,a.shutdown_at.split(':'))
    end=min(end,now.replace(hour=h,minute=m,second=0,microsecond=0).timestamp())
end-=60*a.shutdown_buffer_minutes
if a.device=='cuda' and not list(Path('/dev').glob('nvidia[0-9]*')):sys.exit('GPU unavailable')
if a.mode=='autonomous' and a.device=='cuda' and not (root/'base/result.json').exists():
    sys.exit('Run --mode baseline on this GPU first')
cfg=dict(demo=demo,epochs=a.epochs,fake=fake,device=a.device,version=digest([p.read_text() for p in sorted(HERE.glob('*.py'))]))
if not fake:
    cache=HERE.parent/'DINOv3-IQA/output_block6_block12_concat/features'
    sources=list(cache.glob('*_rows.csv'))+list((HERE.parent/'Dataset/KonIQ-10k/splits').glob('*split0.csv'))+[cache/'manifest.json']
    cfg['data']=digest([(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(sources)]+[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(cache.glob('*.npy'))])
if read(root/'protocol.json',cfg)!=cfg:sys.exit('Protocol mismatch, choose another directory')
save(root/'protocol.json',cfg)
rows=read(root/'history.json',[])
pending=root/'pending.json'
def stop(status):
    update(root,rows,status);raise SystemExit(0)
for flag in ('pause','after'):(root/flag).unlink(missing_ok=True)
if a.resume_after_review:(root/'review').unlink(missing_ok=True)
if (root/'review').exists():stop('REVIEW_REQUIRED')
def check():
    if time.time()>=end:stop('PAUSED_TIME')
    if (root/'pause').exists():stop('PAUSED_MANUAL')
    if shutil.disk_usage(root).free<2*1024**3:stop('PAUSED_DISK')
def request(extra,category='proposal'):
    if a.mode=='local':stop('LOCAL_REPAIR_REQUIRED')
    extra+='\n工程经验及延期任务（筛选不能用于正式排名）'+recovery.feedback(root)
    check()
    if time.time()+340>end:stop('PAUSED_TIME')
    try:return ask(root,a,extra,category)
    except Exception as e:
        print('Codex request stopped:',e);stop('PAUSED_QUOTA_OR_REQUEST')
def perform(job):
    check()
    folder=root/job['id'];folder.mkdir(exist_ok=True)
    if job['kind']=='pause':
        save(root/'review','1');return {'reason':job['plan']}
    if job['kind']=='confirm':
        old=read(root/job['parent']/'proposal.json') if job['parent'] in [r['id'] for r in rows if r['kind']=='model' and isinstance(r['result'],list)] else None
        if not old:return {'error':'unknown candidate'}
        if job['parent']!='base' and not (root/'base/123/oof.npy').exists():
            control=perform(dict(**{k:v for k,v in read(root/'base/proposal.json').items() if k!='seeds'},seeds=[42,123]))
            if not isinstance(control,list):return {'error':'missing paired reference'}
            rows[0]['result']=control
            save(root/'history.json',rows)
        parent=root/old['id']
        if old.get('attempt'):parent=parent/f"repair-{old['attempt']}"
        if not (folder/'42').exists():
            shutil.copytree(parent/'42',folder/'seed-copy',dirs_exist_ok=True)
            (folder/'seed-copy').rename(folder/'42')
        save(folder/'request.json',job)
        job={**old,'id':job['id'],'parent':old['id'],'attempt':0,'seeds':[42,123]}
    elif job['kind']=='model' and job['id']!='base' and any(r.get('signature')==digest([job['code'],job['features'],job['batch']]) for r in rows):
        return {'error':'duplicate'}
    if job.get('attempt',0)>a.max_repairs:stop('REPAIR_BUDGET')
    for attempt in range(job.get('attempt',0),a.max_repairs+1):
        check()
        job['attempt']=attempt
        if job['id']!='base' or 'seeds' not in job:save(folder/'proposal.json',job)
        if job['id']!='base' and 'seeds' not in job:save(pending,job)
        work=folder if not attempt else folder/f'repair-{attempt}'
        work.mkdir(exist_ok=True)
        save(work/'candidate.py',job['code'])
        if job['features'].startswith('grid') and not (HERE/'regions-v1/ready.json').exists() and not fake:
            stop('WAIT_GRID')
        limit=3600*a.max_experiment_hours
        spent=read(folder/'elapsed.json',0.)
        if spent>=limit:return recovery.defer(root,job,'TIME_LIMIT')
        j=dict(**cfg,**{k:job[k] for k in ['kind','features','code']},batch=max(1,min(job['batch'],dict(pooled_cache=64,grid4=64,grid8=64,grid12x16=32).get(job['features'],2))),
          trusted=False,seeds=job.get('seeds',[42]),deadline=min(end,time.time()+limit-spent),factor=a.runtime_safety_factor,limit=limit-spent,cache_gb=a.cache_gb,root=str(root))
        save(work/'job.json',j)
        print('Executing',job['id'],job['kind'],'log',work/'training.log',flush=True)
        t=time.time()
        with (work/'training.log').open('a') as log:
            proc=subprocess.Popen([PYTHON,'-u','evaluate.py',str(work)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            try:rc=proc.wait(timeout=max(1,j['deadline']-time.time()+5))
            except (KeyboardInterrupt,subprocess.TimeoutExpired):
                os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=75
            finally:save(folder/'elapsed.json',spent+time.time()-t)
        if rc==75:stop('PAUSED_MANUAL' if (root/'pause').exists() else 'PAUSED_TIME')
        if rc==76:
            recovery.engineering(root,job,'over budget')
            started=time.time()
            try:return recovery.screen(root,work,job,j,PYTHON,stop)
            finally:save(folder/'elapsed.json',read(folder/'elapsed.json',0.)+time.time()-started)
        if rc==0:
            result=compact(read(work/'result.json'))
            if job.get('seeds') and job['id']=='base':
                rows[0]['result']=result
            return result
        err=(work/'training.log').read_text()[-900:]
        print(err)
        error_type=recovery.engineering(root,job,err)
        if any(token in err for token in ['CUDA error: OS call','No GPU','CUDA driver','libseccomp','CUDA out of memory','No space left']):
            save(root/'environment_error.json',dict(id=job['id'],error=err))
            stop('PAUSED_ENVIRONMENT')
        if job['id']=='base':raise RuntimeError('baseline failed')
        if fake or demo or attempt==a.max_repairs or 'seeds' in job:return recovery.defer(root,job,error_type,message=err)
        patch=request(Path('INTERFACE.md').read_text()+'修复代码，保持假设和接口不变。'+job['code']+err,'repair')
        job['code']=patch['code'];job['attempt']=attempt+1
        save(pending,job)
def run(job):
    result=perform(job)
    r={k:v for k,v in job.items() if k!='code'}
    r['family']=direction.family(job)
    r.update(result=result,signature=digest([job['code'],job['features'],job['batch']]))
    if job['id']=='base' and not isinstance(result,list):
        print(result);stop('BASELINE_OVER_BUDGET')
    if job['id']!='base':
        if job['kind']=='confirm':
            parent=next((x for x in rows if x['id']==job['parent']),{})
            r['targets']=parent.get('targets',[])
        r['verdict']=judge(result,r.get('targets',[]))
        save(root/job['id']/'verdict.json',r['verdict'])
        print('Verdict',r['verdict']['status'])
    if job.get('recovery_key')=='grid003' and isinstance(result,list):
        path=root/'deferred_experiments.json'
        items=read(path,{})
        items['trial-003'].update(status='RETESTED_GRID',retest=job['id'])
        save(path,items)
    rows.append(r);save(root/'history.json',rows);pending.unlink(missing_ok=True)
    update(root,rows,'RUNNING')
    snapshot()
    if (root/'after').exists() or (root/'pause').exists():stop('PAUSED_MANUAL')
    if len(rows)>=9 and all(isinstance(z['result'],dict) and 'error' in z['result'] for z in rows[-8:]):
        save(root/'review','8 invalid trials')
        stop('REVIEW_REQUIRED')
    return r
if not rows:
    run(dict(id='base',kind='model',features='pooled_cache',batch=64,code=Path('baseline.py').read_text(),plan='三折直接拼接对照'))
if a.mode=='baseline':stop('BASELINE_READY')
if pending.exists():
    if read(pending)['id'] in [r['id'] for r in rows]:pending.unlink()
    else:run(read(pending))
while a.mode in ('local','autonomous') and len(rows)<=a.max_proposals:
    queued=recovery.queue_job(root,rows)
    if queued=='WAIT_GRID':stop('WAIT_GRID')
    if not queued:break
    save(pending,queued)
    run(queued)
if a.mode=='local':stop('LOCAL_COMPLETE')
def done(*args,**kwargs):
    return (root/'review').exists() or len(rows)>a.max_proposals or (root/'pause').exists()
def reflect(prompt):
    check()
    if done():stop('PAUSED_BUDGET')
    i=len(rows)
    if demo:
        low=rows[0]['result'][0]['oof']['low']
        weight=2.0 if low['bias']>0 else 1.0
        job=dict(kind='model',code=Path('baseline.py').read_text().replace('1.3,1.',f'{weight},1.'),features='pooled_cache',batch=64,parent='base',
            review='离线规则提案，未调用 Codex',plan=f'仅将 MOS<40 权重由1.30改为{weight}，保持相同三折和训练种子',
            hypothesis='低分样本对损失贡献影响极低分高估',prediction='低分 MAE 和平均正误差下降，检查相关性代价',
            evidence=f"基线低分平均误差 {low['bias']:.3f}")
    elif fake:
        job=dict(kind='diagnostic',code='def diagnose(x,y,oof,folds): return {"low_bias":float((oof-y)[y<10].mean())}',features='pooled_cache',batch=32,parent='base',review='模拟复盘',plan='测量低分偏差',hypothesis='低分高估',prediction='偏差大于0',evidence='模拟')
        if i==2:job.update(kind='model',code=Path('baseline.py').read_text().replace('512','64'))
        if i==3:job.update(kind='confirm',parent='trial-002')
    else:
        memory=[{k:r.get(k) for k in ['id','hypothesis','prediction','review','evidence','features','verdict','decision','family']} for r in rows[-15:]]
        selected=front(rows,1)[-3:]
        codes={k:read(root/k/'proposal.json')['code'] for k in selected}
        job=request(Path('task.md').read_text()+Path('INTERFACE.md').read_text()+direction.review_prompt(rows)+json.dumps(dict(history=memory,front=selected,code=codes,baseline=rows[0],recent=rows[-2:]),ensure_ascii=False)+str(prompt)[-1500:])
        job.update(codex_model=a.codex_model,codex_effort=a.codex_effort)
        if not direction.valid(rows,job):
            save(root/'invalid_proposal.json',job)
            stop('MISSING_DIRECTION_REVIEW')
        if (job.get('reviewed_id')!=rows[-1]['id']
                or (job['kind'] in ('model','diagnostic') and not job['targets'])
                or (job['kind']=='model' and not any(t['metric'] in ('abs_bias','low_mae','cross10','over') for t in job['targets']))):
            save(root/'invalid_proposal.json',job)
            stop('INVALID_REVIEW_OR_TARGETS')
    if demo or fake:
        job.update(reviewed_id=rows[-1]['id'],decision='change',targets=[dict(metric='low_mae',op='le',threshold=rows[0]['result'][0]['oof']['low']['mae']-.1)] if job['kind']=='model' else [dict(metric='low_bias',op='ge',threshold=0.)])
    job['id']=f'trial-{i:03}'
    save(pending,job)
    return '```\n'+json.dumps({'id':job['id']})+'\n```'
def score(text):
    key=json.loads(text)['id']
    r=next((x for x in rows if x['id']==key),None)
    if not r:
        job=read(pending)
        if job['id']!=key:raise ValueError(key)
        r=run(job)
    if not isinstance(r['result'],list):return -1.,r
    m=r['result'][0]['oof']
    return float(1/(1+m['low']['mae']+m['low']['over'])+.1*(m['srcc']+m['plcc'])),r
if (root/'pause').exists():stop('PAUSED_MANUAL')
if not done():
    optimize_anything(seed_candidate='{"id":"base"}',evaluator=score,objective=Path('task.md').read_text(),
        background='Propose one research trial',config=GEPAConfig(engine=EngineConfig(run_dir=str(root/'gepa'),parallel=False,use_cloudpickle=False,max_candidate_proposals=a.max_proposals,max_metric_calls=a.max_metric_calls),reflection=ReflectionConfig(reflection_lm=reflect),stop_callbacks=[done]))
stop('REVIEW_REQUIRED' if (root/'review').exists() else 'PAUSED_BUDGET')
