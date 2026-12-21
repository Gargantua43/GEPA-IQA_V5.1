from common import *
def brief(m):
    return {k:m[k] for k in ['srcc','plcc','mae','slope','low','ci95','paired_low_mae_gain'] if k in m}|{'bias':[round(v['bias'],3) if v['n'] else None for v in m['bins'].values()]}
def compact(result):
    if isinstance(result,dict):return result
    return [dict(seed=r['seed'],oof=brief(r['oof']),historical=brief(r['historical']),train_low=[b['bias'] for b in r['train']]) for r in result]
def front(rows,k):
    vectors={}
    for r in rows:
        if not isinstance(r.get('result'),list) or len(r['result'])<k:continue
        v=[s['oof'] for s in r['result'][:k]]
        vectors[r['id']]=[sum(z)/k for z in zip(*[(s['srcc'],s['plcc'],-s['low']['mae'],-s['low']['over']) for s in v])]
    return [key for key,v in vectors.items() if not any(w!=v and all(a>=b for a,b in zip(w,v)) for w in vectors.values())]
def update(root,rows,status):
    state=dict(status=status,count=len(rows),front=front(rows,1),confirmed=front(rows,2),pending=read(root/'pending.json',{}).get('id'),tokens=read(root/'usage.json',0),latest=rows[-1:] )
    state['next']=read(root/'pending.json',{}).get('plan','review_latest')
    state['updated_at']=time.time()
    save(root/'research_state.json',state)
    save(root/'pareto.json',dict(screen=state['front'],confirmed=state['confirmed']))
    save(root/'research_summary.json',[{k:r.get(k) for k in ['id','hypothesis','prediction','review','evidence','plan']} for r in rows])
    save(root/'hypothesis_ledger.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    report=f"# V5.1 研究进展\n\n状态 {status}，待执行 {state['pending']}。探索前沿 {state['front']}，两种子前沿 {state['confirmed']}。\n\n历史测试已用于研究反馈，不能作为独立验收。\n"
    for r in rows:
        report+=f"\n## {r['id']} · {r['kind']}\n\n复盘 {r.get('review','')} {r.get('evidence','')}\n\n假设 {r.get('hypothesis','')}\n\n预测 {r.get('prediction','')}\n\n计划 {r.get('plan','')}\n"
        if any(r.get('direction_review',{}).values()):
            report+='\n### 研究方向复盘\n'
            for label,key in zip(['新增证据','假设验证程度','尚未检验的原因','诊断优先级','继续研究的价值'],['new_evidence','hypothesis_status','untested_causes','diagnostic_priority','continue_value']):
                report+=f"\n- {label}　{r['direction_review'][key]}\n"
        if 'verdict' in r:
            report+='\n自动判定 '+r['verdict']['status']+'\n'
            for c in r['verdict'].get('checks',[]):
                report+=f"\n- {c['metric']} {c['op']} {c['threshold']}，实测 {c['actual']:.5g}，{'通过' if c['pass'] else '未通过'}\n"
        if isinstance(r['result'],list):
            for seed in r['result']:
                for key in ['oof','historical']:
                    s=seed[key];l=s['low']
                    report+=f"\n- {key} 种子 {seed['seed']}，SRCC {s['srcc']:.4f}，PLCC {s['plcc']:.4f}，低分 MAE {l['mae']:.2f}，平均高估 {l['over']:.2f}，跨界 {l['cross10']}/{l['n']}，±1.5 命中 {l['coverage']['1.5']}。\n"
        else: report+='\n'+json.dumps(r['result'],ensure_ascii=False)[:1600]+'\n'
    report+='\n## 延期实验\n'
    for key,item in read(root/'deferred_experiments.json',{}).items():
        report+=f"\n- {key} {item['status']} {item['reason']} {item.get('retest','')}\n"
    save(root/'RESEARCH_PROGRESS.md',report)
    save(root/'daily_reports'/(time.strftime('%Y-%m-%d',time.gmtime(time.time()+8*3600))+'.md'),report)
    save(root/'research_handoff.md',report.split('## ')[0]+'\n最近实验 '+report.split('## ')[-1]+'\n下一步 '+read(root/'pending.json',{}).get('plan','复盘最近结果并提出下一项实验'))
    print(status,'front',state['front'],flush=True)
