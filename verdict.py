"""Pre-registered predictions are compared to OOF data only."""
import math
def judge(result,targets):
    if isinstance(result,dict):
        if 'deferred' in result:return {'status':'DEFERRED '+result['error']+'，未完成正式评估，保留假设'}
        if 'error' in result:return {'status':'执行失败，不能判断假设'}
        if 'diagnostic' not in result:return {'status':'暂停'}
        tests=[result['diagnostic']]
    else:
        tests=[]
        for s in result:
            m=s['oof'];b=m['low']
            tests.append(dict(low_mae=b['mae'],abs_bias=abs(b['bias']),cross10=b['cross10'],over=b['over'],
                mae=m['mae'],srcc=m['srcc'],plcc=m['plcc'],abs_high=abs(m['bias'][8]) if m['bias'][8]!=None else None))
    if not targets:return {'status':'未预注册可计算目标，待复盘'}
    checks=[]
    for row in tests:
        for t in targets:
            value=row.get(t['metric']) if isinstance(row,dict) else None
            if type(value) not in (float,int) or not math.isfinite(value):
                return {'status':'缺少对应指标，无法判定'}
            passed=value<=t['threshold'] if t['op']=='le' else value>=t['threshold']
            checks.append({**t,'actual':value,'pass':passed})
    count=sum(c['pass'] for c in checks)
    status='全部命中' if count==len(checks) else '部分命中' if count else '均未命中'
    evidence='仅描述性检验，不能证明机制'
    if isinstance(result,list):
        cis=[s['oof'].get('ci95') for s in result]
        if all(cis):
            if all(c[0]>0 for c in cis):evidence='低分MAE改善有初步支持'
            elif all(c[1]<0 for c in cis):evidence='低分MAE退化有初步支持'
            else:evidence='低分MAE改善证据不足'
    core=[c for c in checks if c['metric'] in ('abs_bias','low_mae','cross10','over')]
    note=''
    if core and isinstance(result,list):
        note=f"低分目标 {sum(c['pass'] for c in core)}/{len(core)}。"
    return dict(status=f'{note}各项预期{status}（{count}/{len(checks)}），{evidence}',checks=checks)
