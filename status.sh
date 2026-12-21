#!/bin/bash
set -eu
cd "$(dirname "$0")"
D=run_formal/research_001/.state
/root/miniconda3/envs/gepa/bin/python -B - "$D" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
def get(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default
print('多尺度缓存',len(list(Path('regions-v1').glob('*.npy'))),'/ 10073', '已就绪' if Path('regions-v1/ready.json').exists() else '未完成')
state=get(d/'research_state.json',{})
print('最近保存状态',state.get('status'),'累计 tokens',get(d/'usage.json',0),'仅统计')
pending=get(d/'pending.json',{})
print('进行中或待恢复',pending.get('id','无'),pending.get('plan',''))
print('已登记实验   种子    SRCC    PLCC   低分MAE  平均高估  跨10分')
for row in get(d/'history.json',[]):
    if isinstance(row['result'],list):
        for item in row['result']:
            m=item['oof'];l=m['low']
            print(f"{row['id']:11} {item['seed']:4}  {m['srcc']:.4f}  {m['plcc']:.4f}  {l['mae']:7.3f}  {l['over']:7.3f}  {l['cross10']}/{l['n']}")
    else:print(row['id'],row['kind'],row['verdict']['status'])
for k,v in get(d/'deferred_experiments.json',{}).items():print(k,v['reason'],v['status'],v.get('retest',''))
PY
