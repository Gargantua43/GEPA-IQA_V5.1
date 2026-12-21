"""Review streaks across launches. Ignore control, pauses and replications."""
import ast
from pathlib import Path
FIELDS=['new_evidence','hypothesis_status','untested_causes','diagnostic_priority','continue_value']
def family(job):
    if job['kind']!='model':return job['kind']
    def parts(code):
        tree=ast.parse(code)
        for call in ast.walk(tree):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='cat' and len(call.args)==2 and not call.keywords:
                call.keywords=[ast.keyword(arg='dim',value=call.args.pop())]
        # Inline a single-use temporary before return for comparison only.
        for f in ast.walk(tree):
            if not isinstance(f,ast.FunctionDef) or len(f.body)!=2:continue
            a,b=f.body
            if not (isinstance(a,ast.Assign) and len(a.targets)==1 and isinstance(a.targets[0],ast.Name) and isinstance(b,ast.Return)):continue
            refs=[n for n in ast.walk(b) if isinstance(n,ast.Name) and n.id==a.targets[0].id]
            if len(refs)==1:
                class Inline(ast.NodeTransformer):
                    def visit_Name(self,n):return a.value if n is refs[0] else n
                f.body=[Inline().visit(b)]
        return {n.name:ast.dump(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    try:
        a=parts(Path(__file__).with_name('baseline.py').read_text())
        b=parts(job['code'])
        if a.get('Model')==b.get('Model') and not {'optimizer','sample'}&b.keys() and a.get('loss')!=b.get('loss'):
            return 'loss'
    except SyntaxError:pass
    return job.get('direction','other')
def streak(rows):
    last=None; count=0
    for r in reversed(rows):
        if r.get('id')=='base' or r['kind'] in ('pause','confirm'):continue
        current=r.get('family',r.get('direction','other'))
        if last is None:last=current
        if current!=last:break
        count+=1
    return last,count
def review_prompt(rows):
    last,count=streak(rows)
    if count<3:return '本轮无需专项复盘，direction_review 各字段填空字符串。'
    return f'已连续{count}轮研究{last}，本轮必须完整填写 direction_review 五个字段。比较专门诊断与新融合结构的信息价值，若继续原方向须说明新增可证伪预测，不能只重复微调。'
def valid(rows,job):
    return streak(rows)[1]<3 or all(job.get('direction_review',{}).get(k,'').strip() for k in FIELDS)
