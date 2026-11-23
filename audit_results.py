"""Recompute submitted answers independently of experiment statistics."""
import csv
import json
from pathlib import Path
import numpy as np
from common import ROOT,save_json
from lab1.main import objective
from lab2.main import metrics
from lab3.main import objectives,fronts
from lab4.main import decode,validate,evaluate,risk_violation

def load(path): return json.loads(path.read_text())
def read_csv(path):
    with open(path,encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    counts={}; checks=[]
    expected=[(60,12060),(100,6000),(40,3600),(60,600)]
    for i,(n,budget) in enumerate(expected,1):
        rows=read_csv(ROOT/f'lab{i}/results/runs.csv'); assert len(rows)==n
        assert all(int(r['evaluations'])==budget for r in rows)
        counts[f'lab{i}']=len(rows)
        for method in {r['method'] for r in rows}:
            seeds=[r['seed'] for r in rows if r['method']==method]
            assert len(seeds)==len(set(seeds))
    for r in read_csv(ROOT/'lab1/results/runs.csv'):
        x=load(ROOT/'lab1/results/solutions.json')[f"{r['method']}_{r['seed']}"]
        assert len(x)==8 and all(-10<=v<=10 for v in x)
        assert np.isclose(objective(x),float(r['objective']),rtol=1e-12)
    checks.append('lab1: every submitted vector recomputed; bounds and dimension checked')
    data=load(ROOT/'lab2/data/instance.json'); sol=load(ROOT/'lab2/results/solutions.json')
    for r in read_csv(ROOT/'lab2/results/runs.csv'):
        x=sol[f"{r['method']}_{r['seed']}"]
        if r['success']=='True':
            m=metrics(x,data); assert m['feasible']; assert np.isclose(m['coverage'],float(r['coverage'])); assert m['cost']==float(r['cost'])
        else: assert x is None
    examples=load(ROOT/'lab2/data/constraint_examples.json')
    assert [metrics(e['bits'],data)['feasible'] for e in examples]==[True,True,False,False]
    assert examples[0]['bits']!=examples[1]['bits']
    checks.append('lab2: all returned solutions feasible; two distinct feasible and two infeasible examples')
    frontrows=read_csv(ROOT/'lab3/results/fronts.csv')
    for method in ('nsga2','weighted_sum'):
        for seed in range(3000,3020):
            rr=[r for r in frontrows if r['method']==method and int(r['seed'])==seed]
            x=np.array([[float(r[k]) for k in ('t','v','q')] for r in rr]); f=objectives(x)
            assert np.all((x>=0)&(x<=1)); assert len(fronts(f))==1
            saved=np.array([[-float(r['good']),float(r['energy']),float(r['reject'])] for r in rr]); np.testing.assert_allclose(f,saved,rtol=1e-12)
    checks.append('lab3: all 40 output sets recomputed and nondominated within each saved set')
    data=load(ROOT/'lab4/data/instance.json'); data['capacity']=np.asarray(data['capacity']); data['demands']=np.asarray(data['demands'])
    sol=load(ROOT/'lab4/results/solutions.json'); tested=0
    for r in read_csv(ROOT/'lab4/results/runs.csv'):
        x=sol[f"{r['method']}_{r['seed']}"]; assert sorted(x)==list(range(24))
        train_score,train=evaluate(x,data,data['train']); test_score,test=evaluate(x,data,data['test'])
        assert np.isclose(train_score,float(r['train_objective'])); assert np.isclose(test_score,float(r['test_objective']))
        assert (risk_violation(train,data)<1e-12)==(r['train_feasible']=='True')
        for dur in data['train']+data['test']:
            _,s,e=decode(x,dur,data); assert validate(s,e,dur,data); tested+=1
    checks.append(f'lab4: {tested} scenario schedules independently checked; training/test objectives recomputed')
    result=dict(status='passed',runs=counts,total_runs=sum(counts.values()),checks=checks)
    save_json(ROOT/'tests/results_audit.json',result); print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
