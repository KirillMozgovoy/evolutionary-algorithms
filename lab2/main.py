"""Charging station placement. All evaluated repair neighbours consume budget."""
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from common import folders, save_json, save_csv, stats, plot_curves, IDENTITY

def metrics(bits,data):
    bits=np.asarray(bits,dtype=bool)
    covered=np.any(np.asarray(data['cover'])[bits],axis=0) if bits.any() else np.zeros(len(bits),bool)
    cost=float(np.dot(bits,data['costs']))
    coverage=float(np.dot(covered,data['weights'])/sum(data['weights']))
    violation=max(0,cost/data['budget']-1)+max(0,data['minimum_coverage']-coverage)
    return dict(cost=cost,coverage=coverage,violation=violation,feasible=violation<1e-12)

def generate(seed=151302,n=36):
    rng=np.random.default_rng(seed); xy=rng.uniform(0,1,(n,2)); distances=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
    graph=np.full((n,n),np.inf); np.fill_diagonal(graph,0)
    for i in range(n):
        for j in np.argsort(distances[i])[1:5]: graph[i,j]=graph[j,i]=distances[i,j]
    # A chain sorted by x guarantees connectivity, independent of the random layout.
    chain=np.argsort(xy[:,0])
    for i,j in zip(chain[:-1],chain[1:]): graph[i,j]=graph[j,i]=distances[i,j]
    shortest=graph.copy()
    for k in range(n): shortest=np.minimum(shortest,shortest[:,k,None]+shortest[None,k,:])
    cover=shortest<=.28; costs=rng.integers(6,17,n); weights=rng.integers(1,6,n)
    data=dict(seed=seed,xy=xy,edges=[[int(i),int(j),float(graph[i,j])] for i in range(n) for j in range(i+1,n) if np.isfinite(graph[i,j])],distances=shortest,cover=cover,costs=costs,weights=weights,radius=.28,minimum_coverage=.85,budget=1e9)
    witness=np.zeros(n,bool)
    while metrics(witness,data)['coverage']<.88:
        base=metrics(witness,data)['coverage']; choices=[]
        for j in np.flatnonzero(~witness):
            trial=witness.copy(); trial[j]=True
            choices.append(((metrics(trial,data)['coverage']-base)/costs[j],int(j)))
        witness[max(choices)[1]]=True
    data['budget']=int(np.ceil(costs[witness].sum()*1.05))
    data['generation_witness']=witness
    return data

class BudgetEnd(Exception): pass

class Evaluator:
    def __init__(self,data,budget):
        self.data=data; self.budget=budget; self.used=0; self.feasible=0; self.best=None; self.best_info=None; self.trace=[]
    def evaluate(self,bits):
        if self.used>=self.budget: raise BudgetEnd
        info=metrics(bits,self.data); self.used+=1; self.feasible+=int(info['feasible'])
        if info['feasible'] and (self.best_info is None or (-info['coverage'],info['cost'])<(-self.best_info['coverage'],self.best_info['cost'])):
            self.best=bits.copy(); self.best_info=info
        if self.used%100==0:
            self.trace.append(dict(evaluations=self.used,best_coverage=self.best_info['coverage'] if self.best_info else 0.,has_feasible=self.best is not None))
        return info

def repair(bits,evaluator):
    bits=bits.copy(); data=evaluator.data; info=evaluator.evaluate(bits)
    while info['cost']>data['budget']:
        candidates=[]
        for j in np.flatnonzero(bits):
            trial=bits.copy(); trial[j]=False; m=evaluator.evaluate(trial)
            candidates.append(((info['coverage']-m['coverage'])/data['costs'][j],m['cost'],int(j),m))
        _,_,j,info=min(candidates,key=lambda x:x[:3]); bits[j]=False
    while info['coverage']<data['minimum_coverage']:
        candidates=[]
        for j in np.flatnonzero(~bits):
            if info['cost']+data['costs'][j]>data['budget']: continue
            trial=bits.copy(); trial[j]=True; m=evaluator.evaluate(trial)
            candidates.append(((m['coverage']-info['coverage'])/data['costs'][j],int(j),m))
        if not candidates: break
        gain,j,new=max(candidates,key=lambda x:x[:2])
        if gain<=0: break
        bits[j]=True; info=new
    return bits,info

def greedy(data):
    e=Evaluator(data,100000); bits=np.zeros(len(data['costs']),bool); info=e.evaluate(bits)
    while True:
        candidates=[]
        for j in np.flatnonzero(~bits):
            if info['cost']+data['costs'][j]>data['budget']: continue
            trial=bits.copy(); trial[j]=True; m=e.evaluate(trial)
            candidates.append(((m['coverage']-info['coverage'])/data['costs'][j],int(j),m))
        if not candidates: break
        gain,j,new=max(candidates,key=lambda x:x[:2])
        if gain<=0: break
        bits[j]=True; info=new
    return bits,info,e.used

def run(seed,method,data,budget=6000,population=40):
    rng=np.random.default_rng(seed); n=len(data['costs']); evaluator=Evaluator(data,budget); t=time.perf_counter()
    pop=[]; scores=[]; probability=min(.5,data['budget']/sum(data['costs']))
    def score(m): return -m['coverage']+5*m['violation']
    try:
        while True:
            if method=='random' or len(pop)<population:
                child=rng.random(n)<probability
            else:
                def select():
                    indices=rng.integers(len(pop),size=3)
                    return pop[min(indices,key=lambda i:scores[i])]
                a,b=select(),select()
                if rng.random()<.9:
                    mask=(rng.random(n)<.5) if method.endswith('uniform') else np.arange(n)<rng.integers(1,n)
                    child=np.where(mask,a,b)
                else: child=a.copy()
                child=np.logical_xor(child,rng.random(n)<1/n)
            if method.startswith('repair'): child,info=repair(child,evaluator)
            else: info=evaluator.evaluate(child)
            value=score(info)
            if len(pop)<population: pop.append(child.copy()); scores.append(value)
            else:
                worst=int(np.argmax(scores))
                if value<=scores[worst]: pop[worst]=child.copy(); scores[worst]=value
    except BudgetEnd: pass
    info=evaluator.best_info or dict(coverage=0.,cost=0.)
    row=dict(seed=seed,method=method,coverage=info['coverage'],cost=info['cost'],success=evaluator.best is not None,feasible_evaluation_fraction=evaluator.feasible/budget,evaluations=evaluator.used,seconds=time.perf_counter()-t)
    return row,evaluator.trace,evaluator.best

def experiments(runs=20,budget=6000):
    root=folders('lab2'); data=generate(); save_json(root/'data/instance.json',data)
    witness=np.asarray(data['generation_witness']); second=witness.copy()
    # Construct a second feasible set by the greedy method; if identical, find a feasible neighbour.
    g,gm,gcount=greedy(data); second=g.copy()
    if np.array_equal(second,witness):
        for i in range(len(second)):
            trial=witness.copy(); trial[i]=~trial[i]
            if metrics(trial,data)['feasible']: second=trial; break
        else:
            for i in np.flatnonzero(witness):
                for j in np.flatnonzero(~witness):
                    trial=witness.copy(); trial[i]=False; trial[j]=True
                    if metrics(trial,data)['feasible']: second=trial; break
                if not np.array_equal(second,witness): break
    if np.array_equal(second,witness): raise RuntimeError('Need a second distinct feasible example')
    examples=[witness,second,np.zeros(len(witness),bool),np.ones(len(witness),bool)]
    save_json(root/'data/constraint_examples.json',[dict(bits=x,**metrics(x,data)) for x in examples])
    save_json(root/'results/greedy.json',dict(bits=g,**gm,evaluations=gcount))
    methods=['penalty_uniform','penalty_onepoint','repair_uniform','repair_onepoint','random']
    save_json(root/'configs/experiment.json',dict(**IDENTITY,runs=runs,seeds=list(range(2000,2000+runs)),budget=budget,population=40,mutation_probability=1/36,crossover_probability=.9,penalty=5,methods=methods,initial_probability=min(.5,data['budget']/sum(data['costs'])),budget_counts='Every fitness call, including tested repair neighbours. Data generation and illustrative examples excluded.'))
    rows=[]; traces=[]; solutions={}; curves={}
    for method in methods:
        histories=[]
        for seed in range(2000,2000+runs):
            row,trace,best=run(seed,method,data,budget); rows.append(row); solutions[f'{method}_{seed}']=best
            histories.append([r['best_coverage'] for r in trace]); traces.extend(dict(method=method,seed=seed,**r) for r in trace)
        curves[method]=([r['evaluations'] for r in trace],histories)
    save_csv(root/'results/runs.csv',rows); save_csv(root/'results/history.csv',traces); save_json(root/'results/solutions.json',solutions)
    save_json(root/'results/summary.json',{m:stats([r['coverage'] for r in rows if r['method']==m]) for m in methods})
    plot_curves(root/'figures/convergence.png',curves,ylabel='Best feasible demand coverage (0 if none)')
    bestrow=max(rows,key=lambda x:(x['coverage'],-x['cost'])); bits=np.asarray(solutions[f"{bestrow['method']}_{bestrow['seed']}"],bool)
    fig,ax=plt.subplots(figsize=(7,6)); xy=data['xy']; covered=np.any(data['cover'][bits],axis=0)
    for i,j,_ in data['edges']: ax.plot(xy[[i,j],0],xy[[i,j],1],color='#cccccc',lw=.7,zorder=0)
    ax.scatter(xy[:,0],xy[:,1],c=np.where(covered,'#64b5a0','#db8080'),s=np.asarray(data['weights'])*30,label='Demand nodes')
    ax.scatter(xy[bits,0],xy[bits,1],marker='s',facecolors='none',edgecolors='navy',s=210,linewidths=2,label='Stations')
    for i,(x,y) in enumerate(xy): ax.annotate(str(i),(x,y),fontsize=7)
    ax.set_title(f"Coverage {bestrow['coverage']:.1%}; cost {bestrow['cost']:.0f}/{data['budget']}"); ax.legend(); fig.tight_layout(); fig.savefig(root/'figures/stations.png',dpi=150); plt.close(fig)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=20); p.add_argument('--budget',type=int,default=6000); a=p.parse_args(); experiments(a.runs,a.budget)
