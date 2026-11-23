"""Lab 1, variant 15: weighted sum of squares in eight dimensions."""
import argparse
import time
import numpy as np
from common import folders, save_json, save_csv, stats, tournament, real_children, plot_curves, IDENTITY

def objective(x):
    x=np.asarray(x)
    return np.sum(np.arange(1, x.shape[-1]+1)*x*x, axis=-1)

def run(seed, method, budget=12060, population=60):
    if budget<population or budget%population: raise ValueError('budget must be a positive multiple of population')
    rng=np.random.default_rng(seed); t=time.perf_counter()
    pop=rng.uniform(-10,10,(population,8)); scores=objective(pop)
    index=scores.argmin(); best=pop[index].copy(); value=float(scores[index])
    trace=[dict(generation=0,evaluations=population,best=value,population_mean=float(scores.mean()),population_worst=float(scores.max()))]
    for generation in range(1,budget//population):
        if method=='random': children=rng.uniform(-10,10,pop.shape)
        else:
            parents=pop[tournament(rng,scores,population)]
            children=real_children(rng,parents,-10,10,.15 if method=='ga_sigma015' else .6,1/8)
        new_scores=objective(children)
        i=new_scores.argmin()
        if new_scores[i]<value: best=children[i].copy(); value=float(new_scores[i])
        if method!='random':
            j=new_scores.argmax(); children[j]=best; new_scores[j]=value
        pop,scores=children,new_scores
        trace.append(dict(generation=generation,evaluations=(generation+1)*population,best=value,population_mean=float(scores.mean()),population_worst=float(scores.max())))
    return dict(seed=seed,method=method,objective=value,evaluations=budget,seconds=time.perf_counter()-t),trace,best

def experiments(runs=20,budget=12060):
    root=folders('lab1'); rows=[]; curves={}; bests={}; traces=[]
    config=dict(**IDENTITY,runs=runs,seeds=list(range(1000,1000+runs)),budget=budget,population=60,dimension=8,bounds=[-10,10],selection='tournament(3)',crossover='BLX-alpha .3, probability .9',mutation_probability=1/8,sigmas=[.15,.6],elitism=1)
    save_json(root/'configs/experiment.json',config)
    for method in ('ga_sigma015','ga_sigma060','random'):
        histories=[]
        for seed in config['seeds']:
            row,trace,best=run(seed,method,budget); rows.append(row); histories.append([x['best'] for x in trace])
            traces.extend(dict(method=method,seed=seed,**x) for x in trace)
            bests[f'{method}_{seed}']=best
        curves[method]=([x['evaluations'] for x in trace],histories)
    save_csv(root/'results/runs.csv',rows); save_csv(root/'results/history.csv',traces); save_json(root/'results/solutions.json',bests)
    save_json(root/'results/summary.json',{m:stats([r['objective'] for r in rows if r['method']==m]) for m in curves})
    plot_curves(root/'figures/convergence.png',curves,log=True)
    plot_curves(root/'figures/generations.png',{m:(np.arange(len(x)),v) for m,(x,v) in curves.items()},xlabel='Generation (random: sample batch)',log=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=20); p.add_argument('--budget',type=int,default=12060); a=p.parse_args(); experiments(a.runs,a.budget)
