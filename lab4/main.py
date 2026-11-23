"""Resource/calendar/risk constrained scheduling: GA versus memetic GA."""
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from common import folders, save_json, save_csv, stats, plot_curves, IDENTITY

def generate(seed=151304,n=24):
    rng=np.random.default_rng(seed); base=rng.integers(1,5,n); demands=rng.integers(1,4,(n,2))
    predecessors=[]
    for j in range(n):
        project=j//8; start=project*8
        pred=[j-1] if j>start and rng.random()<.6 else []
        if j>start+1:
            pred.extend(i for i in range(start,j-1) if rng.random()<.18)
        if j in (10,18,21): pred.append(j-8)
        predecessors.append(sorted(set(pred)))
    risk=rng.uniform(.08,.35,n)
    def scenarios(count):
        return base[None,:]+(rng.random((count,n))<risk)*rng.integers(1,3,(count,n))
    train=scenarios(6); test=scenarios(24)
    # 10 working slots + 4 closed slots; one slot is half a working day.
    horizon=n*(int(max(train.max(),test.max(),base.max()))+4)+14
    return dict(seed=seed,base=base,demands=demands,capacity=np.array([5,5]),predecessors=predecessors,risk_probabilities=risk,train=train,test=test,horizon=horizon,work_period=14,work_slots=10,risk_weight=.5,risk_deadline=52,max_late_fraction=1/6)

def decode(order,durations,data):
    n=len(order); horizon=data['horizon']; capacity=np.asarray(data['capacity']); demand=np.asarray(data['demands'])
    free=np.tile(capacity,(horizon,1)); working=np.arange(horizon)%data['work_period']<data['work_slots']
    starts=np.full(n,-1,int); finish=np.zeros(n,int); done=np.zeros(n,bool)
    for _ in range(n):
        # Respect priority among currently eligible jobs, not numeric task IDs.
        job=next(int(j) for j in order if not done[j] and all(done[p] for p in data['predecessors'][j]))
        earliest=max((finish[p] for p in data['predecessors'][job]),default=0); duration=int(durations[job])
        blocked=(~working)|np.any(free<demand[job],axis=1)
        prefix=np.concatenate(([0],np.cumsum(blocked)))
        valid=np.flatnonzero((prefix[duration:]-prefix[:-duration])==0)
        valid=valid[valid>=earliest]
        if not len(valid): raise ValueError('No feasible slot within horizon')
        start=int(valid[0]); end=start+duration; free[start:end]-=demand[job]
        starts[job]=start; finish[job]=end; done[job]=True
    return int(finish.max()),starts,finish

def validate(starts,ends,durations,data):
    """Independent direct checker: per-slot usage and all predecessor pairs."""
    n=len(starts); usage=np.zeros((int(max(ends)),2),int)
    for j in range(n):
        if starts[j]<0 or ends[j]-starts[j]!=durations[j]: return False
        for p in data['predecessors'][j]:
            if ends[p]>starts[j]: return False
        for slot in range(int(starts[j]),int(ends[j])):
            if slot%data['work_period']>=data['work_slots']: return False
            usage[slot]+=data['demands'][j]
    return bool(np.all(usage<=data['capacity']))

def risk_violation(values,data):
    return max(0.,float(np.mean(values>data['risk_deadline']))-data['max_late_fraction'])

def evaluate(order,data,scenarios):
    values=np.array([decode(order,d,data)[0] for d in scenarios],float)
    return float(values.mean()+data['risk_weight']*values.std(ddof=0)),values

def ox(a,b,rng):
    n=len(a); lo,hi=sorted(rng.choice(n+1,2,replace=False)); child=np.full(n,-1,int); child[lo:hi]=a[lo:hi]
    used=set(child[lo:hi]); fill=[int(b[i%n]) for i in range(hi,hi+n) if b[i%n] not in used]
    slots=list(range(hi,n))+list(range(lo))
    child[slots]=fill
    return child

def insertion(order,rng):
    i,j=rng.choice(len(order),2,replace=False); values=list(order); value=values.pop(int(i)); values.insert(int(j),value)
    return np.array(values)

def run(seed,method,data,budget=600,population=30):
    if budget<population or budget%30: raise ValueError('budget must be >= population and divisible by 30')
    rng=np.random.default_rng(seed); n=len(data['base']); t=time.perf_counter(); used=0; best=None; best_score=np.inf; trace=[]
    def score(order):
        nonlocal used,best,best_score
        value,values=evaluate(order,data,data['train']); value+=10000*risk_violation(values,data); used+=1
        if value<best_score: best_score=value; best=order.copy()
        if used%30==0: trace.append(dict(evaluations=used,best=best_score))
        return value
    pop=[rng.permutation(n) for _ in range(population)]; scores=[score(p) for p in pop]
    while used<budget:
        def select():
            indices=rng.integers(population,size=3); return pop[min(indices,key=lambda i:scores[i])]
        a,b=select(),select(); child=ox(a,b,rng) if rng.random()<.9 else a.copy()
        if rng.random()<.3:
            i,j=rng.choice(n,2,replace=False); child[i],child[j]=child[j],child[i]
        value=score(child)
        if method=='memetic':
            for _ in range(min(2,budget-used)):
                neighbour=insertion(child,rng); nv=score(neighbour)
                if nv<value: child,value=neighbour,nv
        worst=int(np.argmax(scores))
        if value<=scores[worst]: pop[worst]=child.copy(); scores[worst]=value
    seconds=time.perf_counter()-t
    test_score,test=evaluate(best,data,data['test'])
    train_score,train=evaluate(best,data,data['train'])
    valid=all(validate(*decode(best,d,data)[1:],d,data) for d in np.concatenate((data['train'],data['test'])))
    row=dict(seed=seed,method=method,train_feasible=risk_violation(train,data)<1e-12,train_late_fraction=float(np.mean(train>data['risk_deadline'])),test_late_fraction=float(np.mean(test>data['risk_deadline'])),train_objective=train_score,test_objective=test_score,train_mean=float(train.mean()),train_std=float(train.std()),test_mean=float(test.mean()),test_std=float(test.std()),test_worst=float(test.max()),evaluations=used,training_scenario_decodes=used*len(data['train']),seconds=seconds,valid=valid)
    return row,trace,best,train,test

def experiments(runs=30,budget=600):
    root=folders('lab4'); data=generate(); save_json(root/'data/instance.json',data)
    save_json(root/'configs/experiment.json',dict(**IDENTITY,runs=runs,seeds=list(range(4000,4000+runs)),budget=budget,population=30,crossover='OX, probability .9',mutation='swap, probability .3',local_search='2 random insertion neighbours per child; strict improvement',selection='tournament(3)',replacement='replace worst if no worse',training_scenarios=6,test_scenarios=24,risk_weight=.5,objective='mean makespan + .5 * population std',risk_constraint='train late fraction above deadline 52 <= 1/6; penalty 10000*excess',risk_deadline=52,max_late_fraction=1/6,budget_counts='All candidate fitness evaluations, including local search; 6 full scenario decodes each. Final validation/test calls outside optimization budget.'))
    rows=[]; traces=[]; solutions={}; scenario_rows=[]; curves={}
    for method in ('ga','memetic'):
        histories=[]
        for seed in range(4000,4000+runs):
            row,trace,best,train,test=run(seed,method,data,budget); rows.append(row); solutions[f'{method}_{seed}']=best
            histories.append([r['best'] for r in trace]); traces.extend(dict(method=method,seed=seed,**r) for r in trace)
            for split,values in [('train',train),('test',test)]:
                scenario_rows.extend(dict(method=method,seed=seed,split=split,scenario=i,makespan=value) for i,value in enumerate(values))
            print(f"lab4 {method} seed={seed} train={row['train_objective']:.3f} test={row['test_objective']:.3f}",flush=True)
        curves[method]=([r['evaluations'] for r in trace],histories)
    save_csv(root/'results/runs.csv',rows); save_csv(root/'results/history.csv',traces); save_csv(root/'results/scenarios.csv',scenario_rows); save_json(root/'results/solutions.json',solutions)
    save_json(root/'results/summary.json',{m:{k:stats([r[k] for r in rows if r['method']==m]) for k in ('train_objective','test_objective')} for m in curves})
    plot_curves(root/'figures/convergence.png',curves,ylabel='Training objective incl. risk penalty')
    chosen=min(rows,key=lambda x:(not x['train_feasible'],x['train_objective'])); order=solutions[f"{chosen['method']}_{chosen['seed']}"]
    # Representative policy selected by TRAINING score only, then displayed on nominal durations.
    nominal,starts,ends=decode(order,data['base'],data)
    save_json(root/'results/display_policy.json',dict(method=chosen['method'],seed=chosen['seed'],order=order,starts=starts,ends=ends,nominal_makespan=nominal))
    fig,ax=plt.subplots(figsize=(11,7)); colors=['#2378aa','#d28c35','#4a9967']
    for j in range(len(starts)): ax.barh(j,ends[j]-starts[j],left=starts[j],color=colors[j//8]); ax.text(starts[j]+.1,j,str(j),va='center',fontsize=7,color='white')
    for slot in range(nominal):
        if slot%14>=10: ax.axvspan(slot,slot+1,color='gray',alpha=.12)
    ax.set(xlabel='Half-day slot; gray = closed calendar',ylabel='Task ID',title='Nominal schedule for policy selected by training objective'); fig.tight_layout(); fig.savefig(root/'figures/gantt.png',dpi=150); plt.close(fig)
    usage=np.zeros((nominal,2),int)
    for j in range(len(starts)): usage[starts[j]:ends[j]]+=data['demands'][j]
    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    for k,ax in enumerate(axes): ax.step(np.arange(nominal),usage[:,k],where='post'); ax.axhline(data['capacity'][k],color='red',ls='--'); ax.set_ylabel(f'Resource {k+1}')
    axes[-1].set_xlabel('Half-day slot'); fig.tight_layout(); fig.savefig(root/'figures/resources.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([[r['test_objective'] for r in rows if r['method']==m] for m in curves],tick_labels=list(curves)); ax.set_ylabel('Held-out risk-adjusted makespan'); fig.tight_layout(); fig.savefig(root/'figures/test.png',dpi=150); plt.close(fig)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=30); p.add_argument('--budget',type=int,default=600); a=p.parse_args(); experiments(a.runs,a.budget)
