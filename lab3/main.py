"""Own NSGA-II and weighted-sum GA for a synthetic manufacturing model."""
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from common import folders, save_json, save_csv, stats, tournament, real_children, IDENTITY

SCALE=np.array([140.,115.,60.])
OFFSET=np.array([140.,0.,0.])

def objectives(x):
    x=np.atleast_2d(x); t,v,q=x.T
    rate=40+100*v
    defect=.02+.16*(t-.65)**2+.18*v*v+.12*(1-q)**2
    good=rate*(1-defect)*(.65+.35*t)
    energy=15+65*t*t+25*q*q+10*v
    reject=rate*defect
    return np.column_stack((-good,energy,reject))

def normalize(f): return (np.asarray(f)+OFFSET)/SCALE

def fronts(f):
    """Fast nondominated sorting, minimization, equality does not dominate."""
    f=np.asarray(f)
    dominates=np.all(f[:,None,:]<=f[None,:,:],axis=2)&np.any(f[:,None,:]<f[None,:,:],axis=2)
    count=dominates.sum(axis=0); current=np.flatnonzero(count==0); result=[]
    while len(current):
        result.append(current); count[current]=-1
        count-=dominates[current].sum(axis=0)
        current=np.flatnonzero(count==0)
    return result

def crowding(f):
    n=len(f); d=np.zeros(n)
    if n<=2: return np.full(n,np.inf)
    for k in range(f.shape[1]):
        order=np.argsort(f[:,k],kind='stable'); span=f[order[-1],k]-f[order[0],k]
        if span<=0: continue
        d[order[[0,-1]]]=np.inf
        d[order[1:-1]]+=(f[order[2:],k]-f[order[:-2],k])/span
    return d

def rank_crowd(f):
    ranks=np.empty(len(f),int); distances=np.zeros(len(f))
    for rank,indices in enumerate(fronts(f)):
        ranks[indices]=rank; distances[indices]=crowding(f[indices])
    return ranks,distances

def environmental(pop,f,size):
    chosen=[]
    for indices in fronts(f):
        remaining=size-len(chosen)
        if len(indices)<=remaining: chosen.extend(indices)
        else:
            chosen.extend(indices[np.argsort(-crowding(f[indices]),kind='stable')[:remaining]])
            break
    return pop[chosen],f[chosen]

def igd(f,reference):
    a=normalize(reference); b=normalize(f)
    return float(np.sqrt(np.min(np.sum((a[:,None,:]-b[None,:,:])**2,axis=2),axis=1)).mean())

WEIGHTS=np.array([[1,0,0],[0,1,0],[0,0,1],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])

def run(seed,method,reference,budget=3600):
    if budget%180: raise ValueError('budget must be divisible by 180')
    rng=np.random.default_rng(seed); t=time.perf_counter(); trace=[]
    if method=='nsga2':
        pop=rng.uniform(0,1,(60,3)); f=objectives(pop); used=60
        trace.append(dict(evaluations=used,igd=igd(f[fronts(f)[0]],reference)))
        while used<budget:
            ranks,distances=rank_crowd(f); a=rng.integers(60,size=60); b=rng.integers(60,size=60)
            better=(ranks[a]<ranks[b])|((ranks[a]==ranks[b])&(distances[a]>distances[b]))
            parents=pop[np.where(better,a,b)]
            children=real_children(rng,parents,0,1,.08,1/3)
            cf=objectives(children); used+=len(children)
            pop,f=environmental(np.concatenate((pop,children)),np.concatenate((f,cf)),60)
            trace.append(dict(evaluations=used,igd=igd(f[fronts(f)[0]],reference)))
    else:
        # Each scalarization retains its final population. Their nondominated union is the output.
        allpop=[]; allf=[]; used=0
        for weight in WEIGHTS:
            pop=rng.uniform(0,1,(30,3)); f=objectives(pop); used+=30
            for _ in range(budget//6//30-1):
                scores=normalize(f)@weight
                children=real_children(rng,pop[tournament(rng,scores,30)],0,1,.08,1/3)
                cf=objectives(children); used+=30
                combined=np.concatenate((pop,children)); combinedf=np.concatenate((f,cf))
                chosen=np.argsort(normalize(combinedf)@weight,kind='stable')[:30]; pop=combined[chosen]; f=combinedf[chosen]
            allpop.extend(pop); allf.extend(f)
        pop=np.array(allpop); f=np.array(allf)
    unique=np.unique(f,axis=0,return_index=True)[1]; pop=pop[unique]; f=f[unique]
    nd=fronts(f)[0]; pop,f=pop[nd],f[nd]
    row=dict(seed=seed,method=method,igd=igd(f,reference),nondominated=len(f),evaluations=used,seconds=time.perf_counter()-t)
    return row,trace,pop,f

def experiments(runs=20,budget=3600):
    root=folders('lab3'); grid=np.stack(np.meshgrid(*([np.linspace(0,1,11)]*3),indexing='ij'),axis=-1).reshape(-1,3)
    gf=objectives(grid); ref=gf[fronts(gf)[0]]
    save_csv(root/'data/reference_front.csv',[dict(good=-f[0],energy=f[1],reject=f[2]) for f in ref])
    save_json(root/'configs/experiment.json',dict(**IDENTITY,track='A (working choice; assignment rule unspecified)',runs=runs,seeds=list(range(3000,3000+runs)),budget=budget,nsga_population=60,weighted_population=30,weights=WEIGHTS,mutation_sigma=.08,mutation_probability=1/3,crossover='BLX-alpha .3; probability .9',normalization_scale=SCALE,normalization_offset=OFFSET,reference='nondominated 11x11x11 grid, approximate, independent of runs'))
    rows=[]; traces=[]; solutions=[]; plotted={}
    for method in ('nsga2','weighted_sum'):
        for seed in range(3000,3000+runs):
            row,trace,x,f=run(seed,method,ref,budget); rows.append(row)
            traces.extend(dict(method=method,seed=seed,**r) for r in trace)
            solutions.extend(dict(method=method,seed=seed,t=z[0],v=z[1],q=z[2],good=-val[0],energy=val[1],reject=val[2]) for z,val in zip(x,f))
            if seed==3000: plotted[method]=(x,f)
    save_csv(root/'results/runs.csv',rows); save_csv(root/'results/history.csv',traces); save_csv(root/'results/fronts.csv',solutions)
    save_json(root/'results/summary.json',{m:stats([r['igd'] for r in rows if r['method']==m]) for m in plotted})
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(i,j) in zip(axes,[(0,1),(0,2),(1,2)]):
        display=ref.copy(); display[:,0]*=-1; ax.scatter(display[:,i],display[:,j],s=6,c='lightgray',label='Reference grid')
        for method,(_,f) in plotted.items():
            display=f.copy(); display[:,0]*=-1
            ax.scatter(display[:,i],display[:,j],s=16,label=method,alpha=.75)
        labels=['Good output','Energy','Reject output']; ax.set(xlabel=labels[i],ylabel=labels[j]); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); fig.suptitle('Seed 3000: nondominated sets, not a proof of optimality'); fig.tight_layout(); fig.savefig(root/'figures/pareto.png',dpi=150); plt.close(fig)
    x,f=plotted['nsga2']; z=normalize(f)
    selections={'productive':int(f[:,0].argmin()),'energy_saving':int(f[:,1].argmin()),'balanced':int(np.linalg.norm(z-z.min(axis=0),axis=1).argmin())}
    save_json(root/'results/representatives.json',{name:dict(x=x[i],good=-f[i,0],energy=f[i,1],reject=f[i,2]) for name,i in selections.items()})
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([[r['igd'] for r in rows if r['method']==m] for m in plotted],tick_labels=list(plotted)); ax.set(ylabel='IGD to independent grid reference (lower is better)'); fig.tight_layout(); fig.savefig(root/'figures/igd.png',dpi=150); plt.close(fig)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=20); p.add_argument('--budget',type=int,default=3600); a=p.parse_args(); experiments(a.runs,a.budget)
