from pathlib import Path
import json, sys, platform, time, contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
import networkx as nx
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
TOL=1e-7

def save_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)),encoding="utf-8")

def metadata():
    # Remove only generated numeric/figure outputs; preserve the active solver log.
    for generated in OUT.iterdir():
        if generated.is_file() and generated.suffix in {".csv",".json",".png"}:
            generated.unlink()
    from scipy.optimize._highspy import _core
    save_json("environment.json",{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,"networkx":nx.__version__,"scipy_highs":".".join(str(getattr(_core,"HIGHS_VERSION_"+part)) for part in ["MAJOR","MINOR","PATCH"]),"seed":10113})

def solve_lp(c,A=None,b=None,E=None,h=None,bounds=(0,None),method="highs-ds",log=False):
    return linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=h,bounds=bounds,method=method,options={"disp":log})

def check_lp(x,c,A=None,b=None,E=None,h=None,lower=None,upper=None):
    if x is None:return {"checked":False}
    x=np.asarray(x);lower=np.zeros_like(x) if lower is None else lower
    violations=[float(np.max(np.maximum(lower-x,0)))]
    if upper is not None:violations.append(float(np.max(np.maximum(x-upper,0))))
    if A is not None:violations.append(float(np.max(np.maximum(A@x-b,0))))
    if E is not None and len(E):violations.append(float(np.max(np.abs(E@x-h))))
    err=max(violations)
    return {"checked":True,"valid":err<=TOL,"max_violation":err,"objective_recomputed":float(c@x)}

def network_plot(edges,flows,caps,n,title,path,selected=None):
    G=nx.DiGraph();G.add_nodes_from(range(n));G.add_edges_from(map(tuple,edges))
    # Reproducible layered positions, including all isolated candidate vertices.
    levels={0:0}
    for v in nx.topological_sort(G):
        if v not in levels:levels[v]=0
        for w in G.successors(v):levels[w]=max(levels.get(w,0),levels[v]+1)
    pos={}
    for lev in sorted(set(levels.values())):
        nodes=[v for v in range(n) if levels[v]==lev]
        for k,v in enumerate(nodes):pos[v]=(lev,-k+(len(nodes)-1)/2)
    fig,ax=plt.subplots(figsize=(11,5))
    colors=["#196a96" if selected is None or selected[k]>.5 else "#c4c4c4" for k in range(len(edges))]
    nx.draw_networkx(G,pos,ax=ax,node_color="#e8f1f5",edge_color=colors,node_size=650,arrowsize=18,font_size=10)
    labels={(u,v):f"{flows[k]:.1f}/{caps[k]:.1f}" for k,(u,v) in enumerate(edges)}
    nx.draw_networkx_edge_labels(G,pos,edge_labels=labels,font_size=7,ax=ax,rotate=False,label_pos=.65)
    ax.set_xlim(-.45,max(levels.values())+.45);ax.set_ylim(min(y for x,y in pos.values())-.45,max(y for x,y in pos.values())+.45)
    ax.set_title(title+"   flow / capacity");ax.axis("off");fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)
