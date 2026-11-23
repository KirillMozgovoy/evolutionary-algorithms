"""Small shared utilities; no external optimization packages."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
IDENTITY = dict(name='Мозговой Кирилл', group='Б24-517', N=13, Q=1, Y=26, V=15)

def folders(lab):
    root = ROOT / lab
    for name in ('data', 'configs', 'results', 'figures'):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.generic): return obj.item()
        raise TypeError(type(obj).__name__)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding='utf-8')

def save_csv(path, rows):
    if not rows: return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def stats(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), minimum=float(x.min()), mean=float(x.mean()), median=float(np.median(x)),
                std=float(x.std(ddof=1)) if len(x)>1 else 0., maximum=float(x.max()))

def tournament(rng, scores, count, size=3):
    indices = rng.integers(len(scores), size=(count, size))
    return indices[np.arange(count), np.argmin(np.asarray(scores)[indices], axis=1)]

def real_children(rng, parents, lower, upper, sigma, pm, pc=.9):
    a, b = parents[::2].copy(), parents[1::2].copy()
    alpha = rng.uniform(-.3, 1.3, size=a.shape)
    crossed = rng.random((len(a), 1)) < pc
    c = np.where(crossed, alpha*a + (1-alpha)*b, a)
    d = np.where(crossed, alpha*b + (1-alpha)*a, b)
    offspring = np.empty_like(parents); offspring[::2]=c; offspring[1::2]=d
    offspring += (rng.random(offspring.shape)<pm)*rng.normal(0,sigma,size=offspring.shape)
    return np.clip(offspring,lower,upper)

def plot_curves(path, curves, xlabel='Fitness evaluations', ylabel='Best objective', log=False):
    fig, ax = plt.subplots(figsize=(8,4.8))
    for name, (xs, values) in curves.items():
        a=np.asarray(values)
        ax.plot(xs, a.mean(axis=0), label=name)
        ax.fill_between(xs,a.min(axis=0),a.max(axis=0),alpha=.15)
    if log: ax.set_yscale('log')
    ax.set(xlabel=xlabel, ylabel=ylabel); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def flowchart(path, labels):
    fig, ax=plt.subplots(figsize=(7, max(4,len(labels)*.72)))
    ax.set(xlim=(0,1),ylim=(0,len(labels))); ax.axis('off')
    for i,label in enumerate(labels):
        y=len(labels)-i-.5
        ax.text(.5,y,label,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.5',fc='#edf4fa',ec='#2876a0'))
        if i<len(labels)-1: ax.annotate('',xy=(.5,y-.68),xytext=(.5,y-.3),arrowprops=dict(arrowstyle='->'))
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)
