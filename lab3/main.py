from common import *

def model(d,u,demand,multiplier=1):
    m=len(u);B=np.zeros((d["n"],m))
    for k,(a,b) in enumerate(d["edges"]):B[a,k]-=1;B[b,k]+=1
    E=np.hstack([B,np.zeros_like(B)]);h=np.zeros(d["n"]);h[d["source"]]=-demand;h[d["sink"]]=demand
    # Both f<=u and f<=M*y are present, so large M never removes physical capacity.
    A=np.hstack([np.eye(m),-np.diag(u*multiplier)])
    c=np.r_[d["unit_cost"],d["fixed_cost"]].astype(float);lo=np.zeros(2*m);hi=np.r_[u,np.ones(m)]
    return c,A,np.zeros(m),E,h,lo,hi

def solve(d,u,demand,relax=False,multiplier=1):
    c,A,b,E,h,lo,hi=model(d,u,demand,multiplier);m=len(u);start=time.perf_counter()
    if relax:r=solve_lp(c,A,b,E,h,list(zip(lo,hi)))
    else:r=milp(c,integrality=np.r_[np.zeros(m),np.ones(m)],bounds=Bounds(lo,hi),constraints=[LinearConstraint(A,-np.inf,b),LinearConstraint(E,h,h)],options={"mip_rel_gap":0.0,"time_limit":60,"disp":True})
    sec=time.perf_counter()-start;chk=check_lp(r.x,c,A,b,E,h,lo,hi)
    if r.x is not None and not relax:chk["integer_error"]=float(np.max(abs(r.x[m:]-np.round(r.x[m:]))));chk["valid"]=chk["valid"] and chk["integer_error"]<=TOL
    return r,sec,chk

def greedy(d,u,demand):
    m=len(u);f=np.zeros(m);y=np.zeros(m);G=nx.DiGraph();idx={tuple(e):k for k,e in enumerate(d["edges"])};left=demand
    while left>TOL:
        G.clear();G.add_nodes_from(range(d["n"]))
        for k,(a,b) in enumerate(d["edges"]):
            if u[k]-f[k]>TOL:G.add_edge(a,b,weight=d["unit_cost"][k]+(0 if y[k] else d["fixed_cost"][k]/max(1,min(left,u[k]-f[k]))))
        try:p=nx.shortest_path(G,d["source"],d["sink"],weight="weight")
        except nx.NetworkXNoPath:return None
        es=[idx[a,b] for a,b in zip(p,p[1:])];amount=min(left,min(u[es]-f[es]));f[es]+=amount;y[es]=1;left-=amount
    return np.r_[f,y]

def scale_instance(n,seed):
    rng=np.random.default_rng(seed);edges=[]
    for i in range(n-1):edges.append([i,i+1])
    for i in range(n-2):edges.append([i,i+2])
    for i in range(n-3):
        if rng.random()<.6:edges.append([i,i+3])
    m=len(edges)
    return {"n":n,"source":0,"sink":n-1,"edges":edges,"capacity":rng.integers(18,41,m).tolist(),"unit_cost":rng.integers(1,9,m).tolist(),"fixed_cost":rng.integers(30,151,m).tolist(),"demand":24}

def main():
    metadata();d=json.loads((ROOT/"data/input.json").read_text());u=np.array(d["capacity"],dtype=float);m=len(u)
    rows=[];checks={}
    for name,cap,dem in [("base",u,d["demand"]),("deficit",u*.75,d["demand"]),("stress",u*.9,d["demand"]*1.5)]:
        lp,lpt,lc=solve(d,cap,dem,True);r,sec,chk=solve(d,cap,dem);checks[name]={"lp":lc,"milp":chk};c,A,b,E,h,lo,hi=model(d,cap,dem);start=time.perf_counter();gx=greedy(d,cap,dem);gt=time.perf_counter()-start
        gchk=check_lp(gx,c,A,b,E,h,lo,hi)
        if gx is not None:assert gchk["valid"]
        rows.append({"scenario":name,"status":r.message,"status_code":r.status,"lp_cost":lp.fun,"milp_cost":r.fun,"integrality_gap_percent":None if r.fun is None else 100*(r.fun-lp.fun)/r.fun,"mip_gap":getattr(r,"mip_gap",None),"nodes":getattr(r,"mip_node_count",None),"seconds":sec,"lp_seconds":lpt,"greedy_cost":None if gx is None else c@gx,"greedy_gap_percent":None if gx is None or r.fun is None else 100*(c@gx-r.fun)/r.fun,"greedy_seconds":gt,"selected":None if r.x is None else [k+1 for k in range(m) if r.x[m+k]>.5]})
        checks[name]["greedy"]=gchk
        if r.x is not None:
            pd.DataFrame({"edge":range(1,m+1),"from":[e[0] for e in d["edges"]],"to":[e[1] for e in d["edges"]],"capacity":cap,"flow":r.x[:m],"build":np.round(r.x[m:]),"fixed_cost":d["fixed_cost"],"unit_cost":d["unit_cost"]}).to_csv(OUT/f"solution_{name}.csv",index=False)
            pd.DataFrame({"edge":range(1,m+1),"flow":lp.x[:m],"fractional_build":lp.x[m:]}).to_csv(OUT/f"relaxation_{name}.csv",index=False)
            network_plot(d["edges"],r.x[:m],cap,d["n"],name+" network design",OUT/f"network_{name}.png",r.x[m:])
    large=[]
    for factor in [1,1000]:
        lp,lt,lc=solve(d,u,d["demand"],True,factor);r,sec,chk=solve(d,u,d["demand"],False,factor)
        assert chk["valid"] and lc["valid"]
        large.append({"M_factor":factor,"LP":lp.fun,"MILP":r.fun,"gap_percent":100*(r.fun-lp.fun)/r.fun,"seconds":sec,"nodes":r.mip_node_count})
    pd.DataFrame(large).to_csv(OUT/"bigM.csv",index=False)
    scaling=[]
    for n in [10,20,40]:
        dd=scale_instance(n,10113+n);cap=np.array(dd["capacity"],float);r,sec,chk=solve(dd,cap,dd["demand"]);lp,lt,lc=solve(dd,cap,dd["demand"],True)
        assert r.status in [0,1] and chk["valid"]
        scaling.append({"vertices":n,"binary_variables":len(cap),"seconds":sec,"mip_gap":r.mip_gap,"integrality_gap_percent":100*(r.fun-lp.fun)/r.fun,"nodes":r.mip_node_count})
        save_json(f"scale_{n}_data.json",dd)
    pd.DataFrame(scaling).to_csv(OUT/"scaling.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5));axs[0].plot([z["binary_variables"] for z in scaling],[z["seconds"] for z in scaling],"o-");axs[0].set_ylabel("Solve time s");axs[1].plot([z["binary_variables"] for z in scaling],[z["integrality_gap_percent"] for z in scaling],"o-");axs[1].set_ylabel("LP integrality gap %")
    for ax in axs:ax.set_xlabel("Binary variables")
    fig.tight_layout();fig.savefig(OUT/"scaling.png",dpi=170);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/"scenarios.csv",index=False);save_json("verification.json",checks);print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":main()
