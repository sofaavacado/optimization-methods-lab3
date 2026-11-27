import csv, json, time, sys
from pathlib import Path
import numpy as np
from scipy.optimize import milp, linprog, Bounds, LinearConstraint
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 10015
TOL = 1e-7

def generate(n=12, m=20, seed=SEED):
    rng = np.random.default_rng(seed)
    A = np.zeros((m,n), int)
    for i in range(m):
        A[i, rng.choice(n, size=3, replace=False)] = 1
    # Ensure every candidate covers at least one district.
    for j in range(n):
        if not A[:,j].any(): A[rng.integers(m),j] = 1
    return {'seed':seed,'districts': [f'R{i+1:02}' for i in range(m)], 'towers':[f'T{j+1:02}' for j in range(n)], 'coverage':A.tolist(), 'cost':rng.integers(70,151,n).tolist()}

def load_data():
    return json.loads((ROOT/'data/variant2.json').read_text())

def build(data, available, form='strong', big=1, elastic=False):
    A=np.array(data['coverage']); m,n=A.shape; pairs=list(zip(*np.nonzero(A)))
    k=len(pairs); size=n+k+(m if elastic else 0)
    c=np.zeros(size); c[:n]=data['cost']
    if elastic: c[:n]=0; c[n+k:]=1
    rows=[]; lo=[]; hi=[]
    def add(entries,l=-np.inf,h=np.inf):
        row=np.zeros(size)
        for j,v in entries: row[j]=v
        rows.append(row); lo.append(l); hi.append(h)
    for i in range(m):
        entries=[(n+p,1) for p,(r,j) in enumerate(pairs) if r==i]
        if elastic: entries.append((n+k+i,1))
        add(entries,1,1)
    if form=='strong':
        for p,(i,j) in enumerate(pairs): add([(n+p,1),(j,-1)],h=0)
    else:
        for j in range(n):
            add([(n+p,1) for p,(i,t) in enumerate(pairs) if t==j]+[(j,-big*int(A[:,j].sum()))],h=0)
    upper=np.ones(size); upper[:n]=available
    integrality=np.zeros(size,int); integrality[:n]=1
    return c,np.array(rows),np.array(lo),np.array(hi),upper,integrality,pairs

def solve(data, available, form='strong', big=1, relax=False, elastic=False, log=True):
    c,A,l,u,upper,integ,pairs=build(data,available,form,big,elastic)
    print(f'\nSOLVE {form=} {big=} {relax=} {elastic=}, towers={len(available)}',flush=True)
    start=time.perf_counter()
    if relax:
        eq=l==u; r=linprog(c,A_ub=A[~eq],b_ub=u[~eq],A_eq=A[eq],b_eq=u[eq],bounds=list(zip(np.zeros(len(c)),upper)),method='highs-ds',options={'disp':log,'presolve':True})
    else:
        r=milp(c,integrality=integ,bounds=Bounds(np.zeros(len(c)),upper),constraints=LinearConstraint(A,l,u),options={'disp':log,'presolve':True,'mip_rel_gap':0.0,'time_limit':60})
    return r,time.perf_counter()-start,pairs

def verify(data, available, vector, pairs, objective, form='strong',big=1,relax=False,elastic=False):
    # Recompute from original district/candidate data, not solver matrices.
    A=np.array(data['coverage']); m,n=A.shape
    y=vector[:n]; x=np.zeros_like(A,dtype=float)
    for p,(i,j) in enumerate(pairs): x[i,j]=vector[n+p]
    s=vector[n+len(pairs):] if elastic else np.zeros(m)
    errors={'bounds':float(max(0,-vector.min(),(vector-1).max(),(y-available).max())), 'integrality':0. if relax else float(np.max(abs(y-np.round(y)))), 'coverage_balance':float(np.max(abs(x.sum(axis=1)+s-1))), 'forbidden_links':float(np.max(abs(x*(1-A)))), 'big_M':float(max(0,(x-y).max() if form=='strong' else (x.sum(axis=0)-big*A.sum(axis=0)*y).max())), 'objective':float(abs((s.sum() if elastic else np.dot(data['cost'],y))-objective))}
    errors['passed']=all(v<=TOL for v in errors.values()); return errors

def greedy(data, available):
    A=np.array(data['coverage']); cost=np.array(data['cost']); uncovered=set(range(len(A))); chosen=[]; start=time.perf_counter()
    while uncovered:
        candidates=[(len(uncovered.intersection(np.flatnonzero(A[:,j])))/cost[j],-j,j) for j in range(len(cost)) if available[j] and j not in chosen]
        if not candidates or max(candidates)[0]==0: return None,time.perf_counter()-start
        j=max(candidates)[2]; chosen.append(j); uncovered-=set(np.flatnonzero(A[:,j]))
    for j in chosen.copy():
        rest=[t for t in chosen if t!=j]
        if np.all(A[:,rest].sum(axis=1)>=1): chosen.remove(j)
    assert np.all(A[:,chosen].sum(axis=1)>=1) and np.all(available[chosen])
    return chosen,time.perf_counter()-start

def save_csv(name, rows):
    if not rows:return
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def names(data,y): return ';'.join(t for t,v in zip(data['towers'],y) if v>0.5)
def main():
    OUT.mkdir(exist_ok=True)
    data=load_data(); A=np.array(data['coverage']); m,n=A.shape; all_on=np.ones(n); checks={}; solutions=[]; assignments=[]; scenarios=[]
    def run(label,d,av,form='strong',big=1,relax=False,elastic=False):
        r,t,p=solve(d,av,form,big,relax,elastic); nn=len(av)
        row={'case':label,'status':int(r.status),'objective':None if r.fun is None else float(r.fun),'seconds':t,'mip_gap':getattr(r,'mip_gap',None),'nodes':getattr(r,'mip_node_count',None),'dual_bound':getattr(r,'mip_dual_bound',None),'selected':names(d,r.x[:nn]) if r.x is not None and not relax else ''}
        if r.x is not None:
            checks[label]=verify(d,av,r.x,p,r.fun,form,big,relax,elastic); assert checks[label]['passed'],(label,checks[label])
            if d is data:
                solutions.extend({'case':label,'tower':name,'y':float(v),'cost':cost} for name,v,cost in zip(d['towers'],r.x[:nn],d['cost']))
                assignments.extend({'case':label,'district':d['districts'][i],'tower':d['towers'][j],'x':float(r.x[nn+k])} for k,(i,j) in enumerate(p))
        return r,row
    base,b=run('base',data,all_on); lp,l=run('base_LP',data,all_on,relax=True)
    assert base.status==lp.status==0
    deficit=all_on.copy(); deficit[np.flatnonzero(base.x[:n]>.5)[0]]=0
    # Stress: regional outage disables every tower covering district R01.
    stress=deficit.copy(); stress[A[0]==1]=0
    scenarios.append(b|{'disabled':''})
    for label,av in [('deficit',deficit),('stress',stress)]:
        r,row=run(label,data,av); scenarios.append(row|{'disabled':names(data,1-av)})
    e,er=run('elastic_stress',data,stress,elastic=True)
    assert e.status==0
    slack=e.x[n+np.count_nonzero(A):]; save_csv('elastic.csv',[{'district':i,'minimum_uncovered':float(s)} for i,s in zip(data['districts'],slack)])
    forms=[]
    for form,big in [('strong',1),('aggregate',1),('aggregate',1000)]:
        rr,rl=run(f'{form}_{big}_LP',data,all_on,form,big,True)
        rm,ri=run(f'{form}_{big}_MILP',data,all_on,form,big)
        assert rr.status==rm.status==0 and abs(rm.fun-base.fun)<TOL
        forms.append({'form':form,'M_multiplier':big,'LP':rr.fun,'MILP':rm.fun,'integrality_gap_pct':100*(rm.fun-rr.fun)/rm.fun,'LP_seconds':rl['seconds'],'MILP_seconds':ri['seconds'],'nodes':ri['nodes'],'mip_gap':ri['mip_gap']})
    g,gt=greedy(data,all_on); gc=sum(data['cost'][j] for j in g)
    save_csv('heuristic.csv',[{'method':'greedy','cost':gc,'seconds':gt,'gap_pct':100*(gc-base.fun)/base.fun,'selected':';'.join(data['towers'][j] for j in g)},{'method':'MILP','cost':base.fun,'seconds':b['seconds'],'gap_pct':0,'selected':b['selected']}])
    scale=[]
    for nn in (10,20,40,80):
        for rep in range(3):
            d=generate(nn,round(nn*20/12),SEED+100*nn+rep); av=np.ones(nn)
            rr,rl=run(f'scale_{nn}_{rep}_LP',d,av,relax=True); rm,ri=run(f'scale_{nn}_{rep}_MILP',d,av)
            scale.append({'towers':nn,'districts':len(d['districts']),'repeat':rep,'seed':d['seed'],'LP':rr.fun,'MILP':rm.fun,'seconds':ri['seconds'],'LP_seconds':rl['seconds'],'status':ri['status'],'branch_gap':ri['mip_gap'],'integrality_gap_pct':100*(rm.fun-rr.fun)/rm.fun if rm.fun is not None else None})
    save_csv('scenarios.csv',scenarios);save_csv('formulations.csv',forms);save_csv('scale.csv',scale);save_csv('solutions.csv',solutions);save_csv('assignments.csv',assignments);(OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    fig,ax=plt.subplots(figsize=(9,6)); ax.imshow(A,cmap='Greys',aspect='auto');ax.set_xticks(range(n),data['towers']);ax.set_yticks(range(m),data['districts']);
    for j,v in enumerate(base.x[:n]):
        if v>.5: ax.get_xticklabels()[j].set_color('tab:green');ax.get_xticklabels()[j].set_fontweight('bold')
    ax.set_xlabel('Площадки');ax.set_ylabel('Районы');ax.set_title('Матрица покрытия\nЧёрный — доступная связь, зелёная подпись — выбранная вышка');fig.tight_layout();fig.savefig(OUT/'coverage.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4)); sizes=[10,20,40,80]
    for ax,key,title in zip(axes,['seconds','integrality_gap_pct'],['Время решения MILP, с (медиана)','Интегральный зазор, % (медиана)']):
        ax.plot(sizes,[np.median([r[key] for r in scale if r['towers']==s]) for s in sizes],marker='o');ax.set_xlabel('Число площадок');ax.set_title(title);ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(OUT/'scale.png',dpi=160);plt.close(fig)
    print('ALL CHECKS PASSED',flush=True)

if __name__=='__main__':
    if '--generate' in sys.argv: (ROOT/'data/variant2.json').write_text(json.dumps(generate(),indent=2))
    main()
