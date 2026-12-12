"""Run in this directory with PYTHONPATH pointing to v43. Labels are zero based."""
import ctypes as ct, itertools, random, csv,json,os,time,sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import scipy.linalg as la
from e16.model import Budget,ResourceLimit,dynamic_hash,seed_for,validate
from e16.algebra import mandatory
from e16.story_networks import controlled_case,average,integrated_terms
from e16.activation_minimum import _hitting_excludes,_closure
from e16.verified_interval import Iv,expm_iv,neumann_worst
lib=ct.CDLL('./fast.so')
ptr=ct.c_void_p
lib.traps.argtypes=[ct.c_int]*3+[ptr,ct.c_int,ptr]
lib.closure.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ct.c_int,ptr]
def plan():
 for n,r,d,t,h,u in itertools.product([20,30,50,75,100,120],range(8),['1/2','1'],['0','1/2','1'],['0','1'],['1/2','1']):
  yield dict(base=f'factorial_{n}_{r}_{d}_{t}_{h}_{u}',n=n,rep=r,density=d,tail=t,head=h,renewal=u)
def models(x):
 seed=seed_for(seed_for(2026121207,'confirmation'),f"factorial_{x['n']}_{x['rep']}")
 c=controlled_case(x['n'],4,x['density'],x['tail'],x['head'],x['renewal'],seed,'4')
 for k,w in enumerate(c['snapshots']):
  for j,e in enumerate(w):e['parameter']=f'ind_{k}_{j}'
 c=validate(c);a=average(c)
 assert integrated_terms(a)==integrated_terms(c) and a['durations']==['4'] and c['durations']==['1']*4
 return a,c
def mask(S):return sum(1<<int(i) for i in S)
def indices(v):return list(map(int,np.flatnonzero(v)))
def incidence(c):
 cols={}
 for k,w in enumerate(c['snapshots']):
  for e in w:
   col=cols.setdefault((k,tuple(e['tail'])),{})
   z=4*F(e['gain']);assert z.denominator==1
   for i in e['head']:col[i]=col.get(i,0)+int(z)
 return list(cols.values())
def pivots(cols,order):
 # Fraction-free sparse column elimination over Q.
 rank={v:i for i,v in enumerate(order)};basis={}
 for x in cols:
  u=x.copy()
  while u:
   i=min(u,key=rank.get)
   if i not in basis:
    basis[i]=u;break
   b=basis[i];p,q=b[i],u[i]
   u={k:r for k in u.keys()|b.keys() if (r:=p*u.get(k,0)-q*b.get(k,0))}
   if u and max(abs(y) for y in u.values())>10**10:
    import math
    den=math.gcd(*u.values());u={k:y//den for k,y in u.items()}
 return set(basis)
def lower(c,reps):
 n=c['n'];w=c['snapshots'];must=mandatory(c)
 data=np.array([[k,e['tail'][0],e['tail'][-1],e['head'][0],e['head'][-1]] for k,s in enumerate(w) for e in s],np.int32)
 out=np.zeros((n*reps+1,n),np.uint8)
 ct0=lib.traps(n,len(w),len(data),data.ctypes.data,reps,out.ctypes.data)
 cuts=[mask(indices(v)) for v in out[1:ct0+1]]
 d=indices(out[0]);lb=len(must);b=Budget(operations=180000)
 try:
  while lb<len(d) and _hitting_excludes(mask(must),cuts,lb,b):lb+=1
 except ResourceLimit:pass
 return d,lb,cuts
def moddata(w):
 return np.array([[e['tail'][0],e['tail'][1] if len(e['tail'])==2 else -1,h,int(4*F(e['gain']))] for e in w for h in e['head']],np.int32)
def missing(n,data,D):
 dr=np.array(sorted(D),np.int32);miss=np.zeros(n,np.int32)
 q=lib.closure(n,len(data),data.ctypes.data,dr.ctypes.data,len(dr),miss.ctypes.data)
 return list(map(int,miss[:q]))
def modsearch(c,d,lb,cols):
 n=c['n'];V=set(range(n));result=sorted(V);rng=random.Random(304)
 for k,w in enumerate(c['snapshots']):
  data=moddata(w);order=list(range(n));must=V-set(map(int,data[:,2]))
  trials=[set(d)|must,must]
  for i in range(6 if len(c['snapshots'])==1 else 1):
   rng.shuffle(order)
   trials.append(V-pivots(cols,order)|must)
  for z in trials:
   if len(z)>=len(result):continue
   z=z|set(missing(n,data,z))
   if len(z)<len(result):
    for j in rng.sample(sorted(z-must),len(z-must)):
     if len(z)==lb:break
     if not missing(n,data,z-{j}):z.remove(j)
    result=sorted(z);win=k
    if len(result)==lb:break
  if len(result)==lb:break
 return dict(D=result,kind='local',k=locals().get('win',0))
def blocks(c):
 n=c['n'];I=np.eye(n);p=Iv.of(I);boxes=[];owners=[]
 for k in reversed(range(4)):
  a=np.zeros((n,n))
  for e in c['snapshots'][k]:
   if len(e['tail'])==1:
    assert F(e['gain']).denominator==1
    for h in e['head']:a[h,e['tail'][0]]+=int(e['gain'])
  y=I
  for j in range(15):
   ix=np.flatnonzero(y.any(axis=0))
   if not len(ix):break
   if j==0:boxes.append(p)
   else:boxes.append(p.mul(Iv.of(y[:,ix])))
   owners.extend(ix)
   if y.max()*max(1,a.sum(1).max())>=2**52:break
   y=a@y
  if k and a.any():p=p.mul(expm_iv(a,1))
 lo=np.hstack([x.lo for x in boxes]);hi=np.hstack([x.hi for x in boxes])
 scale=np.maximum(1.,np.maximum(abs(lo),abs(hi)).max(0))
 mid=(lo+hi)*.5/scale
 return mid,lo,hi,np.array(owners)
def orth(x):
 q,r,_=la.qr(x,pivoting=True,mode='economic')
 return q[:,:np.count_nonzero(abs(np.diag(r))>1e-9)]
def linear(c,d,lb):
 n=c['n'];mid,lo,hi,own=blocks(c);v=set(range(n));must=mandatory(c)
 bs=[orth(mid[:,own==i]) for i in range(n)]
 def greedy(D):
  q=orth(mid[:,np.isin(own,list(D))]);chosen=set(D)
  while q.shape[1]<n:
   residual=[(i,bs[i]-q@(q.T@bs[i])) for i in sorted(v-chosen)]
   if not residual:break
   idx,mat=max(residual,key=lambda p:np.sum(p[1]**2))
   chosen.add(idx);q=orth(np.hstack([q,bs[idx]]))
  return chosen
 def test(D):
  ix=np.flatnonzero(np.isin(own,list(D)))
  if len(ix)<n:return None
  _,r,j=la.qr(mid[:,ix],pivoting=True,mode='economic');j=ix[j[:n]]
  if abs(r[n-1,n-1])<1e-14:return None
  try:
   fac=np.exp2(-np.frexp(np.maximum(abs(lo[:,j]),abs(hi[:,j])).max(0))[1].astype(float))
   low=np.nextafter(lo[:,j]*fac,-np.inf);high=np.nextafter(hi[:,j]*fac,np.inf)
   inv=la.inv((low+high)*.5)
   res=neumann_worst(inv,low,high)
   if res<1:return dict(D=sorted(D),kind='transport',columns=list(map(int,j)),res=res)
  except (ValueError,OverflowError,la.LinAlgError):pass
 best=dict(D=sorted(v),kind='direct')
 for init in (must,set(d)):
  z=greedy(init)
  for _ in range(n+1):
   rec=test(z)
   if rec:
    for i in sorted(z-must,reverse=True):
     if len(z)<=lb:break
     better=test(z-{i})
     if better:z.remove(i);rec=better
    if len(z)<len(best['D']):best=rec
    break
   if z==v:break
   q,r,order=la.qr(mid[:,np.isin(own,list(z))].T,mode='economic',pivoting=True)
   z.add(next(int(i) for i in order[::-1] if i not in z))
  if len(best['D'])==lb:break
 return best
def solve(c):
 n=c['n'];start=time.monotonic()
 cols=incidence(c);il=n-len(pivots(cols,range(n)))
 d,al,cuts=lower(c,12 if n<=50 else 7)
 lb=max(1,al,il)
 if len(c['snapshots'])==1 or all(len(e['tail'])==2 for w in c['snapshots'] for e in w):upper=modsearch(c,d,lb,cols)
 else:upper=linear(c,d,lb)
 assert lb<=len(upper['D'])
 return dict(sha=dynamic_hash(c),lower=lb,upper=len(upper['D']),inc_lb=il,act_lb=al,cuts=cuts,witness=upper,sec=time.monotonic()-start)
def run(x):
 f=Path('results')/(x['base'].replace('/','-')+'.json')
 if f.exists():return
 a,c=models(x)
 rec=dict(**x,scope='point',avg=solve(a),sw=solve(c))
 p=f.with_suffix('.tmp');p.write_text(json.dumps(rec));p.replace(f)
if __name__=='__main__':
 Path('results').mkdir(exist_ok=True)
 jobs=list(plan());random.Random(200).shuffle(jobs)
 with ProcessPoolExecutor(7) as ex:
  for i,_ in enumerate(ex.map(run,jobs)):
   if i%40==0:print(i,flush=True)
