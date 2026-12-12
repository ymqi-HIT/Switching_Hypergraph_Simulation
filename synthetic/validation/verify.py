"""Read-only proof replay. No search code or compiled modules required."""
import numpy as np,scipy.linalg as la, sympy as sp
from sympy.polys.matrices import DomainMatrix
from fractions import Fraction as F
import json,itertools,os,csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from e16.model import seed_for,validate,dynamic_hash
from e16.story_networks import average,controlled_case,integrated_terms
from e16.verified_interval import Iv,expm_iv,neumann_worst
assert __debug__ and sp.isprime(1000003)
P=1000003
def basis(U):
 n=len(U);x=U.copy()%P;k=0
 for i in range(n):
  w=np.flatnonzero(x[i,k:])
  if not len(w):continue
  h=k+int(w[0]);x[:,[k,h]]=x[:,[h,k]]
  x[:,k]=(x[:,k]*pow(int(x[i,k]),-1,P))%P
  cols=k+1+np.flatnonzero(x[i,k+1:])
  x[:,cols]=(x[:,cols]-x[:,k,None]*x[i,cols])%P
  k+=1
  if k==n:break
 return x[:,:k]
def coeff(n,w):
 A=np.zeros((n,n),np.int64);q=[]
 for e in w:
  z=F(e['gain'])*4;assert z.denominator==1 and 1<=z<=12
  for h in e['head']:
   if len(e['tail'])==1:A[h,e['tail'][0]]+=int(z)
   else:q.append([*e['tail'],h,int(z)])
 return A,np.array(q,np.int64).reshape(-1,4).T
def sat(A,B):
 while B.shape[1]<len(A):
  Y=basis(np.c_[B,A@B%P])
  if Y.shape[1]==B.shape[1]:break
  B=Y
 return B
def local(n,w,D):
 A,(i,j,h,z)=coeff(n,w)
 B=np.eye(n,dtype=np.int64)[:,D]
 def H(x,y):
  out=np.zeros((n,y.shape[1]),np.int64)
  np.add.at(out,h,z[:,None]*(x[i,None]*y[j,:]+x[j,None]*y[i,:]))
  return out%P
 if len(i):
  while B.shape[1]<n:
   count=B.shape[1]
   for x in B.T:
    B=basis(np.c_[B,H(x,B)])
    if B.shape[1]==n:break
   if B.shape[1]==count:break
 Q=sat(A,B)
 if Q.shape[1]<n and len(i) and A.any():
  T=A@B%P
  for x,y in zip(B.T,T.T):
   Q=basis(np.c_[Q,(H(x,T)-H(y,B))%P])
   if Q.shape[1]==n:break
  Q=sat(A,Q)
 assert Q.shape[1]==n
def pull(n,w,D,proof):
 A,(i,j,h,z)=coeff(n,w)
 assert max(z)<=3 and len(z)<=800
 seed=proof['seedD'];assert set(seed)<=set(D) and len(set(seed))==len(seed)
 B=np.eye(n,dtype=np.int64)[:,D];R=proof['depth'];assert R<=36 and proof['trials']<=3
 for r in range(proof['trials']):
  u=np.zeros(n,np.int64)
  for d in seed:u[d]=1+((d+13)*(r+37)*7919+1123*d*d*(r+19))%(P-1)
  X=[np.zeros(n,np.int64)];W=[np.eye(n,dtype=np.int64)];J=[A]
  for k in range(R):
   dx=A@X[k]+(u if not k else 0)
   for l in range(1,k):np.add.at(dx,h,z*X[l][i]*X[k-l][j])
   x=(dx%P*pow(k+1,-1,P))%P
   X.append(x);M=np.zeros_like(A)
   np.add.at(M,(h,i),z*x[j]);np.add.at(M,(h,j),z*x[i])
   J.append(M%P)
   dW=-sum(W[l]@J[k-l] for l in range(k+1))
   W.append(dW%P*pow(k+1,-1,P)%P)
  B=basis(np.column_stack([B]+[V[:,seed] for V in W[1:]]))
  if B.shape[1]==n:return
 raise AssertionError('pullback rank')
def transport(c,D,proof):
 n=c['n'];idx=proof['columns'];assert len(set(idx))==len(idx)==n and min(idx)>=0
 # Independently index unscaled integer powers, then transport the selected columns.
 chosen={j:i for i,j in enumerate(idx)};lo=np.zeros((n,n));hi=lo.copy()
 p=Iv.of(np.eye(n));u=0
 for k in (3,2,1,0):
  A=coeff(n,c['snapshots'][k])[0];assert (A%4==0).all();A=A//4
  B=np.eye(n,dtype=np.int64);basis_cols=[];out=[]
  for _ in range(15):
   keep=np.flatnonzero(B.any(axis=0))
   if not len(keep):break
   for v in keep:
    if u in chosen:
     assert int(v) in D
     basis_cols.append(B[:,v]);out.append(chosen[u])
    u+=1
   if int(B.max())*max(1,int(A.sum(axis=1).max()))>=2**52:break
   B=A@B
  if out:
   V=p.mul(Iv.of(np.column_stack(basis_cols).astype(float)))
   lo[:,out]=V.lo;hi[:,out]=V.hi
  if k and A.any():p=p.mul(expm_iv(A.astype(float),1,order=20))
 assert max(idx)<u
 scale=np.exp2(-np.frexp(np.maximum(abs(lo),abs(hi)).max(0))[1].astype(float))
 l=np.nextafter(lo*scale,-np.inf);b=np.nextafter(hi*scale,np.inf)
 residual=neumann_worst(la.inv((b+l)/2),l,b)
 assert residual<1,residual
 return residual
def excluded(cuts,k):
 if k<0:return True
 if not cuts:return False
 used=0;t=0
 for cut in cuts:
  if not used&cut:used|=cut;t+=1
 if t>k:return True
 a=cuts[0]
 while a:
  b=a&-a;a^=b
  if not excluded([j for j in cuts if not j&b],k-1):return False
 return True
def verify(c,rec):
 assert dynamic_hash(c)==rec['sha'];n=c['n'];V=set(range(n));full=(1<<n)-1
 heads=set();columns={};rules=[]
 for k,w in enumerate(c['snapshots']):
  rules.append([])
  for e in w:
   t,h=e['tail'],e['head'];assert not set(t)&set(h) and len(t) in [1,2] and len(h) in [1,2]
   heads.update(h);rules[-1].append((sum(1<<v for v in t),sum(1<<v for v in h)))
   key=k,tuple(t)
   if key not in columns:columns[key]=len(columns)
 mat={}
 for k,w in enumerate(c['snapshots']):
  for e in w:
   for h in e['head']:
    k1=h,columns[k,tuple(e['tail'])];mat[k1]=mat.get(k1,0)+int(4*F(e['gain']))
 rank=DomainMatrix.from_Matrix(sp.SparseMatrix(n,len(columns),mat)).rank()
 assert rec['inc_lb']==n-rank
 must=V-heads;forced=sum(1<<v for v in must)
 cuts=rec['cuts']
 for cut in cuts:
  assert 0<cut<=full and not forced&cut
  active=full^cut
  for w in rules:
   old=-1
   while old!=active:
    old=active
    for t,h in w:
     if t&active==t:active|=h
  assert active!=full
 assert excluded(sorted(cuts,key=int.bit_count),rec['act_lb']-len(must)-1)
 assert rec['lower']==max(1,n-rank,rec['act_lb'])
 p=rec['witness'];D=p['D'];assert D==sorted(set(D)) and must<=set(D)<=V and rec['lower']<=len(D)==rec['upper']
 if p['kind']=='direct':assert len(D)==n
 elif p['kind']=='local':local(n,c['snapshots'][p['k']],D)
 elif p['kind']=='pull':assert len(rules)==1;pull(n,c['snapshots'][0],D,p)
 elif p['kind']=='transport':return transport(c,D,p)
 else:raise ValueError()
def one(job):
 n,r,d,t,h,u=job;key=f'factorial_{n}_{r}_{d}_{t}_{h}_{u}'
 z=json.load(open('results/'+key.replace('/','-')+'.json'))
 assert [z[j] for j in ('n','rep','density','tail','head','renewal','base','scope')]==[*job,key,'point']
 seed=seed_for(seed_for(2026121207,'confirmation'),f'factorial_{n}_{r}')
 c=controlled_case(n,4,d,t,h,u,seed,'4')
 for k,w in enumerate(c['snapshots']):
  for j,e in enumerate(w):e['parameter']=f'ind_{k}_{j}'
 c=validate(c);a=average(c)
 assert c['durations']==['1']*4 and a['durations']==['4'] and integrated_terms(a)==integrated_terms(c)
 row={k:v for k,v in z.items() if k not in ['avg','sw']}
 for tag,case in [('avg',a),('sw',c)]:
  w=z[tag];res=verify(case,w)
  for k in ('lower','upper','inc_lb','act_lb','sec','sha'):row[tag+'_'+k]=w[k]
  row[tag+'_test']=w['witness']['kind'];row[tag+'_residual']=res;row[tag+'_status']='verified'
 row['dmin']=z['avg']['lower']-z['sw']['upper'];row['dmax']=z['avg']['upper']-z['sw']['lower']
 return row
if __name__=='__main__':
 jobs=list(itertools.product([20,30,50,75,100,120],range(8),['1/2','1'],['0','1/2','1'],['0','1'],['1/2','1']))
 assert len(list(Path('results').glob('*.json')))==len(jobs)==1152
 with ProcessPoolExecutor(int(os.getenv('WORKERS','6'))) as ex,open('replay.tmp','w') as f:
  for k,v in enumerate(ex.map(one,jobs)):
   if not k:writer=csv.DictWriter(f,fieldnames=list(v));writer.writeheader()
   writer.writerow(v)
   if k%50==0:print(k,flush=True)
 os.replace('replay.tmp','pairs.csv')
