"""Independent check of 640 transported minors by integer arithmetic."""
from verify import *
import ctypes as ct
lib=ct.CDLL('./integer.so')
lib.certify.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]*2
assert __debug__ and ct.sizeof(ct.c_long)==8
def test(path):
 r=json.load(open(path));w=r['sw']['witness']
 if w['kind']!='transport':return 0
 n=r['n'];seed=seed_for(seed_for(2026121207,'confirmation'),f"factorial_{n}_{r['rep']}")
 c=controlled_case(n,4,r['density'],r['tail'],r['head'],r['renewal'],seed,'4')
 A=np.zeros((4,n,n),np.int32);B=np.zeros_like(A,dtype=np.int64)
 for k,win in enumerate(c['snapshots']):
  for e in win:
   if len(e['tail'])==1:
    t=e['tail'][0]
    for h in e['head']:A[k,h,t]+=int(e['gain'])
 ids=w['columns'];assert len(set(ids))==n
 jj={v:h for h,v in enumerate(ids)};off=0;used=0
 for k in reversed(range(4)):
  X=np.eye(n,dtype=np.int64)
  for _ in range(15):
   for j in np.flatnonzero(X.any(axis=0)):
    if off in jj:
     assert j in w['D'];B[k,:,jj[off]]=X[:,j];used+=1
    off+=1
   if int(X.max())*max(1,int(A[k].sum(1).max()))>=2**52:break
   X=A[k]@X
 assert used==n and B.min()>=0
 Y=B[0].astype(float)
 for k in (1,2,3):Y=la.expm(A[k].astype(float))@Y+B[k]
 scale=np.maximum(0,np.frexp(abs(Y).max(0))[1]).astype(np.int32)
 Y=Y*np.exp2(-scale.astype(float))
 bits=100
 q=(ct.c_char_p*(n*n))(*[str(round(float(v)*2**bits)).encode() for v in la.inv(Y).flat])
 assert lib.certify(n,A.ctypes.data,B.ctypes.data,q,scale.ctypes.data,bits,144)==1,path
 return 1
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:
  total=sum(pool.map(test,sorted(Path('results').glob('*.json'))))
  assert total==768;print('Integer replay:',total)
