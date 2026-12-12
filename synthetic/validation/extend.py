"""Post hoc extension restricted to all 32 mixed, double-head pairs at n=120.
Original records never overwritten. Run as python extend.py [--check]."""
from extended_verify import verify
from summarize import x,agg
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,random
def handle(k):
 import verify as v
 r=json.load(open('results/'+k.replace('/','-')+'.json'));a=r['avg']
 assert r['n']==120 and r['tail']=='1/2' and r['head']=='1'
 seed=v.seed_for(v.seed_for(2026121207,'confirmation'),f"factorial_120_{r['rep']}")
 c=v.controlled_case(120,4,r['density'],r['tail'],r['head'],r['renewal'],seed,'4')
 for i,w in enumerate(c['snapshots']):
  for j,e in enumerate(w):e['parameter']=f'ind_{i}_{j}'
 c=v.average(v.validate(c));path=Path('extended')/(k.replace('/','-')+'.json')
 if '--check' not in sys.argv:
  from refine import extra,lower,moddata
  p=a['witness']
  if a['upper']>a['lower']:
   d=set(lower(c,7)[0]);data=moddata(c['snapshots'][0])
   order=sorted(set(range(120))-d);random.Random(3340).shuffle(order)
   for add,depth in [(0,60),(1,48),(2,36),(4,36)]:
    b=d|set(order[:add])
    if len(b)>=len(p['D']):continue
    z=sorted(b|set(extra(120,data,b,depth,3)))
    if len(z)<len(p['D']):p=dict(D=z,kind='pull',seedD=sorted(b),depth=depth,trials=3)
  path.write_text(json.dumps(p))
 a['witness']=json.loads(path.read_text());assert len(a['witness']['D'])<=a['upper'];a['upper']=len(a['witness']['D'])
 verify(c,a);return a['upper']
if __name__=='__main__':
 y=x[(x.n==120)&(x.group=='1/2 1')].copy();assert len(y)==32
 Path('extended').mkdir(exist_ok=True)
 with ProcessPoolExecutor(6) as ex:y['new_upper']=list(ex.map(handle,y.base))
 y['new_dmax']=y.new_upper-y.sw_lower
 print(y[['dmin','dmax','new_dmax']].sum());print((y.new_dmax<0).sum())
 y.to_csv('extended.csv',index=False)
