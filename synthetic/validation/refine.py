from sweep import *
lib.pull.argtypes=lib.closure.argtypes+[ct.c_int,ct.c_int]
def extra(n,data,D,depth,tries):
 d=np.array(sorted(D),np.int32);z=np.zeros(n,np.int32)
 k=lib.pull(n,len(data),data.ctypes.data,d.ctypes.data,len(d),z.ctypes.data,depth,tries)
 return list(map(int,z[:k]))
def refine(x):
 f=Path('results')/(x['base'].replace('/','-')+'.json')
 r=json.loads(f.read_text());a=r['avg']
 if x['tail']!='1/2' or a['lower']==a['upper'] or 'refined' in a:return
 c,_=models(x);n=x['n'];start=time.monotonic()
 d=set(lower(c,12 if n<=50 else 7)[0]);data=moddata(c['snapshots'][0])
 for dep,trials in [(18,2),(36,3)]:
  if a['lower']==a['upper']:break
  drop=extra(n,data,d,dep,trials);z=sorted(d|set(drop))
  if len(z)<a['upper']:
   a['upper']=len(z);a['witness']=dict(D=z,kind='pull',seedD=sorted(d),depth=dep,trials=trials)
  if not drop:break
 assert a['lower']<=a['upper']
 a['refined']=True;a['sec']+=time.monotonic()-start
 p=f.with_suffix('.tmp');p.write_text(json.dumps(r));p.replace(f)
if __name__=='__main__':
 with ProcessPoolExecutor(7) as ex:list(ex.map(refine,plan()))
