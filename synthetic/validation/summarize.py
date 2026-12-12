from fractions import Fraction as F
import pandas as pd, numpy as np,math
x=pd.read_csv('pairs.csv',dtype={'head':str,'tail':str,'density':str,'renewal':str})
assert len(x)==x.base.nunique()==1152 and (x.sw_status=='verified').all() and (x.avg_status=='verified').all()
x['group']=x['tail']+' '+x['head']
x['a']=x.avg_upper==x.avg_lower;x['s']=x.sw_upper==x.sw_lower
x['both']=x.a&x.s;x['plus']=x.dmin>0;x['minus']=x.dmax<0;x['tie']=(x.dmin==0)&(x.dmax==0)
x['resolved']=x.plus|x.minus|x.tie
x['inc']=x.avg_inc_lb>x.sw_upper;x['gate']=x.sw_act_lb>x.avg_upper
x['slackA']=x.avg_upper-x.avg_lower;x['slackS']=x.sw_upper-x.sw_lower
x['sec']=x.avg_sec+x.sw_sec
def agg(y):
 N=len(y)
 m=dict(N=N,**{k:int(y[k].sum()) for k in 'plus minus tie resolved a s both inc gate'.split()})
 for f,k in [(math.floor,'dmin'),(math.ceil,'dmax')]:
  m[k]=f(10000*sum(F(i,n) for i,n in zip(y[k],y.n))/N)/100
  m[k+'Net']=f(10000*int(np.sign(y[k]).sum())/N)/100
 for c in ('slackA','slackS'):m[c]=round((100*y[c]/y.n).mean(),2)
 m['p50']=round(y.sec.median(),4);m['p90']=round(y.sec.quantile(.9),4)
 return m
def table(y,keys):
 return pd.DataFrame([dict(zip(keys,i if isinstance(i,tuple) else [i]),**agg(z)) for i,z in y.groupby(keys,sort=False)])
if __name__=='__main__':
 print(agg(x))
 for keys,name in [(['group'],'groups'),(['n'],'sizes'),(['group','n'],'by_size'),(['group','density','renewal'],'by_design')]:
  z=table(x,keys);z.to_csv(name+'.csv',index=False)
  if len(keys)==1:print(z.to_string(index=False))
 z=table(x[x.rep!=0],['group']);z.to_csv('omit0.csv',index=False);print(z[['group','dmin','dmax']])
 for key,z in x.groupby('group'):
  l=[agg(z[~((z.n==n)&(z.rep==j))]) for n in x.n.unique() for j in range(8)]
  print(key,min(t['dmin'] for t in l),max(t['dmax'] for t in l))
