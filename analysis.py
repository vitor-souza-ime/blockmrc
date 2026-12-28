import numpy as np,pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
p=Path('paper');p.mkdir(exist_ok=True)
import sys
from zipfile import ZipFile
source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results.zip")
if source.suffix.lower() == ".zip":
    with ZipFile(source) as archive, archive.open("episodes.csv") as data:
        df = pd.read_csv(data)
else:
    df = pd.read_csv(source)
keys = ["fault", "level", "multi", "seed", "method"]
if len(df) != 53760 or df.duplicated(keys).any() or not np.isfinite(df.length_m).all() or (df.length_m <= 0).all():
    raise ValueError("Expected a complete FULL run with valid distances and unique episode keys.")
M=['KF','PDA','Median','FixedSlow','MRC','MotionOnly','ArrivalOnly','BlockMRC']
a=df.groupby('method').mean(numeric_only=True).loc[M]
print(a[['p95_ms','p99_ms','coverage95']])
k=['fault','level','seed','multi']
B='BlockMRC'
def pivot(c):return df.pivot(index=k,columns='method',values=c).astype(float)
rng=np.random.default_rng(871)
results=[]
for c in ['success','collision','false_arrival','timeout','seconds','length_m']:
 x=pivot(c)
 for m in M[:-1] if c=='success' else ['MRC']:
  d=x[B]-x[m];g=d.groupby(level=[0,1,2]).mean().values.reshape(28,120)
  sim=sum(rng.choice(t,(10000,120)).mean(1) for t in g)/28
  lo,hi=np.quantile(sim,[.025,.975])
  pv=np.nan
  if c not in ['seconds','length_m']:
   q=np.array([1.])
   for t in (abs(g.flatten())*2).astype(int):
    if t:q=np.convolve(q,[.5]+[0]*(t-1)+[.5])
   pv=q[abs(2*np.arange(len(q))-len(q)+1)>=abs(round(d.sum()))].sum()
  results.append([c,m,d.mean(),lo,hi,pv])
r=pd.DataFrame(results,columns=['metric','method','delta','low','high','p'])
o=r.p.dropna().sort_values()
r.loc[o.index,'holm']=(o*np.arange(len(o),0,-1)).cummax().clip(upper=1)
print(r.to_string(index=False));r.to_csv(p/'contrasts.csv',index=False)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.22})
blue='#164566';teal='#007568';red='#AE481F'
def new(h=2.45):return plt.subplots(figsize=(3.65,h),layout='constrained')[1]
def save(i):plt.savefig(p/f'g{i}.pdf');plt.close()
ax=new()
t=r[:7];ax.errorbar(t.delta*100,t.method,xerr=[(t.delta-t.low)*100,(t.high-t.delta)*100],fmt='o',c=blue,capsize=3);ax.axvline(0,c='k',lw=.8);ax.set_xlabel('BlockMRC success gain (pp)');save(1)
faults=['Burst','Clustered','Combined','False positive','Ghost','Latency','Mismatch','Noise','Nominal','Occlusion']
for i,c in enumerate(['success','collision','false_arrival']):
 x=pivot(c);y=(x[B]-x.MRC).groupby(level=0).sum()
 print(c,y.to_dict())
 ax=new(2.7);ax.barh(faults,y,color=[teal if v>0 else red for v in y]);ax.axvline(0,c='k',lw=.65)
 for j,v in enumerate(y):ax.text(v+(1 if v>=0 else -1),j,str(int(v)),ha='right' if v<0 else 'left',va='center',fontsize=8)
 ax.set_xlim(min(-2,y.min())-7,y.max()+8);ax.set_xlabel(['Net change in successes','Net change in collisions','Net change in false arrivals'][i]);save(i+2)
ax=new()
for m,mk,col in [('MRC','o',blue),('BlockMRC','s',red)]:
 v=df[(df.method==m)&(df.fault=='combined')].groupby('level').success.mean()*100
 print(v);ax.plot(v.index,v,marker=mk,label=m,c=col)
ax.set_xticks([.3,.6,.9]);ax.set_xlabel('Combined fault severity');ax.set_ylabel('Success (%)');ax.legend(frameon=False);save(5)
s=pivot('success');ok=(s.MRC*s[B])>0
for i,c in enumerate(['seconds','length_m']):
 ax=new(2.25);x=pivot(c)[ok];d=(x[B]-x.MRC).sort_values();print(c,d.describe(),d.quantile([.01,.99]))
 ax.plot(d,np.arange(1,len(d)+1)/len(d),color=blue,lw=2);ax.axvline(0,color=red,ls='--');ax.set_xlim(*d.quantile([.005,.995]));ax.set_xlabel('BlockMRC minus MRC '+['(s)','(m)'][i]);ax.set_ylabel('Cumulative fraction');save(i+6)
ax=new();ax.barh(M,a.coverage95*100,color=blue);ax.axvline(95,c=red,ls='--');ax.set_xlabel('Mean coverage (%)');ax.set_xlim(0,100);save(8)
print(df.groupby(['method','multi']).collision.sum())
