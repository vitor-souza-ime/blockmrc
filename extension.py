# Additional descriptive analyses. Importing analysis runs the first eight plots and the statistical analysis.
from analysis import *
for i,f in enumerate(['burst','ghost']):
 t=df[df.fault==f].groupby(['level','method']).success.mean().unstack()*100
 print(t[['MRC',B,'ArrivalOnly','MotionOnly']])
 ax=new(2.85)
 for m,mk,col,lin in [('MRC','o',blue,'-'),('ArrivalOnly','^','#636363','--'),('MotionOnly','x',teal,':'),(B,'s',red,'-.')]:
  ax.plot(t.index,t[m],marker=mk,label=m,c=col,ls=lin,markerfacecolor='none')
 ax.set_xticks(t.index);ax.set_xlabel(f.title()+' severity');ax.set_ylabel('Success (%)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,fontsize=8,frameon=False)
 save(i+9)
for i,c in enumerate(['collision','false_arrival']):
 t=df.groupby(['multi','method'])[c].mean().unstack().loc[:,M].T*100
 print(t)
 ax=new(2.8);y=np.arange(8)
 ax.barh(y-.19,t.iloc[:,0],height=.36,color=blue,label='Static')
 ax.barh(y+.19,t.iloc[:,1],height=.36,color='#ca8359',label='Crossing',hatch='///',edgecolor='#643810',linewidth=.3)
 ax.set_yticks(y,M);ax.set_xlabel(['Collision episodes (%)','False arrivals (%)'][i]);ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
 save(11+i)
ax=new(2.8)
for m,col,ls in [('MRC',blue,'-'),('FixedSlow','#535353',':'),(B,red,'--')]:
 z=df[df.method==m].seconds.sort_values()
 print(m,z.quantile([.5,.9,.95,.99]).values)
 ax.step(z,np.arange(1,len(z)+1)/len(z),where='post',label=m,c=col,ls=ls)
ax.set(xlabel='Episode duration (s)',ylabel='Cumulative fraction',xlim=(0,25));ax.legend(frameon=False,loc='lower right');save(13)
ax=new(2.8)
for m,col,ls in [('MRC',blue,'-'),('MotionOnly',teal,':'),(B,red,'--')]:
 z=df[df.method==m].clearance_m.sort_values()
 print(m,z.quantile([.01,.05,.1,.5]).values,(z<.1).sum())
 ax.step(z,np.arange(1,len(z)+1)/len(z),where='post',label=m,c=col,ls=ls)
ax.set(xlabel='Minimum surface clearance (m)',ylabel='Cumulative fraction',xlim=(-.03,.85));ax.axvline(0,c='k',lw=.6);ax.legend(frameon=False,loc='lower right');save(14)
x=pivot('success')
for m in ['MRC','FixedSlow','ArrivalOnly','MotionOnly']:
 print(m,pd.crosstab(x[m],x[B]))
print(df[df.method.isin([B,'MRC'])].groupby(['method','multi'])[['success','false_arrival','collision','timeout']].sum())
