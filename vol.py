"""One idea: volume surge + VWAP on a high-volume day, ATR stop, no target, out at 15:15, max 1 trade per symbol per day.
MAIN rule, fixed before any result: 5-min candle volume >= 1.5x last 20 candles, volume of the day so far >= 1.5x its 20-day average at the same time,
close beyond VWAP with a candle in that direction, first such signal with entry 9:30-14:00, entry next open, stop 3 x ATR(14, 5-min). 27 nearby settings only show whether it is stable."""
import argparse,json,os
import numpy as np,pandas as pd,bt
from numba import njit
from math import erf
from multiprocessing import Pool
MAIN=(1.5,1.5,3.);VAR=[(a,b,c) for a in(1.5,2.,3.) for b in(1.,1.5,2.) for c in(2.,3.,4.)]
cdf=np.vectorize(lambda x:.5*(1+erf(x/2**.5)))
@njit
def run(ent,sd,dist,o,h,l,c,m,day,base):
    n=len(ent);r=np.zeros(n);w=np.zeros(n);k2=np.zeros(n,np.int64);N=len(c)
    for i in range(n):
        e=ent[i];s=sd[i];p=o[e];S=p-s*dist[i];k=e
        while True:
            if s*(o[k]-S)<=0:x=o[k];w[i]=1;break
            if (l[k]<=S) if s==1 else (h[k]>=S):x=S;w[i]=1;break
            if m[k]+base>=915 or k==N-1 or day[k+1]!=day[k]:x=c[k];break
            k+=1
        r[i]=s*(x/p-1)*100;k2[i]=k
    return r,w,k2
def bs(S,K,d,v,s):
    T=np.maximum(d/365,1/8760);q=v*np.sqrt(T);d1=(np.log(S/K)+(.07+.5*v*v)*T)/q
    return np.maximum(s*(S*cdf(s*d1)-K*np.exp(-.07*T)*cdf(s*(d1-q))),.5)
def option(p,x,hd,v,s):   # estimate: ATM, 15 days left, 1% bid/ask gap, charges; same model as the earlier tests
    st=np.maximum(1,np.round(p*.005));K=np.round(p*np.exp((.07+.5*v*v)*15/365)/st)*st;b=bs(p,K,15.,v,s)*1.005;e=bs(x,K,15-hd/375*365/252,v,s)*.995;r=e/b
    return (r-1-(40*1.18/17000+.0015*r+.0003553*1.18*(1+r)+.00003))*100
def one(j):
    sym,f,base=j;d=bt.load(f);o,h,l,c=(d[z].values.astype(float) for z in('open','high','low','close'));m=d.m.values.astype(np.int64);day=d.day.values.astype(np.int64)
    q=bt.candles(d,5,base);qo,qh,ql,qc=(q[z].values.astype(float) for z in('open','high','low','close'));v=q.volume.clip(lower=0).astype(float);qd=q.day.values.astype(np.int64)
    G=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'),O=('open','first'),date=('date','first'));bad=((G.O/G.C.shift()-1).abs()>.2).rolling(20,min_periods=1).max().fillna(0).values>0;bad[:21]=True
    iv=(np.log(G.C).diff().rolling(20,min_periods=10).std()*252**.5).clip(.14,.75).shift(1).fillna(.25).values;dates=np.array(G.date.tolist())
    cv=v.groupby(qd).cumsum();vw=(((q.high+q.low+q.close)/3*v).groupby(qd).cumsum()/cv.replace(0,np.nan)).ffill().values
    P=pd.DataFrame(dict(d=qd,m=q.m.values,cv=cv.values)).pivot(index='d',columns='m',values='cv').ffill(axis=1);A=P.rolling(20,min_periods=15).mean().shift(1).stack().reindex(pd.MultiIndex.from_arrays([qd,q.m.values])).values
    dv=cv.values/np.where(A>0,A,np.nan);sg=(v/v.rolling(20).mean().shift(1)).values;atr=bt.rma(bt.tr(qh,ql,qc),14)
    s=np.where((qc>vw)&(qc>qo),1,np.where((qc<vw)&(qc<qo),-1,0));key=day*1000+m;t=q.m.values+5;e=np.searchsorted(key,qd*1000+t);e2=np.minimum(e,len(key)-1)
    ok=(e<len(key))&(day[e2]==qd)&(m[e2]>=570)&(m[e2]<=840)&(m[e2]-t<5)&~bad[qd]&(s!=0)&(atr>0);R=[]
    rng=np.random.default_rng(abs(hash(sym))%2**32 if False else sum(map(ord,sym)))
    for a,b,k in VAR:
        i=np.flatnonzero(ok&(sg>=a)&(dv>=b));i=i[np.unique(qd[i],return_index=True)[1]]
        if not len(i):continue
        en=e2[i];r,w,x=run(en,s[i],k*atr[i],o,h,l,c,m,day,base);z=rng.choice([-1,1],len(i));rr=run(en,z,k*atr[i],o,h,l,c,m,day,base)[0];D=dict(sym=sym,a=a,b=b,k=k,date=dates[qd[i]],side=s[i],r=r,stop=w,rand=rr)
        if (a,b,k)==MAIN:p=o[en];D.update(entry_min=m[en],entry=p,exit_min=m[x]+(w==0)*base,exit=p*(1+s[i]*r/100),opt=option(p,p*(1+s[i]*r/100),(m[x]-m[en]).astype(float),iv[qd[i]],s[i]))
        R.append(pd.DataFrame(D))
    return pd.concat(R) if R else None
def line(t,n,c=.1):
    x=t.r-c;D=x.groupby(t.date).agg(['sum','size']);mu=x.mean();u=D['sum']-mu*D['size'];se=(u@u)**.5/len(x);R=t.rand.mean()
    return f'{n:34s} n {len(t):7d} win {100*(x>0).mean():5.1f}% gross {t.r.mean():+.4f} net {mu:+.4f} t {mu/se:+.1f} coin-toss gross {R:+.4f} stop {100*t.stop.mean():.0f}% avg win {x[x>0].mean():.2f} avg loss {x[x<=0].mean():.2f}'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cache');a.add_argument('--files');a.add_argument('--out');A=a.parse_args();J=json.load(open(A.files));J=[(s,f'{A.cache}/{k}.parquet',1) for s,k in J.items() if os.path.exists(f'{A.cache}/{k}.parquet')]
    with Pool() as p:T=pd.concat([x for x in p.imap_unordered(one,J) if x is not None],ignore_index=True)
    cut='2025-06-30';ix=T.sym.isin(['NIFTY','BANKNIFTY','FINNIFTY','SENSEX']);is_=(T.a==MAIN[0])&(T.b==MAIN[1])&(T.k==MAIN[2]);M=T[is_&~ix]
    print('MAIN, STOCKS');print(line(M,'all'));print(line(M[M.date<cut],'first 3.5y'));print(line(M[M.date>=cut],'last 1.5y'))
    for y in sorted(M.date.str[:4].unique()):print(line(M[M.date.str[:4]==y],y))
    for s in(1,-1):print(line(M[M.side==s],'CE' if s==1 else 'PE'))
    print('option estimate %% per trade: all %.2f first %.2f last %.2f'%(M.opt.mean(),M[M.date<cut].opt.mean(),M[M.date>=cut].opt.mean()))
    if (is_&ix).any():
        print('MAIN, INDICES')
        for s,g in T[is_&ix].groupby('sym'):print(line(g,s),'opt %.2f'%g.opt.mean())
    g=M.assign(n=M.r-.1,l=M.date>=cut).pivot_table(index='sym',columns='l',values='n',aggfunc=['sum','size']);print('stocks',len(g),'profit first',(g['sum'][False]>0).sum(),'last',(g['sum'][True]>0).sum() if True in g['sum'] else '','both',((g['sum'][False]>0)&(g['sum'][True]>0)).sum() if True in g['sum'] else '')
    print('27 NEARBY SETTINGS, STOCKS (surge, day volume, ATR): net first / last')
    for v,g in T[~ix].groupby(['a','b','k']):
        f=g.date<cut;print(v,len(g),'gross %+.4f net %+.4f / %+.4f'%(g.r.mean(),g.r[f].mean()-.1,g.r[~f].mean()-.1))
    T[is_].drop(columns=['a','b','k']).to_parquet(A.out+'/vol_trades.parquet',index=False)
