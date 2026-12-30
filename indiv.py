"""One individual strategy per symbol for the NIFTY 50 companies and NIFTY, BANKNIFTY, FINNIFTY.
192 entry rules x 4 exits x day-volume filter on/off. Picked ONLY on data before 30 Jun 2025, then checked on later data the pick never saw.
Pick = highest t-value of net result with at least 70 trades (20 a year). Verdict PASS = later net > 0 with 20+ later trades."""
import argparse,json,os
import numpy as np,pandas as pd,bt
from multiprocessing import Pool
CUT='2025-06-30';C=.1
EX={'E1':('fixed',.4,.8),'E2':('fixed',.8,1.6),'E3':('atr',3.,0.),'E4':('atr',3.,6.)}
from numba import njit
@njit
def sim(ent,s,sl,tp,o,h,l,c,m,day):
    # sl,tp = distances in price per entry; tp 0 = none
    n=len(ent);N=len(c);r=np.full(n,np.nan);xi=np.zeros(n,np.int64);w=np.zeros(n,np.int8)
    for i in range(n):
        e=ent[i]
        if e<0 or not sl[i]>0:continue
        p=o[e];S=p-s*sl[i];T=p+s*tp[i];k=e
        while True:
            if s*(o[k]-S)<=0:x=o[k];y=2;break
            if (l[k]<=S) if s==1 else (h[k]>=S):x=S;y=2;break
            if tp[i]>0 and ((h[k]>=T) if s==1 else (l[k]<=T)):x=T;y=1;break
            if m[k]+1>=915 or k==N-1 or day[k+1]!=day[k]:x=c[k];y=3;break
            k+=1
        r[i]=s*(x/p-1)*100;xi[i]=k;w[i]=y
    return r,xi,w
def one(j):
    sym,f=j;d=bt.load(f);o,h,l,c=(d[z].values.astype(float) for z in('open','high','low','close'));m=d.m.values.astype(np.int64);day=d.day.values.astype(np.int64)
    G=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'),O=('open','first'),date=('date','first'))
    piv=(G.H+G.L+G.C)/3;bc=(G.H+G.L)/2;tc=2*piv-bc;G['piv']=piv.shift(1);G['top']=np.maximum(bc,tc).shift(1);G['bot']=np.minimum(bc,tc).shift(1)
    bad=((G.O/G.C.shift()-1).abs()>.2).rolling(5,min_periods=1).max().fillna(0).values>0;bad[:21]=True;dates=np.array(G.date.tolist());key=day*1000+m;R=[];K={}
    for tf in(3,5):
        q=bt.candles(d,tf,1);qd=q.day.values.astype(np.int64);qm=q.m.values;t=qm+tf;e=np.searchsorted(key,qd*1000+t);e2=np.minimum(e,len(key)-1)
        ok=(e<len(key))&(day[e2]==qd)&(m[e2]>=570)&(m[e2]<=840)&(m[e2]-t<tf)&~bad[qd]
        cv=q.volume.clip(lower=0).astype(float).groupby(qd).cumsum().values;P=pd.DataFrame(dict(d=qd,m=qm,cv=cv)).pivot(index='d',columns='m',values='cv').ffill(axis=1);A=P.rolling(20,min_periods=15).mean().shift(1).stack().reindex(pd.MultiIndex.from_arrays([qd,qm])).values
        dv=cv/np.where(A>0,A,np.nan)>=1.5;qh,ql,qc=(q[z].values.astype(float) for z in('high','low','close'));atr=bt.rma(bt.tr(qh,ql,qc),14)*(5/tf)**.5
        S=bt.signals(q,tf,G);px=o[e2]
        for vf in(0,1):
            ent=np.where(ok&(dv if vf else True),e2,-1)
            for en,(kind,a,b) in EX.items():
                sl=px*a/100 if kind=='fixed' else a*atr;tp=px*b/100 if kind=='fixed' else b*atr
                L=sim(ent,1,sl,tp,o,h,l,c,m,day);H=sim(ent,-1,sl,tp,o,h,l,c,m,day)
                for sid,sg in S.items():
                    w=bt.walk(sg,ent,qd,L[1],H[1])
                    if len(w)<40:continue
                    s=sg[w];r=np.where(s>0,L[0][w],H[0][w]);dt=dates[qd[w]];a_=dt<CUT;x=r[a_]-C;y=r[~a_]-C
                    if len(x)<max(30,round(20*(dates<CUT).sum()/248)):continue
                    R.append((sid,en,vf,len(x),x.mean(),x.mean()/(x.std()/len(x)**.5+1e-9),(x>0).mean(),len(y),y.mean() if len(y) else np.nan,(y>0).mean() if len(y) else np.nan))
                    K[sid,en,vf]=(w,s,r,dt,m[ent[w]],o[ent[w]],np.where(s>0,L[1][w],H[1][w]),np.where(s>0,L[2][w],H[2][w]))
    T=pd.DataFrame(R,columns='sid ex vf n1 net1 t1 win1 n2 net2 win2'.split()).sort_values('t1',ascending=False,ignore_index=True);b=T.iloc[0]
    w,s,r,dt,em,ep,x,y=K[b.sid,b.ex,b.vf];g=pd.DataFrame(dict(sym=sym,sid=b.sid,ex=b.ex,vf=b.vf,date=dt,side=np.where(s>0,'CE','PE'),entry_min=em,entry=ep,exit_min=m[x]+(y==3),exit=ep*(1+s*r/100),why=y,gross=r))
    z=T[T.n2>=20];return T.assign(sym=sym).iloc[:10],g,(sym,len(T),(T.net1>0).mean(),(z.net2>0).mean(),dates[0])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cache');a.add_argument('--files');a.add_argument('--out');A=a.parse_args();F=json.load(open(A.files));W=json.load(open('n50.json'));miss=[s for s in W if s not in F or not os.path.exists(f'{A.cache}/{F[s]}.parquet')];print('missing',miss)
    with Pool() as p:Z=p.map(one,[(s,f'{A.cache}/{F[s]}.parquet') for s in W if s not in miss],chunksize=1)
    T=pd.concat([z[0] for z in Z]);g=pd.concat([z[1] for z in Z]);T.to_csv(A.out+'/indiv_top10.csv',index=False);g.to_parquet(A.out+'/indiv_trades.parquet',index=False)
    b=pd.DataFrame([z[2] for z in Z],columns='sym tried pos_first pos_later first'.split());b.to_csv(A.out+'/indiv_base.csv',index=False)
    B=T.groupby('sym',sort=False).head(1);print(B.round(3).to_string());print('picks profitable later',((B.net2>0)&(B.n2>=20)).sum(),'of',len(B),'| all candidates profitable later %.3f'%b.pos_later.mean(),'| mean later net',B.net2.mean().round(4))
