"""Search for 40%+ win rate at a fixed 1:3 risk-reward, NIFTY 50 stocks + 3 indices.
200 entries x 5 filters x 5 stops (target always 3x stop) x 2 holds (same day / up to 3 sessions) = 10,000 per symbol.
Pick only on data before 30 Jun 2025: win >= 40% after cost, net > 0, 20+ trades a year, then highest t-value. PASS = later period also win >= 40%, net > 0, 20+ trades."""
import argparse,json,os
import numpy as np,pandas as pd,bt
from numba import njit
from multiprocessing import Pool
IXS=('NIFTY','BANKNIFTY','FINNIFTY');CUT='2025-06-30';C=.1
SLS={'0.4%':(0,.4),'0.6%':(0,.6),'0.8%':(0,.8),'1.5 ATR':(1,1.5),'3 ATR':(1,3.)};FL=['none','V','N','V+N','V+N+AM']
@njit
def sim(ent,s,sl,o,h,l,c,m,day,hold):
    n=len(ent);N=len(c);r=np.full(n,np.nan);xi=np.zeros(n,np.int64);w=np.zeros(n,np.int8)
    for i in range(n):
        e=ent[i]
        if e<0 or not sl[i]>0:continue
        p=o[e];S=p-s*sl[i];T=p+3*s*sl[i];k=e
        while True:
            if s*(o[k]-S)<=0:x=o[k];y=2;break
            if (l[k]<=S) if s==1 else (h[k]>=S):x=S;y=2;break
            if (h[k]>=T) if s==1 else (l[k]<=T):x=T;y=1;break
            if k==N-1 or (day[k]-day[e]>=hold-1 and (m[k]+1>=915 or day[k+1]!=day[k])):x=c[k];y=3;break
            k+=1
        r[i]=s*(x/p-1)*100;xi[i]=k;w[i]=y
    return r,xi,w
def nifty(f):
    # index volume is missing in older Dhan data, so use price only: above/below the day's average price and the day's open
    d=bt.load(f);tw=((d.high+d.low+d.close)/3).groupby(d.day).expanding().mean().values;op=d.groupby('day').open.transform('first')
    return pd.Series(np.where((d.close>tw)&(d.close>op),1,np.where((d.close<tw)&(d.close<op),-1,0)),index=pd.MultiIndex.from_arrays([d.date,d.m]))
def cross(q,qd,lv_up,lv_dn,start):
    c=q.close.values;m=q.m.values;u=np.where(m>=start,c>lv_up,False);v=np.where(m>=start,c<lv_dn,False);s=np.where(u,1,np.where(v,-1,0)).astype(np.int8);r=np.zeros(len(c),np.int8)
    for a in(1,-1):
        i=np.flatnonzero(s==a);i=i[np.unique(qd[i],return_index=True)[1]];r[i]=a     # first close beyond the level each day
    return r
def one(job):
    sym,f,nf,want=job;d=bt.load(f);o,h,l,c=(d[z].values.astype(float) for z in('open','high','low','close'));m=d.m.values.astype(np.int64);day=d.day.values.astype(np.int64);NI=nifty(nf)
    G=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'),O=('open','first'),date=('date','first'));piv=(G.H+G.L+G.C)/3;bc=(G.H+G.L)/2;tc=2*piv-bc;G['piv']=piv.shift(1);G['top']=np.maximum(bc,tc).shift(1);G['bot']=np.minimum(bc,tc).shift(1)
    j=((G.O/G.C.shift()-1).abs()>.2).values;bad=np.zeros(len(G),bool);bad[:21]=True
    for i in np.flatnonzero(j):bad[max(0,i-2):i+5]=True
    dates=np.array(G.date.tolist());key=day*1000+m;rows=[];out=[]
    for tf in(3,5):
        q=bt.candles(d,tf,1);qd=q.day.values.astype(np.int64);qm=q.m.values.astype(np.int64);t=qm+tf;e=np.searchsorted(key,qd*1000+t);e2=np.minimum(e,len(key)-1)
        ok=(e<len(key))&(day[e2]==qd)&(m[e2]>=570)&(m[e2]<=840)&(m[e2]-t<tf)&~bad[qd]
        cv=q.volume.clip(lower=0).astype(float).groupby(qd).cumsum().values;P=pd.DataFrame(dict(d=qd,m=qm,cv=cv)).pivot(index='d',columns='m',values='cv').ffill(axis=1);A=P.rolling(20,min_periods=15).mean().shift(1).stack().reindex(pd.MultiIndex.from_arrays([qd,qm])).values
        dv=cv/np.where(A>0,A,np.nan)>=1.5;nd=NI.reindex(pd.MultiIndex.from_arrays([dates[qd],qm+tf-1])).fillna(0).values.astype(np.int8);qo,qh,ql,qc=(q[z].values.astype(float) for z in('open','high','low','close'));atr=bt.rma(bt.tr(qh,ql,qc),14)*(5/tf)**.5
        S=bt.signals(q,tf,G)
        if tf==5:
            for n in(15,30):
                w=q[qm<555+n].groupby('day').agg(H=('high','max'),L=('low','min')).reindex(range(len(G)));S[f'C-ORB{n}']=cross(q,qd,w.H.values[qd],w.L.values[qd],555+n)
            S['C-PDHL']=cross(q,qd,G.H.shift(1).values[qd],G.L.shift(1).values[qd],555);S['C-R1S1']=cross(q,qd,(2*piv-G.L).shift(1).values[qd],(2*piv-G.H).shift(1).values[qd],555)
            for k in('C-ORB15','C-ORB30','C-PDHL','C-R1S1'):S[k+'-50']=bt.half(S[k],qh,ql,qc,qd)
        if sym in IXS:S={k:v for k,v in S.items() if not(k[0]=='B' and int(k[3:])>72)}   # no volume rules on indices
        if want:S={k:v for k,v in S.items() if any(w[0]==k for w in want)}
        if not S:continue
        ent=np.where(ok,e2,-1);px=o[e2]
        for sn,(kind,a) in SLS.items():
            sl=a*atr if kind else px*a/100
            for hold in(1,3):
                L=sim(ent,1,sl,o,h,l,c,m,day,hold);H=sim(ent,-1,sl,o,h,l,c,m,day,hold)
                for sid,sg in S.items():
                    for fl in FL:
                        if sym in IXS and 'V' in fl:continue
                        if want and (sid,fl,sn,hold) not in want:continue
                        z=sg
                        if 'V' in fl:z=np.where(dv,z,0)
                        if 'N' in fl and fl!='none':z=np.where(nd==z,z,0)
                        if 'AM' in fl:z=np.where(t<=660,z,0)
                        w=bt.walk(z.astype(np.int8),ent,qd,L[1],H[1])
                        if len(w)<10:continue
                        s=z[w];r=np.where(s>0,L[0][w],H[0][w]);y=np.where(s>0,L[2][w],H[2][w]);dt=dates[qd[w]];a_=dt<CUT;x=r-C
                        if want:
                            xi=np.where(s>0,L[1][w],H[1][w]);out.append(pd.DataFrame(dict(sym=sym,sid=sid,fl=fl,sl=sn,hold=hold,date=dt,side=np.where(s>0,'CE','PE'),entry_min=m[ent[w]],entry=o[ent[w]],xdate=dates[day[xi]],exit_min=m[xi]+(y==3),exit=o[ent[w]]*(1+s*r/100),why=y,gross=r,risk=sl[w]/o[ent[w]]*100)));continue
                        g=[]
                        for u in(a_,~a_):g+=[u.sum(),(x[u]>0).sum(),x[u].sum(),(x[u]**2).sum(),(y[u]==1).sum()]
                        rows.append((sym,sid,fl,sn,hold,*g))
    if want:return pd.concat(out) if out else None
    return pd.DataFrame(rows,columns='sym sid fl sl hold n1 w1 s1 q1 h1 n2 w2 s2 q2 h2'.split())
def add(T):
    for k in '12':
        n=T['n'+k].clip(lower=1);T['win'+k]=T['w'+k]/n;T['net'+k]=T['s'+k]/n;T['t'+k]=T['net'+k]/(((T['q'+k]/n-T['net'+k]**2).clip(lower=1e-9)/n)**.5);T['hit'+k]=T['h'+k]/n
    return T
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cache');a.add_argument('--files');a.add_argument('--out');A=a.parse_args();F=json.load(open(A.files));W=json.load(open('n50.json'));P=lambda s:f'{A.cache}/{F[s]}.parquet';IX=['NIFTY','BANKNIFTY','FINNIFTY'];K=['sid','fl','sl','hold']
    for x in IXS:
        if x in F:
            z=bt.load(P(x));print(x,'share of 1-min bars with volume by year',z.volume.gt(0).groupby(z.date.str[:4]).mean().round(3).to_dict())
    with Pool() as p:
        T=add(pd.concat(p.imap_unordered(one,[(s,P(s),P('NIFTY'),None) for s in W]),ignore_index=True));T.to_parquet(A.out+'/rr3_all.parquet',index=False)
        yr={s:max(1.2,(pd.Timestamp(CUT)-bt.load(P(s)).datetime.iloc[0].tz_localize(None)).days/365.25) for s in W};T['mn']=T.sym.map(yr)*20
        E=T[T.n1>=T.mn];Q=E[(E.win1>=.4)&(E.net1>0)];good=(E.win2>=.4)&(E.net2>0)&(E.n2>=20);gq=good[Q.index]
        print('candidates',len(T),'enough trades',len(E),'meet goal in picking period',len(Q),'and also later',gq.sum(),'%.3f'%gq.mean(),'| any candidate meets goal later %.3f'%good.mean())
        B=Q.sort_values('t1',ascending=False).groupby('sym').head(1);print('symbols with a pick',len(B),'pass',good[B.index].sum());show=K+['n1','win1','hit1','net1','t1','n2','win2','hit2','net2','t2']
        print(B.sort_values('net2',ascending=False)[['sym']+show].round(3).to_string())
        S=T[~T.sym.isin(IX)].groupby(K)[[c+k for k in '12' for c in 'nwsqh']].sum().reset_index();S=add(S);S=S[S.n1>=1000]
        print('\nONE COMMON RULE, 50 STOCKS TOGETHER. rules',len(S),'net>0 picking',(S.net1>0).sum(),'later',(S.net2>0).sum(),'both',((S.net1>0)&(S.net2>0)).sum(),'win>=40 both',((S.win1>=.4)&(S.win2>=.4)).sum(),'all three',((S.net1>0)&(S.net2>0)&(S.win1>=.4)&(S.win2>=.4)).sum(),'corr %.2f'%S.net1.corr(S.net2))
        print(S.sort_values('t1',ascending=False).head(12)[show].round(3).to_string());print('best target-hit rate, any common rule: %.3f / %.3f'%(S.hit1.max(),S.hit2.max()))
        print(S.groupby(['sl','hold'])[['win1','hit1','net1','win2','hit2','net2']].mean().round(3).to_string())
        want={s:set() for s in W};c5=[tuple(x) for x in S.sort_values('t1',ascending=False).head(1)[K].values]+[('C-ORB30-50',f,'3 ATR',h) for f in('none','V','N','V+N') for h in(1,3)]+[('C-ORB30-50','V+N+AM',k,3) for k in('0.8%','1.5 ATR')]+[(e,'V+N+AM','3 ATR',3) for e in('C-ORB15','C-ORB15-50','C-ORB30','C-PDHL-50','C-R1S1-50')]
        for s in W:want[s]|=set(c5)
        for r in B.itertuples():want[r.sym].add((r.sid,r.fl,r.sl,r.hold))
        X=[x for x in p.imap_unordered(one,[(s,P(s),P('NIFTY'),want[s]) for s in W if want[s]]) if x is not None]
        pd.concat(X).to_parquet(A.out+'/rr3_trades.parquet',index=False) if X else None
    B.to_csv(A.out+'/rr3_picks.csv',index=False);S.sort_values('t1',ascending=False).head(300).to_csv(A.out+'/rr3_common.csv',index=False);print('common picks',c5)
