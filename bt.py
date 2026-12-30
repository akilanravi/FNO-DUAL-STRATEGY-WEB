"""192 strategies (both 96-strategy Excel files) on every F&O stock and index.
Target 0.8%, stop 0.4%, first entry 9:30, last entry 14:00, out at 15:15, max 3 entries a day per symbol per strategy.
Signal on a closed candle, entry at the next candle's open. Exits are checked on 1-minute bars; if one bar touches both, the stop counts.
python bt.py --cache <folder of KEY.parquet> --base 1 --out results"""
import argparse,json,os,sys,time
import numpy as np,pandas as pd
from numba import njit
from multiprocessing import Pool
SL,TP,COST=.4,.8,.1          # % of price; COST = round trip charges + slippage
MAXD,FIRST,LAST,EOD=3,570,840,915
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
rma=lambda x,n:pd.Series(x).ewm(alpha=1/n,adjust=False).mean().values
@njit
def st(h,l,c,atr,k):
    n=len(c);d=np.ones(n);u=h.copy();w=l.copy()
    for i in range(1,n):
        mid=(h[i]+l[i])/2;U=mid+k*atr[i];L=mid-k*atr[i]
        u[i]=U if U<u[i-1] or c[i-1]>u[i-1] else u[i-1];w[i]=L if L>w[i-1] or c[i-1]<w[i-1] else w[i-1]
        d[i]=1. if c[i]>u[i-1] else -1. if c[i]<w[i-1] else d[i-1]
    return d
@njit
def outcomes(ent,o,h,l,c,m,day,s,base):
    n=len(ent);N=len(c);r=np.full(n,np.nan);xi=np.zeros(n,np.int64);why=np.zeros(n,np.int8);px=np.zeros(n)
    for i in range(n):
        e=ent[i]
        if e<0:continue
        p=o[e];S=p*(1-s*SL/100);T=p*(1+s*TP/100);k=e
        while True:
            if s*(o[k]-S)<=0:x=o[k];w=2;break
            if (l[k]<=S) if s==1 else (h[k]>=S):x=S;w=2;break
            if (h[k]>=T) if s==1 else (l[k]<=T):x=T;w=1;break
            if m[k]+base>=EOD or k==N-1 or day[k+1]!=day[k]:x=c[k];w=3;break
            k+=1
        r[i]=s*(x/p-1)*100;xi[i]=k;why[i]=w;px[i]=x
    return r,xi,why,px
@njit
def walk(sg,ent,day,x1,x2):
    # sg: +1/-1/0 per candle. One position at a time, max MAXD entries a day
    out=[];last=-1;cd=-1;cn=0
    for i in range(len(sg)):
        if sg[i]==0 or ent[i]<0 or ent[i]<=last:continue
        if day[i]!=cd:cd=day[i];cn=0
        if cn>=MAXD:continue
        cn+=1;last=x1[i] if sg[i]>0 else x2[i];out.append(i)
    return np.array(out,dtype=np.int64)
@njit
def carry(sig,dr,day,m,tf):
    # signal formed before 9:30 and Supertrend still on that side: enter at 9:30
    r=sig.copy();p=0;cd=-1
    for i in range(len(sig)):
        if day[i]!=cd:cd=day[i];p=0
        if m[i]+tf<FIRST:
            if sig[i]!=0:p=sig[i]
        elif m[i]+tf==FIRST and sig[i]==0 and p!=0 and dr[i]==p:r[i]=p
    return r
@njit
def half(ev,h,l,c,day):
    r=np.zeros(len(c),np.int8)
    for i in range(1,len(c)):
        s=ev[i-1]
        if s!=0 and day[i]==day[i-1] and s*(c[i]-(h[i-1]+l[i-1])/2)>0:r[i]=s
    return r
@njit
def smc(ev,o,h,l,c,day):
    # pull-back into the newest fair value gap (else order block) of the last 10 candles, within 12 candles, closing back our way
    n=len(c);r=np.zeros(n,np.int8)
    for i in range(12,n):
        s=ev[i]
        if s==0:continue
        a=b=np.nan
        for k in range(i,i-11,-1):
            if s==1 and l[k]>h[k-2]:a=h[k-2];b=l[k];break
            if s==-1 and h[k]<l[k-2]:a=h[k];b=l[k-2];break
        if np.isnan(a):
            for k in range(i-1,i-11,-1):
                if s*(c[k]-o[k])<0:a=l[k];b=h[k];break
        if np.isnan(a):continue
        for j in range(i+1,min(n,i+13)):
            if day[j]!=day[i]:break
            if (c[j]<a) if s==1 else (c[j]>b):break
            if ((l[j]<=b) if s==1 else (h[j]>=a)) and s*(c[j]-o[j])>0:r[j]=s;break
    return r
def tr(h,l,c):
    p=np.r_[c[0],c[:-1]];return np.maximum(h-l,np.maximum(abs(h-p),abs(l-p)))
def adx(h,l,c,n):
    a=rma(tr(h,l,c),n);up=np.r_[0,np.diff(h)];dn=-np.r_[0,np.diff(l)]
    q=rma(np.where((up>dn)&(up>0),up,0),n)/np.maximum(a,1e-9);r=rma(np.where((dn>up)&(dn>0),dn,0),n)/np.maximum(a,1e-9)
    return 100*rma(abs(q-r)/np.maximum(q+r,1e-9),n),q-r
def load(f):
    d=pd.read_parquet(f).sort_values('datetime').drop_duplicates('datetime')
    m=d.datetime.dt.hour*60+d.datetime.dt.minute;d=d[(m>=555)&(m<930)].reset_index(drop=True)
    d['m']=d.datetime.dt.hour*60+d.datetime.dt.minute;d['date']=d.datetime.dt.strftime('%Y-%m-%d');d['day']=d.date.factorize()[0];return d
def candles(d,n,base):
    if n==base:f=d[['open','high','low','close','volume','day','m']].reset_index(drop=True)
    else:
        b=d.day.values.astype(np.int64)*1000+(d.m.values-555)//n
        f=d.groupby(b).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),day=('day','first')).rename_axis('b').reset_index();f['m']=555+(f.b%1000)*n
    return f
sgn=lambda x:np.where(x>0,1,np.where(x<0,-1,0)).astype(np.int8)
prev=lambda x:np.r_[x[0],x[:-1]]
def signals(f,tf,D):
    """dict strategy id -> +1/-1/0 per candle"""
    o,h,l,c=(f[z].values.astype(float) for z in('open','high','low','close'));v=f.volume.clip(lower=0).astype(float);day=f.day.values;m=f.m.values
    T=tr(h,l,c);top,bot,piv=(D[z].values[day] for z in('top','bot','piv'))
    e=sgn(ema(c,9)-ema(c,21));g=np.diff(c,prepend=c[0]);rsi=100-100/(1+rma(np.maximum(g,0),14)/np.maximum(rma(np.maximum(-g,0),14),1e-12))
    RS=sgn(rsi-50);CP=np.where(c>top,1,np.where(c<bot,-1,0)).astype(np.int8);col=sgn(c-o);new=day!=prev(day)
    F={'NONE':None,'CPR':CP,'EMA9_21':e,'RSI':RS};S={}
    both=lambda s,*q:np.where(np.logical_and.reduce([s==x for x in q]),s,0).astype(np.int8)
    flt=[(),(CP,),(e,),(RS,),(CP,e),(CP,RS)]
    i=1
    for n,k in((10,3.),(7,2.)):
        dr=st(h,l,c,rma(T,n),k);fl=np.where(dr!=prev(dr),dr,0).astype(np.int8)
        for ret in(0,1):
            for cm in(0,1):
                ev=np.where(col==fl,fl,0).astype(np.int8) if cm else fl
                sg=half(ev,h,l,c,day) if ret else ev
                if ret and cm:sg=np.where(col==sg,sg,0).astype(np.int8)
                sg=carry(sg,dr,day,m,tf)
                for q in flt:
                    S['A-S%02d'%(i+(tf==5))]=both(sg,*q) if q else sg;i+=2
        if n==10:dr10,fl10=dr,fl
    if tf==5:
        mac=ema(c,12)-ema(c,26);H=sgn(mac-ema(mac,9));ch=H!=prev(H);M2=np.where(ch|np.r_[False,ch[:-1]]|np.r_[False,False,ch[:-2]],H,0)
        a20,_=adx(h,l,c,20);a14,di=adx(h,l,c,14);X=sgn(di)
        cv=v.groupby(day).cumsum();vw=(((f.high+f.low+f.close)/3*v).groupby(day).cumsum()/cv.replace(0,np.nan)).ffill().values
        surge=(v/v.rolling(20).mean().shift(1)).fillna(0).values>=1.5
        b=day.astype(np.int64)*1000+(m-555)//15;q=pd.DataFrame(dict(b=b,h=h,l=l,c=c)).groupby('b').agg(h=('h','max'),l=('l','min'),c=('c','last'))
        s15=st(q.h.values,q.l.values,q.c.values,rma(tr(q.h.values,q.l.values,q.c.values),10),3.);gi=pd.factorize(b)[0];ht=np.where((m-555)%15==10,s15[gi],s15[np.maximum(gi-1,0)]).astype(np.int8)
        sd=sgn(c-piv);D3=np.where((sd!=prev(sd))&~np.isnan(piv),sd,0).astype(np.int8);D2=np.where(e!=prev(e),e,0).astype(np.int8)
        al=lambda s:s
        Mo=[lambda s:s==RS,lambda s:s==M2,lambda s:a20>25,lambda s:surge&(s==sgn(c-vw))]
        Tr=[lambda s:s==sgn(c-ema(c,200)),lambda s:s==CP,lambda s:(a14>20)&(s==X),lambda s:s==ht]
        i=1
        for M in Mo:
            for ev in(fl10,D2,D3):
                for t in Tr:
                    z=np.where(M(ev)&t(ev),ev,0).astype(np.int8)
                    S['B-S%02d'%i]=half(z,h,l,c,day);S['B-S%02d'%(i+1)]=smc(z,o,h,l,c,day);i+=2
    return S
def stats(r,dt):
    n=len(r);net=r-COST;k=np.cumsum(net) if n else np.zeros(1);g=net[net>0].sum();b=-net[net<0].sum()
    return [n,int((net>0).sum()),r.sum(),net.sum(),float((np.maximum(np.maximum.accumulate(k),0)-k).max()),g,b]
def pick(rows,E,mn,col,k=3):
    """best k by net; skip a strategy that takes 80%+ the same trades as one already picked"""
    P=[]
    for i in sorted((i for i in rows if rows[i]['a' if col=='net' else 'tr'][0]>=mn),key=lambda i:-rows[i]['a' if col=='net' else 'tr'][3]):
        if all(len(E[i]&E[j])<.8*len(E[i]|E[j]) for j in P):P.append(i)
        if len(P)==k:break
    return P
def one(job):
    sym,f,base,cut=job
    try:
        d=load(f);o,h,l,c=(d[z].values.astype(float) for z in('open','high','low','close'));m=d.m.values.astype(np.int64);day=d.day.values.astype(np.int64)
        D=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'),O=('open','first'),date=('date','first'))
        piv=(D.H+D.L+D.C)/3;bc=(D.H+D.L)/2;tc=2*piv-bc;D['piv']=piv.shift(1);D['top']=np.maximum(bc,tc).shift(1);D['bot']=np.minimum(bc,tc).shift(1)
        jump=((D.O/D.C.shift()-1).abs()>.2);bad=jump.rolling(5,min_periods=1).max().fillna(0).values>0;bad[:5]=True   # warm-up, and 5 days after a split-size gap
        key=day*1000+m;dates=np.array(D.date.tolist(),dtype='U10');R={};E={};TR={}
        for tf in((3,5) if base==1 else (5,)):
            q=candles(d,tf,base);qd=q.day.values.astype(np.int64);t=q.m.values+tf
            e=np.searchsorted(key,qd*1000+t);e2=np.minimum(e,len(key)-1);ok=(e<len(key))&(day[e2]==qd)&(m[e2]>=FIRST)&(m[e2]<=LAST)&(m[e2]-t<tf)&~bad[qd];ent=np.where(ok,e2,-1)
            L=outcomes(ent,o,h,l,c,m,day,1,base);S=outcomes(ent,o,h,l,c,m,day,-1,base)
            for sid,sg in signals(q,tf,D).items():
                w=walk(sg,ent,qd,L[1],S[1]);s=sg[w];x=[np.where(s>0,L[z][w],S[z][w]) for z in range(4)]
                dt=dates[qd[w]];r=x[0];tr_=dt<cut
                yr={y:round(float((r[np.char.startswith(dt,y)]-COST).sum()),3) for y in sorted({str(z)[:4] for z in dates})} if len(dt) else {}
                R[sid]=dict(a=stats(r,dt),tr=stats(r[tr_],0),te=stats(r[~tr_],0),ex=[int((x[2]==z).sum()) for z in(1,2,3)],y=yr)
                E[sid]=set(zip(ent[w].tolist(),s.tolist()));TR[sid]=(w,s,x,ent,dt)
        yrs=max(1,len(dates)/248);mn=int(round(20*yrs));P=pick(R,E,mn,'net');Q=pick(R,E,int(round(mn*.7)),'tr')
        T=[]
        for k,sid in enumerate(P):
            w,s,x,ent,dt=TR[sid];en=ent[w];ex=x[1].astype(int)
            T.append(pd.DataFrame(dict(symbol=sym,rank=k+1,strategy=sid,date=dt,side=np.where(s>0,'CE','PE'),entry_min=m[en],entry=o[en],exit_min=m[ex]+(x[2]==3)*base,exit=x[3],reason=x[2],gross=x[0])))
        return sym,dict(first=str(dates[0]),last=str(dates[-1]),days=len(dates),jumps=int(jump.sum()),min_trades=mn,R=R,P=P,Q=Q),pd.concat(T) if T else None
    except Exception as z:
        import traceback;return sym,dict(error=traceback.format_exc()),None
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cache');a.add_argument('--files');a.add_argument('--suffix',default='.parquet');a.add_argument('--base',type=int,default=1);a.add_argument('--out',default='results');a.add_argument('--limit',type=int,default=0);A=a.parse_args()
    J=json.load(open(A.files));J={s:f'{A.cache}/{k}{A.suffix}' for s,k in J.items()};J={s:f for s,f in J.items() if os.path.exists(f)}
    if A.limit:J=dict(list(J.items())[:A.limit])
    ref=sorted(set(load(J.get('NIFTY') or next(iter(J.values()))).date));cut=ref[int(len(ref)*.7)];print('files',len(J),ref[0],ref[-1],'check period from',cut,flush=True)
    os.makedirs(A.out,exist_ok=True);out={};T=[];t0=time.time()
    with Pool(os.cpu_count()) as p:
        for n,(s,r,t) in enumerate(p.imap_unordered(one,[(s,f,A.base,cut) for s,f in J.items()])):
            out[s]=r
            if t is not None:T.append(t)
            if 'error' in r:print(s,r['error'][-300:],flush=True)
            if n%25==0:print(n,s,round(time.time()-t0),'s',flush=True)
    import gzip
    with gzip.open(A.out+'/stats.json.gz','wt') as f:json.dump(dict(cut=cut,first=ref[0],last=ref[-1],days=len(ref),sl=SL,tp=TP,cost=COST,sym=out),f)
    pd.concat(T).to_parquet(A.out+'/top3_trades.parquet',index=False);print('done',round(time.time()-t0),'s')
