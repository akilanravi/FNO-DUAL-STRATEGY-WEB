"""4 trend x 4 momentum x 4 direction x 4 retest indicators: every mix (15^4 = 50,625) on 5-min candles, stock by stock.
python combo.py --root <project folder> --cache <candle folder> --out <folder> [--tf 5,5,5 trend,momentum,direction+retest] [--stop atr|fixed]"""
import argparse,ctypes,json,os,sys,time
import numpy as np,pandas as pd
from numba import njit
from scipy.stats import norm
a=argparse.ArgumentParser();a.add_argument('--root',default='/home/claude/akilanravi/fno-dual-strategy-web');a.add_argument('--cache');a.add_argument('--out',default='.');a.add_argument('--sl',type=float,default=.4);a.add_argument('--tp',type=float,default=.7);a.add_argument('--tag',default='');a.add_argument('--shuffle',action='store_true');a.add_argument('--tf',default='5,5,5');a.add_argument('--stop',default='atr');a.add_argument('--limit',type=int,default=0);A=a.parse_args()
CACHE=A.cache or A.root+'/data/cache_5m'
NAMES=['EMA 9/21','Supertrend 10,3','EMA 200','ADX+DI', 'RSI 55/45','MACD histogram','Volume 1.5x','ROC 10 > 1 ATR', 'VWAP side','CPR side','Swing structure','NIFTY direction', 'VWAP retest','EMA 21 retest','Swing level retest','CPR edge retest']
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
rma=lambda x,n:pd.Series(x).ewm(alpha=1/n,adjust=False).mean().values
def load(k):
    d=pd.read_parquet(f'{CACHE}/{k}_5m.parquet').sort_values('datetime').drop_duplicates('datetime')
    m=d.datetime.dt.hour*60+d.datetime.dt.minute;d=d[(m>=555)&(m<930)].reset_index(drop=True)
    d['m']=d.datetime.dt.hour*60+d.datetime.dt.minute;d['date']=d.datetime.dt.strftime('%Y-%m-%d');d['day']=d.date.factorize()[0];return d
@njit
def supertrend(h,l,c,atr,k):
    n=len(c);d=np.ones(n);u=h.copy();w=l.copy()
    for i in range(1,n):
        mid=(h[i]+l[i])/2;U=mid+k*atr[i];L=mid-k*atr[i]
        u[i]=U if U<u[i-1] or c[i-1]>u[i-1] else u[i-1];w[i]=L if L>w[i-1] or c[i-1]<w[i-1] else w[i-1]
        d[i]=1. if c[i]>u[i-1] else -1. if c[i]<w[i-1] else d[i-1]
    return d
@njit
def structure(h,l,c):
    n=len(c);dr=np.zeros(n);bu=np.full(n,np.nan);bd=np.full(n,np.nan);sh=np.nan;sl=np.nan;D=0.;U=np.nan;W=np.nan
    for i in range(6,n):
        j=i-3;p=q=True
        for k in range(j-3,j+4):
            if k!=j:
                if h[k]>=h[j]:p=False
                if l[k]<=l[j]:q=False
        if p:sh=h[j]
        if q:sl=l[j]
        if c[i]>sh:D=1.;U=sh;sh=np.nan
        elif c[i]<sl:D=-1.;W=sl;sl=np.nan
        dr[i]=D;bu[i]=U;bd[i]=W
    return dr,bu,bd
@njit
def retest(o,h,l,c,lv,day,s):
    # long view (s=-1 mirrors): price was 0.2% beyond the level, came back to within 0.1% in the last 6 candles, now closes beyond it with a candle in our direction
    n=len(c);r=np.zeros(n,np.uint8)
    for i in range(1,n):
        L=s*lv[i]
        if np.isnan(L) or not(s*c[i]>L and s*c[i]>s*o[i]):continue
        t=-1
        for k in range(i,max(i-6,-1),-1):
            if day[k]!=day[i]:break
            e=l[k] if s==1 else -h[k]
            if e<=L+.001*abs(L):t=k
        if t<0:continue
        for k in range(t-1,max(t-13,-1),-1):
            if day[k]!=day[i]:break
            if s*c[k]>=L+.002*abs(L):r[i]=1;break
    return r
@njit
def outcome(o,h,l,c,m,day,s,sl,tp,atr,useatr):
    # stop 0.4% (or 1.5 ATR, kept between sl and 2 x sl). Target touched: keep at least half the target, then trail 1.5 ATR behind the best price. Out by 15:15
    n=len(c);x=np.full(n,np.nan);px=np.full(n,np.nan);hd=np.zeros(n);why=np.zeros(n)
    for i in range(n-1):
        if day[i+1]!=day[i]:continue
        e=o[i+1];d=e*sl/100
        if useatr:d=min(max(1.5*atr[i],d),2*d)
        S=e-s*d;T=e*(1+s*tp/100);lock=e*(1+s*tp/200);hit=False;best=e;k=i+1
        while True:
            adv=l[k] if s==1 else h[k];fav=h[k] if s==1 else l[k]
            if s*(adv-S)<=0:
                z=S if k==i+1 or s*(o[k]-S)>0 else o[k];w=2. if hit else 1.;break
            if s*(fav-best)>0:best=fav
            if s*(fav-T)>=0:hit=True
            if hit:                                     # new stop works from the next candle
                q=best-s*1.5*atr[k];S=q if s*(q-S)>0 else S
                if s*(lock-S)>0:S=lock
                if s*(c[k]-S)<=0:z=c[k];w=2.;break      # closed back through the new stop
            if m[k]>=910 or k==n-1 or day[k+1]!=day[k]:z=c[k];w=3.;break
            k+=1
        x[i]=z;px[i]=e;hd[i]=(k-i)*5;why[i]=w
    return px,x,hd,why
def bs(S,K,d,v,s):
    T=np.maximum(d/365,1/8760);q=v*np.sqrt(T);d1=(np.log(S/K)+(.07+.5*v*v)*T)/q
    return np.maximum(s*(S*norm.cdf(s*d1)-K*np.exp(-.07*T)*norm.cdf(s*(d1-q))),.5)
def option(px,x,hd,v,s):   # same premium model as the project: ATM, 15 days, market-time decay, 1% spread, charges on about Rs 17,000
    K=px*np.exp((.07+.5*v*v)*15/365);st=np.maximum(1,np.round(px*.005));K=np.round(K/st)*st
    b=bs(px,K,15.,v,s)*1.005;e=bs(x,K,15-hd/375*365/252,v,s)*.995;r=e/b
    ch=(40*1.18/17000)+.001*r+.0003503*1.18*(1+r)+.00003
    return (r-1-ch)*100
TF=[int(x) for x in A.tf.split(',')]
def tr(h,l,c):
    pc=np.r_[c[0],c[:-1]];return np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
def frame(d,n):
    """candles of n minutes and, for every 5-min candle, the last n-min candle that is already closed"""
    if n==5:f=d.copy();mp=np.arange(len(d))
    else:
        b=(d.day*1000+(d.m-555)//n).values;g=d.groupby(b);f=g.agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),day=('day','last'),vw=('vw','last'),nb=('nb','last'),top=('top','last'),bot=('bot','last')).reset_index(drop=True)
        i=g.ngroup().values;done=((d.m-555)%n==n-5)|(d.m==925);mp=np.where(done,i,i-1)
    o,h,l,c=(f[z].values.astype(float) for z in ('open','high','low','close'));v=f.volume.clip(lower=0);a=rma(tr(h,l,c),14)
    up=np.r_[0,np.diff(h)];dn=-np.r_[0,np.diff(l)];q=rma(np.where((up>dn)&(up>0),up,0),14)/a;r=rma(np.where((dn>up)&(dn>0),dn,0),14)/a
    g=np.diff(c,prepend=c[0]);mac=ema(c,12)-ema(c,26);dr,bu,bd=structure(h,l,c)
    return dict(o=o,h=h,l=l,c=c,day=f.day.values,vw=f.vw.values,nb=f.nb.values,top=f.top.values,bot=f.bot.values,x=ema(c,9)-ema(c,21),e21=ema(c,21),e200=ema(c,200),std=supertrend(h,l,c,rma(tr(h,l,c),10),3.),di=q-r,adx=100*rma(abs(q-r)/np.maximum(q+r,1e-9),14),
        rsi=100-100/(1+rma(np.maximum(g,0),14)/np.maximum(rma(np.maximum(-g,0),14),1e-12)),hist=mac-ema(mac,9),rv=(v/v.rolling(20).mean().shift(1)).fillna(0).values,roc=(c-np.r_[np.full(10,np.nan),c[:-10]])/a,dr=dr,bu=bu,bd=bd),mp
def group(f,g,s):
    c=f['c']
    if g==0:return [s*f['x']>0,s*f['std']>0,s*(c-f['e200'])>0,(f['adx']>20)&(s*f['di']>0)]
    if g==1:return [s*(f['rsi']-50)>5,s*f['hist']>0,(f['rv']>=1.5)&(s*(c-f['o'])>0),s*f['roc']>1]
    if g==2:return [s*(c-f['vw'])>0,(c>f['top']) if s==1 else (c<f['bot']),s*f['dr']>0,s*f['nb']>0]
    return [retest(f['o'],f['h'],f['l'],c,lv,f['day'],s) for lv in (f['vw'],f['e21'],np.where(f['dr']==s,f['bu'] if s==1 else f['bd'],np.nan),f['top'] if s==1 else f['bot'])]
def main():
    S={s:k for s,k in json.load(open(A.root+'/data/symbol_files.json')).items() if not k.startswith('IDX')}
    S={s:k for s,k in S.items() if os.path.exists(f'{CACHE}/{k}_5m.parquet')};print('stocks with candles',len(S))
    if A.limit:S=dict(list(S.items())[:A.limit])
    N=load('IDX_I_13');N['e']=ema(N.close,21);N['op']=N.groupby('day').open.transform('first')
    N=N.set_index('datetime');nd=pd.Series(np.where((N.close>N.e)&(N.close>N.op),1,np.where((N.close<N.e)&(N.close<N.op),-1,0)),N.index)
    dates=sorted(set(N.date));yrs=max(1,round(len(dates)/248));P=max(4,yrs);cut=[dates[int(len(dates)*i/P)] for i in range(1,P)]
    L=ctypes.CDLL(os.path.dirname(os.path.abspath(__file__))+'/acc.so');ptr=lambda z:z.ctypes.data_as(ctypes.c_void_p)
    st=np.zeros((len(S),P,65536,4),np.float32);base=[];rng=np.random.default_rng(7);t0=time.time()
    for si,(sym,k) in enumerate(S.items()):
        d=load(k);o,h,l,c=(d[z].values.astype(float) for z in ('open','high','low','close'));day=d.day.values.astype(np.int32);m=d.m.values
        atr5=rma(tr(h,l,c),14);tpv=((d.high+d.low+d.close)/3*d.volume.clip(lower=0)).groupby(day).cumsum();d['vw']=(tpv/d.volume.clip(lower=0).groupby(day).cumsum().replace(0,np.nan)).ffill().values
        d['nb']=d.datetime.map(nd).fillna(0).values
        D=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'));p=(D.H+D.L+D.C)/3;bc=(D.H+D.L)/2;tc=2*p-bc
        iv=(np.log(D.C).diff().rolling(20,min_periods=10).std()*252**.5).clip(.14,.75).shift(1).fillna(.25);V=pd.Series(day).map(iv).values
        d['top']=pd.Series(day).map(np.maximum(bc,tc).shift(1)).values;d['bot']=pd.Series(day).map(np.minimum(bc,tc).shift(1)).values
        F={n:frame(d,n) for n in set(TF)};out=[]
        for s in (1,-1):
            co=[]
            for g,n in enumerate((TF[0],TF[1],TF[2],TF[2])):
                f,mp=F[n];co+=[np.where(mp>=0,np.nan_to_num(np.asarray(x,float))[mp],0) for x in group(f,g,s)]
            bits=np.zeros(len(c),np.uint16)
            for i,x in enumerate(co):bits|=(x>0).astype(np.uint16)<<i
            px,x,hd,why=outcome(o,h,l,c,m,day,s,A.sl,A.tp,atr5,A.stop=='atr');net=(s*(x/px-1)*100-.06).astype(np.float32);op=option(px,x,hd,V,s).astype(np.float32)
            out.append((bits,net,op))
        last=TF[2];ok=(((m-555)%last==last-5)&(m>=570)&(m<=840)&~np.isnan(out[0][1])&(day>=5)).astype(np.uint8)   # signal candles 9:30 to 14:00
        if A.shuffle:                                    # control: each day's signals get another day's price result
            nd_=day.max()+1;pm=rng.permutation(nd_);key=pd.Series(np.arange(len(c)),index=day.astype(np.int64)*1000+m);j=key.reindex(pm[day].astype(np.int64)*1000+m).values;bad=np.isnan(j);j=np.where(bad,0,j).astype(int)
            out=[(b_,n_[j],o_[j]) for b_,n_,o_ in out];ok=(ok.astype(bool)&~bad&~np.isnan(out[0][1])).astype(np.uint8)
        base.append((ok.sum(),np.nansum(out[0][1][ok>0]),np.nansum(out[1][1][ok>0]),np.nansum(out[0][2][ok>0]),np.nansum(out[1][2][ok>0])))
        per=np.searchsorted(np.array(cut),d.date.values.astype(str),side='right').astype(np.int32)
        arr=[np.ascontiguousarray(y) for y in (out[0][0],out[1][0],ok,out[0][1],out[1][1],out[0][2],out[1][2],day,per)]
        L.run(len(c),*[ptr(y) for y in arr],ptr(st[si]))
        if si%40==0:print(si,sym,round(time.time()-t0),'s',flush=True)
    B=np.array(base).sum(0);print('random entry: CE %.4f PE %.4f option CE %.2f PE %.2f'%tuple(B[1:]/B[0]))
    np.save(f'{A.out}/st{A.tag}.npy',st);json.dump({'sym':list(S),'cut':cut,'first':dates[0],'last':dates[-1],'P':P,'names':NAMES,'sl':A.sl,'tp':A.tp},open(f'{A.out}/meta{A.tag}.json','w'))
if __name__=='__main__':main()
