"""Trade list of the mixes that were best in years 1-3 (chosen by the test, not by hand). Entry at the next open, and again one candle later."""
import sys,json,re,os,glob
import pandas as pd,numpy as np
os.makedirs('results/check',exist_ok=True);rows=[];ex={'t15':(.5,1.5),'t20':(.8,2.),'t30':(1.,3.)}
import subprocess
want=[]
for t in ('t20','t30'):
    s=pd.read_csv(f'results/{t}/strategies_96.csv').sort_values('a1',ascending=False).drop_duplicates(['n1','n2']).head(4)
    s['x']=t;want.append(s)
want=pd.concat(want);want.to_csv('results/check/chosen.csv',index=False)
sys.argv=['x','--root','.','--cache','cache_5y'];import combo as C
TF={'A':(5,5,5),'B':(15,15,5),'C':(60,15,5),'D':(15,15,15)}
def main():
    S={s:k for s,k in json.load(open('data/symbol_files.json')).items() if not k.startswith('IDX') and os.path.exists(f'cache_5y/{k}_5m.parquet')}
    N=C.load('IDX_I_13');N['e']=C.ema(N.close,21);N['op']=N.groupby('day').open.transform('first');N=N.set_index('datetime')
    nd=pd.Series(np.where((N.close>N.e)&(N.close>N.op),1,np.where((N.close<N.e)&(N.close<N.op),-1,0)),N.index);out=[]
    W=[]
    for r in want.to_dict('records'):
        m=[]
        for g,c in enumerate(['Trend','Momentum','Direction','Retest']):m.append([C.NAMES[4*g:4*g+4].index(z) for z in r[c].split(' + ')])
        W.append((r['x'],r['ID'],TF[r['ID'][0]],m))
    for sym,k in S.items():
        d=C.load(k);o,h,l,c=(d[z].values.astype(float) for z in ('open','high','low','close'));day=d.day.values.astype(np.int32);m=d.m.values;atr=C.rma(C.tr(h,l,c),14)
        v=d.volume.clip(lower=0);d['vw']=(((d.high+d.low+d.close)/3*v).groupby(day).cumsum()/v.groupby(day).cumsum().replace(0,np.nan)).ffill().values;d['nb']=d.datetime.map(nd).fillna(0).values
        D=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'));p=(D.H+D.L+D.C)/3;bc=(D.H+D.L)/2;tc=2*p-bc
        V=pd.Series(day).map((np.log(D.C).diff().rolling(20,min_periods=10).std()*252**.5).clip(.14,.75).shift(1).fillna(.25)).values
        d['top']=pd.Series(day).map(np.maximum(bc,tc).shift(1)).values;d['bot']=pd.Series(day).map(np.minimum(bc,tc).shift(1)).values
        F={n:C.frame(d,n) for n in (5,15,60)};G={}
        O={(t,s):C.outcome(o,h,l,c,m,day,s,*ex[t],atr,True) for t in ('t20','t30') for s in (1,-1)}
        for t,ID,tf,mx in W:
            sig={}
            for s in (1,-1):
                ok=np.ones(len(d),bool)
                for g,n in enumerate((tf[0],tf[1],tf[2],tf[2])):
                    f,mp=F[n];key=(n,g,s)
                    if key not in G:G[key]=[(np.where(mp>=0,np.nan_to_num(np.asarray(x,float))[mp],0)>0) for x in C.group(f,g,s)]
                    for j in mx[g]:ok&=G[key][j]
                sig[s]=ok&((m-555)%tf[2]==tf[2]-5)&(m>=570)&(m<=840)&~np.isnan(O[(t,1)][0])&(day>=5)
            a=pd.DataFrame({'day':day,'i':np.arange(len(d)),'l':sig[1],'s':sig[-1]});a=a[a.l|a.s].groupby('day').first()
            a=a[a.l!=a.s]
            for q in a.itertuples():
                s=1 if q.l else -1;px,x,hd,w=O[(t,s)]
                for late in (0,1):
                    i=q.i+late
                    if i<len(d) and not np.isnan(px[i]) and day[i]==day[q.i]:out.append((t,ID,late,sym,d.date[q.i],m[i]+5,s,px[i],x[i],hd[i],w[i],V[i]))
    pd.DataFrame(out,columns='exit ID late symbol date minute side px x hold why iv'.split()).to_parquet('results/check/trades.parquet',index=False)
main()
