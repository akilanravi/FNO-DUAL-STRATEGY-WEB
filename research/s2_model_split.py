import json,sys,subprocess,numpy as np
from scipy.optimize import brentq
sys.path.insert(0,'.');import scanner_engine_time_filtered as e
m=lambda t:int(t[:2])*60+int(t[3:])
c=json.load(open('docs/data.json'))['strategy2']['paper']['daily_calendar'];T=[t for d in c for t in c[d]['items']]
o=json.loads(subprocess.run(['git','show','1b7d1c5:docs/data.json'],capture_output=True,text=True).stdout)['strategy2']['paper']['daily_calendar'];OT=[t for d in o for t in o[d]['items']]
def build(T,dte0,ask):
    R=[]
    for t in T:
        s,S,X,K=t['Side'],t['Spot_Entry'],t['Spot_Exit'],t['Strike_ATM'];px=t['Opt_Entry']/ask
        try:v=brentq(lambda v:e.bs_option_price(S,K,dte0,v,s)-px,.12,3)
        except Exception:v=.24
        # lot = smallest lot consistent with qty is unknown -> scale to Rs 20,000 slot exactly like the engine used: premium invested
        R.append((s,S,X,m(t['Exit_Time'])-m(t['Entry_Time']),v,t))
    return R
def run(R,dte,mode,sp,inv=None):
    net=gross=0;dec=0
    for s,S,X,h,v,t in R:
        K=e.get_strike_for_delta(S,dte,v,s,.5);d=h/375*365/252 if mode=='mkt' else h/1440 if mode=='clock' else 0
        a=e.bs_option_price(S,K,dte,v,s)*(1+sp/200);b=e.bs_option_price(X,K,max(dte-d,.1),v,s)*(1-sp/200);buy=inv or t['Capital_Used'];sell=buy*b/a;g=sell-buy;gross+=g;net+=g-e.calc_indian_option_charges(buy,sell)['total_charges']
    return round(gross),round(net)
for nm,R in(('NEW list',build(T,15,1.005)),('OLD list',build(OT,4.5,1))):
    print(nm,len(R),'avg used',np.mean([r[5]['Capital_Used'] for r in R]))
    for a in((4.5,'none',0),(4.5,'clock',0),(4.5,'mkt',0),(15,'none',0),(15,'clock',0),(15,'mkt',0),(15,'mkt',1),(4.5,'mkt',1),(15,'none',1)): print(a,'actual money',run(R,*a),'17k each',run(R,*a,17000))
print('--- real expiry')
import pandas as pd
D=pd.read_csv('days.csv',index_col=0).dte
def real(R,sp,scale,roll):
    net=0;B={}
    for s,S,X,h,v,t in R:
        d0=D.get(t['Date']);
        if d0 is None or pd.isna(d0): d0=15
        dte=float(d0)+.5
        if dte<roll: dte+=30
        K=e.get_strike_for_delta(S,dte,v,s,.5);q=sp*np.sqrt(15/dte) if scale else sp;d=h/375*365/252
        a=e.bs_option_price(S,K,dte,v,s)*(1+q/200);b=e.bs_option_price(X,K,max(dte-d,.1),v,s)*(1-q/200);buy=17000;sell=buy*b/a;n=sell-buy-e.calc_indian_option_charges(buy,sell)['total_charges'];net+=n;k='0-5' if dte<6 else '6-12' if dte<13 else '13-20' if dte<21 else '21+';x=B.setdefault(k,[0,0]);x[0]+=1;x[1]+=n
    return round(net),{k:(x[0],round(x[1]/x[0])) for k,x in B.items()}
R=build(T,15,1.005)
for a in((1,False,0),(1,True,0),(1,True,5),(0,False,0)): print(a,real(R,*a))
