import json,time,requests,io,pandas as pd,sys
sys.path.insert(0,'.')
import scanner_engine_time_filtered as eng
from datetime import datetime
H={**eng.dhan_headers(),"client-id":eng.DHAN_CLIENT_ID};U=eng.DHAN_BASE_URL
def p(path,b):
    time.sleep(.5);r=requests.post(U+path,headers=H,json=b,timeout=40);return r
inst=eng.load_dhan_instrument_map(["RELIANCE","IDEA","NIFTY","PAGEIND","GVT&D"]);print(inst)
def roll(s,a,b,strike="ATM",exp=1,flag="MONTH",side="CALL",iv="5"):
    i=inst[s];r=p("/charts/rollingoption",dict(exchangeSegment="NSE_FNO",interval=iv,securityId=int(i["securityId"]),instrument="OPTIDX" if s=="NIFTY" else "OPTSTK",expiryFlag=flag,expiryCode=exp,strike=strike,drvOptionType=side,requiredData=["open","high","low","close","iv","volume","strike","oi","spot"],fromDate=a,toDate=b))
    if r.status_code!=200:print(s,a,b,strike,exp,r.status_code,r.text[:200]);return
    d=r.json().get("data") or {};d=d.get("ce" if side=="CALL" else "pe") or {};t=d.get("timestamp") or []
    f=lambda x:str(datetime.fromtimestamp(x,eng.IST))[:16]
    days=sorted({f(x)[:10] for x in t});print(s,a,b,strike,"exp",exp,side,len(t),"bars",len(days),"days",days[:1],days[-1:],"strikes",sorted(set(d.get("strike") or []))[:6],"px",(d.get("open") or [])[:3],"iv",(d.get("iv") or [])[:2],"spot",(d.get("spot") or [])[:2],f(t[0]) if t else "")
roll("RELIANCE","2026-11-02","2026-11-04")
for a,b in(("2026-11-02","2026-11-10"),("2026-11-02","2026-12-01"),("2026-10-01","2026-12-01"),("2026-01-05","2026-02-03")):roll("RELIANCE",a,b)
for st in("ATM+1","ATM-1","ATM+2","ATM-3"):roll("RELIANCE","2026-11-02","2026-12-01",st)
for e in(0,1,2):roll("RELIANCE","2026-11-20","2026-12-04","ATM",e)
roll("PAGEIND","2026-11-02","2026-12-01",side="PUT");roll("IDEA","2026-11-02","2026-12-01");roll("NIFTY","2026-11-02","2026-12-01")
roll("RELIANCE","2026-12-21","2026-12-31")
m=pd.read_csv(io.StringIO(requests.get(eng.SCRIP_MASTER_URL,timeout=60).text),low_memory=False);m.columns=[c.strip() for c in m.columns]
o=m[(m.SEM_INSTRUMENT_NAME=="OPTSTK")&(m.SEM_EXM_EXCH_ID=="NSE")];print(o.columns.tolist());print(o.SEM_EXPIRY_DATE.str[:10].value_counts().head(6));q=o[o.SEM_TRADING_SYMBOL.str.startswith("RELIANCE-")].sort_values(["SEM_EXPIRY_DATE","SEM_STRIKE_PRICE"]);print(q[["SEM_SMST_SECURITY_ID","SEM_TRADING_SYMBOL","SEM_LOT_UNITS","SEM_STRIKE_PRICE","SEM_OPTION_TYPE","SEM_EXPIRY_DATE"]].iloc[60:64].to_string())
x=q[(q.SEM_STRIKE_PRICE==1220)&(q.SEM_OPTION_TYPE=="CE")].iloc[0]
r=p("/charts/intraday",dict(securityId=str(x.SEM_SMST_SECURITY_ID),exchangeSegment="NSE_FNO",instrument="OPTSTK",interval="5",oi=False,fromDate="2026-12-01",toDate="2026-12-31"));j=r.json();print(x.SEM_TRADING_SYMBOL,r.status_code,len(j.get("timestamp",[])),[str(datetime.fromtimestamp(t,eng.IST))[:16] for t in (j.get("timestamp") or [])[:1]+(j.get("timestamp") or [])[-1:]],(j.get("open") or [])[-3:])
t0=time.time();c=[0,0]
for k in range(40):
    r=requests.post(U+"/charts/rollingoption",headers=H,json=dict(exchangeSegment="NSE_FNO",interval="5",securityId=int(inst["RELIANCE"]["securityId"]),instrument="OPTSTK",expiryFlag="MONTH",expiryCode=1,strike="ATM",drvOptionType="PUT",requiredData=["open","strike"],fromDate="2026-08-03",toDate="2026-08-20"),timeout=40);c[r.status_code!=200]+=1
print("speed",round(time.time()-t0,1),c)
