import json,time,requests,sys
sys.path.insert(0,'.')
import scanner_engine_time_filtered as eng
from datetime import datetime
H={**eng.dhan_headers(),"client-id":eng.DHAN_CLIENT_ID};U=eng.DHAN_BASE_URL
f=lambda x:str(datetime.fromtimestamp(x,eng.IST))[:16]
def p(path,b):
    for k in range(6):
        time.sleep(1.2);r=requests.post(U+path,headers=H,json=b,timeout=40)
        if r.status_code!=429:return r
        time.sleep(6)
    return r
r=p("/charts/intraday",dict(securityId="133151",exchangeSegment="NSE_FNO",instrument="OPTSTK",interval="5",oi=False,fromDate="2026-12-28",toDate="2026-12-31"));j=r.json();print(r.status_code,len(j.get("timestamp",[])),[f(t) for t in j.get("timestamp",[])[:8]],[f(t) for t in j.get("timestamp",[])[-5:]])
def roll(a,b,strike="ATM",exp=1,sid=2885,ins="OPTSTK",flag="MONTH"):
    r=p("/charts/rollingoption",dict(exchangeSegment="NSE_FNO",interval="5",securityId=sid,instrument=ins,expiryFlag=flag,expiryCode=exp,strike=strike,drvOptionType="CALL",requiredData=["open","close","strike","iv","spot"],fromDate=a,toDate=b));d=(r.json().get("data") or {}).get("ce") or {} if r.status_code==200 else {}
    t=d.get("timestamp") or [];print(a,b,strike,exp,ins,flag,r.status_code,len(t),sorted({f(x)[:10] for x in t}),sorted(set(d.get("strike") or []))[:5],(d.get("open") or [])[:2],(d.get("spot") or [])[:2],r.text[:120] if not t else "",flush=True)
for a,b in(("2026-11-02","2026-11-03"),("2026-11-02","2026-11-04"),("2026-11-02","2026-11-06"),("2026-11-02","2026-11-16"),("2026-11-02","2026-12-01"),("2026-12-22","2026-12-23"),("2026-02-10","2026-02-11")):roll(a,b)
for e in(1,2):roll("2026-12-28","2026-12-29",exp=e)
roll("2026-11-02","2026-11-03","ATM+1");roll("2026-11-02","2026-11-03","ATM",1,13,"OPTIDX","MONTH")
r=p("/marketfeed/ltp",{"NSE_FNO":[133150,133151]});print("ltp",r.status_code,r.text[:200])
