import time, requests, option_premium as P, scanner_engine_time_filtered as eng
from datetime import datetime
inst=eng.load_dhan_instrument_map(eng.WATCHLIST); H={**eng.dhan_headers(),"client-id":eng.DHAN_CLIENT_ID}
def q(s="RELIANCE",a="2026-11-02",b="2026-11-03",iv="1",code=1,st="ATM",req=("close","volume","strike","spot"),side="CALL",flag="MONTH"):
    return requests.post(eng.DHAN_BASE_URL+"/charts/rollingoption",headers=H,json=dict(exchangeSegment="NSE_FNO",interval=iv,securityId=int(inst[s]["securityId"]),instrument="OPTSTK",expiryFlag=flag,expiryCode=code,strike=st,drvOptionType=side,requiredData=list(req),fromDate=a,toDate=b),timeout=40)
def show(n,r):
    d=((r.json().get("data") or {}).get("ce") or {}) if r.status_code==200 else {}
    t=d.get("timestamp") or []; print("LIM",n,r.status_code,len(t),sorted({str(datetime.fromtimestamp(x,P.IST).date()) for x in t})[:12] if t else r.text[:160],flush=True); time.sleep(3)
for n,k in {"2 days":{}, "Mon-Fri":dict(b="2026-11-06"),"Mon to next Mon":dict(b="2026-11-09"),"3 days":dict(b="2026-11-04"),"30 days":dict(b="2026-12-01"),"5m Mon-Fri":dict(b="2026-11-06",iv="5"),"after expiry cycle Dec 1-10":dict(a="2026-12-01",b="2026-12-10"),"Oct 1-25":dict(a="2026-10-01",b="2026-10-25"),"int code str":dict(b="2026-11-06",req=("close",)),"2022":dict(a="2022-03-07",b="2022-03-08"),"2022-01":dict(a="2022-01-03",b="2022-01-04"),"code2 week":dict(b="2026-11-06",code=2)}.items(): show(n,q(**k))
L=list(inst)[5:]
for gap in (.25,.5,.7,1.0,1.3):
    time.sleep(12); c={}; t0=time.time()
    for i in range(45):
        x=time.time(); r=q(s=L[i%len(L)]); c[r.status_code]=c.get(r.status_code,0)+1; time.sleep(max(0,gap-(time.time()-x)))
    print("LIM gap",gap,c,"per s",round(45/(time.time()-t0),2),"head",{k:v for k,v in r.headers.items() if "limit" in k.lower() or "retry" in k.lower()},flush=True)
