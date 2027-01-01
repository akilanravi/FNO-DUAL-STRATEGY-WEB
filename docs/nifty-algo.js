"use strict";
/* Tab "NIFTY algo" of index.html. Strategy 1: nifty_algo_live.json (paper trading, nifty_algo.py) and nifty_algo_bt.json (backtest, real Dhan premiums). Strategy 2: the same with nifty_algo2. S.na = 1 or 2 is the one shown.
   Uses the helpers of index.html: S, E, rs, short, cl, nice, seg, pick. */
let NB={};
const nCh=(b,s)=>{const t=(b+s)*.0003553+(b+s)*1e-6;return 40+t+s*.0015+b*.00003+.18*(40+t)};
const nT=m=>`${String(Math.floor(m/60)).padStart(2,"0")}:${String(m%60).padStart(2,"0")}`,nP=v=>v.toLocaleString("en-IN",{minimumFractionDigits:2,maximumFractionDigits:2});
const nBox=(l,v,c="")=>`<div>${l}<b class="${c}">${v}</b></div>`,nWhy={"NIFTY stop":["STOP","Stop"],"ATR trail":["TARGET","ATR trail"],"15:15 exit":["EOD","15:15 exit"],"Target":["TARGET","Target"]};
const nTb=(h,r)=>`<div class="wrap"><table class="tr"><thead><tr>${h.map(x=>`<th${x[1]?' class="n"':""}>${x[0]}</th>`).join("")}</tr></thead><tbody>${r.map(c=>`<tr>${c.map((v,i)=>`<td data-l="${h[i][0]}"${h[i][1]?' class="n"':""}>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const nSide=s=>`<b class="${s==="CE"?"up":"dn"}">${s}</b>`,nNet=v=>`<b class="${cl(v)}">${rs(v)}</b>`,nTag=w=>`<span class="r ${nWhy[w][0]}">${nWhy[w][1]}</span>`;
function nSum(L){let net=0,w=0,pk=0,dd=0;for(const t of L){net+=t.net;w+=t.net>0;pk=Math.max(pk,net);dd=Math.max(dd,pk-net)}return{n:L.length,net,w,dd,avg:L.length?net/L.length:0}}
function nPaper(J,two){
 const c=J.check,p=J.pos,T=J.trades.filter(t=>t.day===J.day),A=nSum(J.trades),today=new Date(Date.now()+198e5).toISOString().slice(0,10)===J.day;
 const cap={ascending:"Ascending",descending:"Descending",inside:"Inside",outside:"Outside"};
 const head=!J.day?J.msg:p?`${p.strike} ${p.side} is open: ${rs(p.net)} at ${p.at}`:`${J.msg}${T.length?`. ${today?"Today":nice(J.day)}: ${rs(J.done)}`:""}`;
 return`<h2 style="margin-top:18px">Strategy ${two?2:1}: daily paper trade, 5 lots, 50 points in the money</h2><p class="mu sm" style="margin:2px 0 10px">Bought at Dhan's live ask price and sold at the live bid price. No real order is sent.</p>
 <div class="best"><p>${E(head)}</p><p class="mu">${c?`${today?"Today":nice(J.day)}: ${c.ok?"trade allowed":"no trade day"}. India VIX ${c.vix}, weekly CPR ${cap[c.weekly_cpr]||""}, daily CPR ${cap[c.daily_cpr]||""}.`:""} ${J.updated_ist?`Updated ${J.updated_ist.slice(11)} IST, about every 15 minutes and at every entry and exit.`:""}</p></div>
 ${p?nTb([["Open trade"],["Rule"],["Bought","n"],["Now","n"],["NIFTY in","n"],["NIFTY now","n"],["Stop"],...(two?[["Target","n"]]:[]),["P&L","n"]],[[`${p.strike} ${nSide(p.side)}`,`${E(p.rule)}, ${p.time.slice(0,5)}`,nP(p.buy),nP(p.now),nP(p.spot),nP(p.nifty),`${nP(p.stop)}${two?"":p.locked?" (ATR trail)":" (0.25%)"}`,...(two?[nP(p.target)]:[]),nNet(p.net)]]):""}
 ${J.days.length?`<div class="sum" style="margin-top:14px">${nBox("Total P&L",rs(A.net),cl(A.net))}${nBox("Days",J.days.length)}${nBox("Trades",A.n)}${nBox("Winning trades",A.n?Math.round(100*A.w/A.n)+"%":"-")}${nBox("Worst fall","₹"+Math.round(A.dd).toLocaleString("en-IN"))}</div>`:""}
 ${J.trades.length?nTb([["Day"],["Option"],["Rule"],["Entry"],["Exit"],["Result"],["P&L","n"]],[...J.trades].reverse().slice(0,40).map(t=>[nice(t.day,{day:"numeric",month:"short"}),`${t.strike} ${nSide(t.side)}`,E(t.rule),`${t.in.slice(0,5)} at ${nP(t.buy)}`,`${t.out.slice(0,5)} at ${nP(t.sell)}`,nTag(t.why),nNet(t.net)])):""}
 ${J.days.some(d=>!d.n)?`<p class="mu sm" style="margin-top:8px">Days without a trade: ${J.days.filter(d=>!d.n).slice(-10).map(d=>nice(d.day,{day:"numeric",month:"short"})+(d.note?` (${E(d.note.toLowerCase())})`:"")).join(", ")}.</p>`:""}`}
function nBack(two){
 const B=NB[two?2:1],lots=+S.nl||5,q=65*lots,gap=+S.ng||0,all=B.trades.map(a=>Object.fromEntries(B.cols.map((c,i)=>[c,a[i]])));
 const L=all.filter(t=>t.kind==="R").map(t=>({...t,b:t.buy,s:t.sell,net:(t.sell-t.buy-gap)*q-nCh(t.buy*q,t.sell*q)}));
 const X=nSum(L),Y=[...new Set(L.map(t=>t.day.slice(0,4)))],D={};for(const t of L){const x=D[t.day]||(D[t.day]={n:0,net:0});x.n++;x.net+=t.net}
 const M=[...new Set(L.map(t=>t.day.slice(0,7)))],mon=M.includes(S.nm)?S.nm:M[M.length-1],inM=L.filter(t=>t.day.startsWith(mon)),worst=Math.min(...Object.values(D).map(x=>x.net)),cost=L.map(t=>t.b*q).sort((a,b)=>a-b),d0=S.nd&&S.nd.startsWith(mon)?S.nd:"";
 const [y,m]=mon.split("-").map(Number),N=new Date(y,m,0).getDate();let cal=["Mon","Tue","Wed","Thu","Fri"].map(x=>`<div class="h">${x}</div>`).join(""),first=1;
 for(let i=1;i<=N;i++){const w=new Date(y,m-1,i).getDay(),k=`${mon}-${String(i).padStart(2,"0")}`,x=D[k];if((w===0||w===6)&&!x)continue;const st=first?` style="grid-column:${w===0||w===6?5:w}"`:"";first=0;
  cal+=x?`<button class="d ${x.net>0?"p":"l"}" data-k="nd" data-x="${d0===k?"":k}"${st} aria-pressed="${d0===k}"><span class="k">${i}</span><b>${short(x.net)}</b>${x.n} trade${x.n>1?"s":""}</button>`:`<div class="d x"${st}><span class="k">${i}</span></div>`}
 const money=v=>"₹"+Math.round(v).toLocaleString("en-IN"),mn=x=>nice(x+"-01",{month:"long",year:"numeric"}),why=["Stop","15:15 exit",two?"Target":"ATR trail"],wc=["STOP","EOD","TARGET"];
 const note=`<b>Real Dhan premiums, option 50 points in the money.</b> ${L.length.toLocaleString("en-IN")} of ${all.length.toLocaleString("en-IN")} trades have a price; the others are left out.`;
 const G=new Set(B.green),dn=Object.entries(D),pd=dn.filter(x=>x[1].net>0),ld=dn.filter(x=>x[1].net<=0),sum=a=>a.reduce((x,y)=>x+y[1].net,0),gn=a=>a.filter(x=>G.has(x[0])).length,lk=new Set(L.filter(t=>t.exit>0).map(t=>t.day)).size,dr=(n,x)=>[n,x[0].toLocaleString("en-IN"),x[1],x[0]-x[1]];
 const at=g=>nSum(L.map(t=>({net:(t.s-t.b-g)*q-nCh(t.b*q,t.s*q)}))),g1=at(1),late=nSum(L.filter(t=>t.day>="2025-07-01")),stop=nSum(L.filter(t=>t.exit<0)).avg;
 const verdict=`<div class="best"><p>Paper trade only. Not proven for real money yet.</p><p class="mu">With real premiums the test made ${rs(at(0).net)}. If buying and selling costs ₹1 per unit more, that becomes ${rs(g1.net)}. Since July 2025 the average trade made ${rs(late.avg)}.</p></div>`;
 return`<h2 style="margin-top:30px">Strategy ${two?2:1}: backtest, ${nice(B.first,{month:"short",year:"numeric"})} to ${nice(B.last,{month:"short",year:"numeric"})}</h2>
 <div class="bar">${seg("nl",[[5,"5 lots"],[1,"1 lot"]])}${pick("ng","Bid/ask gap",[[0,"Not included"],[1,"₹1 per unit"]])}</div>
 <div class="msg sm" style="margin:0 0 12px">${note}</div>
 ${verdict}<div class="sum">${nBox("P&L after charges",short(X.net),cl(X.net))}${nBox("Trades",X.n.toLocaleString("en-IN"))}${nBox("Winning trades",Math.round(100*X.w/X.n)+"%")}${nBox("Average per trade",rs(X.avg),cl(X.avg))}${nBox("Worst fall",money(X.dd))}${nBox("Worst day",rs(worst),"dn")}${nBox("Usual money per trade",money(cost[cost.length>>1]))}${nBox("Most money in one trade",money(cost[cost.length-1]))}</div>
 <h2 class="sec">Days</h2>${nTb([["Days"],["Number","n"],["Green","n"],["Not green","n"]],[dr("All days",B.dc.all),...(two?[]:[dr("No trade day (VIX and CPR)",B.dc.no)]),dr(two?"No signal":"Allowed, but no signal",B.dc.wait),dr("Traded",B.dc.trade),dr("Profit days",[pd.length,gn(pd)]),dr("Loss days",[ld.length,gn(ld)])])}
 <p class="mu sm" style="margin:8px 0 0">Average profit day ${rs(sum(pd)/pd.length)}, average loss day ${rs(sum(ld)/ld.length)}. ${two?`The target was reached on ${lk} days.`:`The ATR trail closed a trade above its entry level on ${lk} days.`} Green day: from 9:30, NIFTY moved 0.5% one way before 0.4% the other way.</p>
 <h2 class="sec">Year by year</h2>${nTb([["Year"],["P&L","n"],["Trades","n"],["Winning","n"],["Worst fall","n"]],Y.map(k=>{const x=nSum(L.filter(t=>t.day.startsWith(k)));return[k,nNet(x.net),x.n,Math.round(100*x.w/x.n)+"%",money(x.dd)]}))}
 <div class="bar">${pick("nm","Month",[...M].reverse().map(x=>[x,mn(x)])).replace(`value="${mon}"`,`value="${mon}" selected`)}</div><h2 style="margin-bottom:10px">${mn(mon)}: <span class="${cl(nSum(inM).net)}">${rs(nSum(inM).net)}</span></h2><div class="cal">${cal}</div><p class="mu sm" style="margin:8px 0 14px">Press a day to see only its trades.</p>
 ${nTb([["Day"],["Option"],["Rule"],["Entry"],["Exit"],["NIFTY"],["Result"],["P&L","n"]],inM.filter(t=>!d0||t.day===d0).reverse().map(t=>[nice(t.day,{day:"numeric",month:"short"}),`${t.strike} ${nSide(t.side>0?"CE":"PE")}`,two?"3x ATR candle":t.rule?"EMA cross":"Three candles",`${nT(t.in_min)} at ${nP(t.b)}`,`${nT(t.out_min)} at ${nP(t.s)}`,`${nP(t.nifty_in)} to ${nP(t.nifty_out)}`,`<span class="r ${wc[t.exit+1]}">${why[t.exit+1]}</span>`,nNet(t.net)]))}
${two?` <details><summary>Rules of Strategy 2</summary>
 <p><b>Signal, 5-minute candles:</b> the candle's high minus low is more than 3 × ATR(14). A green candle closing above EMA 200 buys CE. A red candle closing below EMA 200 buys PE.</p>
 <p><b>Entry:</b> as soon as that candle closes, 9:20 to 15:10. One trade at a time, at most 2 a day. Strike 50 points in the money, nearest weekly expiry.</p>
 <p><b>Exit, measured on NIFTY:</b> the stop is the signal candle's open. The target is the same distance the other way (1:1). Otherwise the exit is at 15:15.</p>
 <p>There is no VIX or CPR day check, so it can trade on the same day as Strategy 1.</p>`:` <details><summary>Rules of Strategy 1</summary>
 <p><b>Day check:</b> no trade when yesterday's India VIX closed below 11.25, or below 11.75 when weekly and daily CPR are both ascending. ${B.no_trade} of ${B.days.toLocaleString("en-IN")} days were left out.</p>
 <p><b>Three candles, first choice, 10:00 to 14:30:</b> three 15-minute candles of one colour, close on the same side of the daily CPR, ADX(14) on 15 minutes below 20. Green buys CE, red buys PE.</p>
 <p><b>EMA cross, second choice, 10:30 to 14:30:</b> EMA 9 crosses EMA 21 on 5 minutes. Up buys CE, down buys PE. Used only when ADX(14) on 5 minutes is 25 or more, and until a three-candle signal has come that day.</p>
 <p><b>Exit, measured on NIFTY:</b> stop 0.25%. After 0.3% in favour the stop trails 3 × ATR(14) of 5-minute candles behind the best price and only moves in favour. Otherwise the exit is at 15:15. One trade at a time, strike 50 points in the money, nearest weekly expiry.</p>`}
 <p><b>Not included:</b> the ₹5,000 profit and ₹2,000 loss day limits. With ${lots} lot${lots>1?"s":""} one average stop is about ${money(-stop)}.</p>
 <p>Every date uses today's lot size of 65 and today's charges. ${two?"The rules come from a video and were not tuned here, but the same kind of test can still look better than real trading":"The rules were chosen on these same years, so the future will usually be weaker than the test"}.</p></details>`}
async function vN(){S.nl??=5;S.ng??=0;S.na??=1;
 const k=+S.na,two=k===2,f="nifty_algo"+(two?2:""),t="?t="+Date.now(),[l,b]=await Promise.all([fetch(f+"_live.json"+t),NB[k]&&Date.now()-NB[k].at<3e5?null:fetch(f+"_bt.json"+t)]);
 if(b){if(!b.ok)throw Error("backtest file");NB[k]=await b.json();NB[k].at=Date.now()}
 return`<div class="bar" style="margin-top:18px">${seg("na",[[1,"Strategy 1"],[2,"Strategy 2"]])}</div>`+nPaper(await l.json(),two)+nBack(two)}
