import json, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import altair as alt
from agent_team import evaluate_team
from ollama_agents import ollama_status, run_ollama_team, evaluate_reports, record_evaluation, load_evaluation
from verification import build_verified_snapshot, audit_agent_reports
from fundamental_validation import validate_fundamentals
from fundamental_scorecard import build_fundamental_scorecard

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "paper_account.json"
START_CASH = 10000.0
DEFAULT = ["VOO","SPY","QQQ","AAPL","MSFT","NVDA","AMZN","GOOGL","TSLA"]

st.set_page_config(page_title="Stonks AI", page_icon="📈", layout="wide")
st.title("📈 STONKS AI")
st.caption("Local Ollama multi-agent research · Rule-based paper trading · No live orders")
st.warning("PAPER TRADING ONLY. No live brokerage connection or real order execution. This is educational software, not financial advice. Data may be delayed or incomplete.")

@st.cache_data(ttl=300, show_spinner=False)
def prices(ticker, period):
    d = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    return d.dropna(subset=["Close"]) if d is not None and not d.empty else pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def profile(ticker):
    try: return yf.Ticker(ticker).get_info() or {}
    except Exception: return {}

@st.cache_data(ttl=900, show_spinner=False)
def news(ticker):
    try: return yf.Ticker(ticker).news or []
    except Exception: return []


@st.cache_data(ttl=3600, show_spinner=False)
def fundamentals(ticker):
    """Yahoo Finance provider-reported annual and quarterly statements; not independently audited."""
    out = {"ticker": ticker, "provider": "Yahoo Finance via yfinance",
           "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "quality": "PROVIDER-REPORTED — NOT INDEPENDENTLY VERIFIED",
           "metrics": {}, "statements": {"annual": {}, "quarterly": {}},
           "period_end": None, "errors": []}
    try:
        obj = yf.Ticker(ticker)
        info = obj.get_info() or {}
        metric_keys = ["marketCap","enterpriseValue","trailingPE","forwardPE","priceToBook",
            "priceToSalesTrailing12Months","enterpriseToEbitda","enterpriseToRevenue","profitMargins",
            "operatingMargins","grossMargins","returnOnEquity","returnOnAssets","debtToEquity",
            "currentRatio","quickRatio","totalRevenue","revenueGrowth","earningsGrowth","freeCashflow",
            "operatingCashflow","totalDebt","totalCash","sharesOutstanding","dividendYield","beta"]
        for key in metric_keys:
            value=info.get(key)
            if isinstance(value,(int,float)) and math.isfinite(float(value)):
                out["metrics"][key]=float(value)
        datasets={
          "annual":[("income_statement",lambda:obj.financials),("balance_sheet",lambda:obj.balance_sheet),("cash_flow",lambda:obj.cashflow)],
          "quarterly":[("income_statement",lambda:obj.quarterly_financials),("balance_sheet",lambda:obj.quarterly_balance_sheet),("cash_flow",lambda:obj.quarterly_cashflow)]
        }
        for cadence, entries in datasets.items():
            for name,getter in entries:
                try: frame=getter()
                except Exception as exc:
                    out["errors"].append(f"{cadence}.{name}: {str(exc)[:160]}"); continue
                if frame is None or frame.empty:
                    out["errors"].append(f"{cadence}.{name}: unavailable"); continue
                cols=list(frame.columns[:8 if cadence=="quarterly" else 5])
                if cols and out["period_end"] is None:
                    out["period_end"]=str(cols[0].date()) if hasattr(cols[0],"date") else str(cols[0])
                rows={}
                for label in frame.index:
                    vals=[]
                    for col in cols:
                        x=frame.loc[label,col]
                        try: vals.append(float(x) if pd.notna(x) else None)
                        except Exception: vals.append(None)
                    if any(v is not None for v in vals): rows[str(label)]=vals
                out["statements"][cadence][name]={"periods":[str(c.date()) if hasattr(c,"date") else str(c) for c in cols],"rows":rows}
    except Exception as exc: out["errors"].append(str(exc)[:240])
    out["available_statement_count"]=len(out["statements"]["annual"])
    out["available_quarterly_statement_count"]=len(out["statements"]["quarterly"])
    out["available_metric_count"]=len(out["metrics"])
    return out

def _fundamental_display_name(key):
    return {
        "marketCap":"Market capitalization", "enterpriseValue":"Enterprise value",
        "trailingPE":"Trailing P/E", "forwardPE":"Forward P/E", "priceToBook":"Price / book",
        "priceToSalesTrailing12Months":"Price / sales", "enterpriseToEbitda":"EV / EBITDA",
        "enterpriseToRevenue":"EV / revenue", "profitMargins":"Net profit margin",
        "operatingMargins":"Operating margin", "grossMargins":"Gross margin",
        "returnOnEquity":"Return on equity", "returnOnAssets":"Return on assets",
        "debtToEquity":"Debt / equity", "currentRatio":"Current ratio",
        "quickRatio":"Quick ratio", "totalRevenue":"Revenue", "revenueGrowth":"Revenue growth",
        "earningsGrowth":"Earnings growth", "freeCashflow":"Free cash flow",
        "operatingCashflow":"Operating cash flow", "totalDebt":"Total debt",
        "totalCash":"Cash and equivalents", "sharesOutstanding":"Shares outstanding",
        "dividendYield":"Dividend yield (provider unit; verify)", "beta":"Beta"
    }.get(key, key)

def indicators(d):
    d=d.copy(); c=d.Close
    d["SMA20"]=c.rolling(20).mean()
    d["SMA50"]=c.rolling(50).mean()
    d["SMA200"]=c.rolling(200).mean()
    delta=c.diff()
    gain=delta.clip(lower=0).rolling(14).mean()
    loss=(-delta.clip(upper=0)).rolling(14).mean()
    rs=gain/loss.replace(0,np.nan)
    d["RSI"]= (100-100/(1+rs)).fillna(50)
    d["R21"]=c.pct_change(21); d["R63"]=c.pct_change(63)
    d["VOL20"]=c.pct_change().rolling(20).std()*np.sqrt(252)
    return d

def last(s):
    s=s.dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")

def blank():
    return {"cash":START_CASH,"positions":{},"trades":[],"equity_history":[],
            "settings":{"max_trade_pct":5.0,"max_position_pct":10.0,"max_positions":5}}

def load_state():
    if not STATE_FILE.exists(): return blank()
    try:
        x=json.loads(STATE_FILE.read_text())
        b=blank()
        for k,v in b.items(): x.setdefault(k,v)
        for k,v in b["settings"].items(): x["settings"].setdefault(k,v)
        return x
    except Exception: return blank()

def save(s): STATE_FILE.write_text(json.dumps(s,indent=2))

def value(s, px):
    return float(s["cash"])+sum(p["shares"]*px.get(t,p["last"]) for t,p in s["positions"].items())

def log(s,t,side,shares,price,reason):
    s["trades"].append({"time_utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "ticker":t,"side":side,"shares":shares,"price":price,
                        "notional":shares*price,"reason":reason})

def buy(s,t,p,reason,px):
    stg=s["settings"]; eq=value(s,px)
    if t in s["positions"]: return False,"Already holding this ticker."
    if len(s["positions"])>=stg["max_positions"]: return False,"Maximum open positions reached."
    budget=min(eq*stg["max_trade_pct"]/100,eq*stg["max_position_pct"]/100,s["cash"])
    shares=math.floor(budget/p*10000)/10000 if p>0 else 0
    if shares<=0: return False,"Trade size is zero."
    cost=shares*p; s["cash"]-=cost
    s["positions"][t]={"shares":shares,"avg":p,"last":p}
    log(s,t,"BUY",shares,p,reason)
    return True,f"Paper BUY {shares:.4f} {t} at ${p:.2f}"

def sell(s,t,p,reason):
    pos=s["positions"].pop(t,None)
    if not pos: return False,"No open position."
    shares=pos["shares"]; s["cash"]+=shares*p
    log(s,t,"SELL",shares,p,reason)
    return True,f"Paper SELL {shares:.4f} {t} at ${p:.2f}"

def analyse(t,d):
    c=d.Close.dropna()
    if len(c)<200: return None
    p=float(c.iloc[-1]); sma50=last(d.SMA50); sma200=last(d.SMA200)
    rsi=last(d.RSI); r21=last(d.R21); r63=last(d.R63); vol=last(d.VOL20)
    score=0; why=[]; risks=[]
    if r21>=.05: score+=2; why.append("21-session price gain is at least 5%")
    elif r21<0: risks.append("negative 21-session momentum")
    if r63>0: score+=1; why.append("63-session price return is positive")
    if p>sma50: score+=1; why.append("price is above 50-day average")
    else: risks.append("price is below 50-day average")
    if sma50>sma200: score+=1; why.append("50-day average is above 200-day average")
    else: risks.append("50-day average is not above 200-day average")
    if rsi>=70: score-=1; risks.append("RSI is high")
    if rsi<=30: risks.append("RSI is low; weakness may persist")
    if vol>.60: risks.append("recent annualized volatility exceeds 60%")
    trend="Uptrend" if p>sma200 and sma50>sma200 else ("Below 200-day average" if p<sma200 else "Mixed")
    return {"Ticker":t,"Price":p,"21d":r21,"63d":r63,"RSI":rsi,"SMA50":sma50,
            "SMA200":sma200,"Volatility":vol,"Score":score,"Trend":trend,
            "Why":why or ["No positive conditions from this simple rule set"],"Risks":risks}

def signal(d):
    r=d.dropna(subset=["SMA50","SMA200","RSI"]).iloc[-1]
    if r.SMA50>r.SMA200 and 40<=r.RSI<=68 and r.Close>r.SMA50:
        return "BUY","Trend and RSI entry filters passed."
    if r.SMA50<r.SMA200 or r.RSI>=75:
        return "EXIT","Trend weakened or RSI reached 75."
    return "HOLD","No entry/exit condition."

def run_agent(s, analyses, hs, px):
    events=[]
    for t in list(s["positions"]):
        if t not in hs: continue
        p=px[t]; entry=s["positions"][t]["avg"]; sig,why=signal(hs[t])
        change=p/entry-1
        if change<=-.08 or change>=.15 or sig=="EXIT":
            reason="8% paper stop" if change<=-.08 else ("15% paper target" if change>=.15 else why)
            ok,msg=sell(s,t,p,reason)
            if ok: events.append(msg)
    for a in sorted(analyses,key=lambda x:x["Score"],reverse=True):
        t=a["Ticker"]
        if t=="VOO" or t not in hs or t in s["positions"] or a["Score"]<3: continue
        sig,why=signal(hs[t])
        if sig=="BUY":
            ok,msg=buy(s,t,a["Price"],f"Rule-based paper agent: score {a['Score']}/5. {why}",px)
            if ok: events.append(msg)
        if len(s["positions"])>=s["settings"]["max_positions"]: break
    if not events: events=["No paper orders: no ticker met all entry/exit rules."]
    s["equity_history"].append({"date":datetime.now(timezone.utc).date().isoformat(),"equity":value(s,px)})
    save(s); return events

st.sidebar.header("Watchlist")
raw=st.sidebar.text_area("Tickers",", ".join(DEFAULT),height=90)
tickers=list(dict.fromkeys(x.strip().upper() for x in raw.replace("\n",",").split(",") if x.strip()))
if "VOO" not in tickers: tickers.append("VOO")
period=st.sidebar.selectbox("History",["1y","2y","5y"],index=1)
if st.sidebar.button("Refresh market data"): st.cache_data.clear(); st.rerun()
state=load_state()
hist={}; errors={}
with st.spinner("Loading market data…"):
    for t in tickers:
        try:
            d=prices(t,period)
            if not d.empty: hist[t]=indicators(d)
            else: errors[t]="No data returned"
        except Exception as e: errors[t]=str(e)
if errors:
    with st.expander("Data issues"):
        for t,e in errors.items(): st.write(f"{t}: {e}")
if not hist: st.error("No data loaded. Check internet connection and ticker symbols."); st.stop()

analyses=[a for t,d in hist.items() if (a:=analyse(t,d)) is not None]
px={t:float(d.Close.iloc[-1]) for t,d in hist.items()}
equity=value(state,px)
df=pd.DataFrame([{"Ticker":a["Ticker"],"Price":a["Price"],"21-session change":a["21d"],
                  "63-session change":a["63d"],"RSI":a["RSI"],"Trend":a["Trend"],
                  "Research score":a["Score"],"Volatility":a["Volatility"]} for a in analyses])
tabs=st.tabs(["Dashboard","Agent team","Paper trading","Backtest","Fundamentals","Company & news","Guide & controls"])

with tabs[0]:
    st.subheader("Account and market overview")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Paper equity",f"${equity:,.2f}")
    c2.metric("Paper cash",f"${state['cash']:,.2f}")
    c3.metric("Open positions",len(state["positions"]))
    c4.metric("Position value",f"${equity-state['cash']:,.2f}")
    if "VOO" in hist: st.metric("VOO 21-session change",f"{last(hist['VOO'].R21):+.2%}")
    st.dataframe(df.style.format({"Price":"${:,.2f}","21-session change":"{:+.2%}",
        "63-session change":"{:+.2%}","RSI":"{:.1f}","Volatility":"{:.1%}"}),
        use_container_width=True,hide_index=True)
    selected=st.selectbox("Chart ticker",list(hist))
    d=hist[selected].tail(260).reset_index()
    datecol="Date" if "Date" in d.columns else d.columns[0]
    melted=d.melt(id_vars=[datecol],value_vars=["Close","SMA50","SMA200"],var_name="Line",value_name="Price")
    chart=alt.Chart(melted.dropna()).mark_line().encode(
        x=alt.X(f"{datecol}:T",title="Date"),y=alt.Y("Price:Q",title="Adjusted price (USD)"),
        color="Line:N",tooltip=[alt.Tooltip(f"{datecol}:T"),"Line",alt.Tooltip("Price:Q",format="$.2f")]
    ).properties(height=340)
    st.altair_chart(chart,use_container_width=True)


with tabs[1]:
    st.subheader("Multi-model local AI agent team")
    st.write("Five AI roles collaborate using your three local models. Model assignments are configurable below.")
    with st.expander("Ollama connection and model assignments", expanded=True):
        ollama_url=st.text_input("Ollama address","http://localhost:11434",key="ollama_url")
        if st.button("Test Ollama connection"):
            ok,detail=ollama_status(ollama_url)
            if ok:
                st.success("Connected to Ollama.")
                st.session_state["installed_ollama_models"]=detail
                st.write("Installed models:",", ".join(detail) if detail else "No models reported")
            else:
                st.error("Could not reach Ollama. Open the Ollama app or run `ollama serve` in PowerShell.")
                st.code(str(detail))
        models=st.session_state.get("installed_ollama_models",[])
        if not models:
            ok,det=ollama_status(ollama_url)
            if ok: models=det; st.session_state["installed_ollama_models"]=det
        if models:
            def choose(label, default, key):
                idx=models.index(default) if default in models else 0
                return st.selectbox(label,models,index=idx,key=key)
            st.caption("Assign each role an installed local model. Suggested assignments are preselected when names match your Ollama installation.")
            role_models={
              "Market Analyst":choose("Market Analyst","qwen3:8b","model_market"),
              "Stock Research Analyst":choose("Financial Research Analyst","Melioda96/Qwen-Open-Finance-R-8B","model_research"),
              "Technical Analyst":choose("Technical Analyst","qwen3:8b","model_technical"),
              "Risk Manager":choose("Risk Manager","qwen3:8b","model_risk"),
              "Supervisor":choose("Senior Analyst / Supervisor","qwen3.8:27b","model_supervisor")}
        else:
            role_models=None
            st.info("Click Test Ollama connection to load your installed model names. You can also verify them with `ollama list` in PowerShell.")
        st.caption("Suggested setup: Qwen3:8B for routine roles, Qwen Open Finance R 8B for financial research, and Qwen3.8:27B for the supervisor. Large models can take several minutes.")
        st.caption("Stonks requests concise final answers and disables extended thinking for speed where the model/API supports it.")
    if analyses:
        selected=st.selectbox("Inspect ticker",[a["Ticker"] for a in analyses],key="team_ticker")
        a=next(x for x in analyses if x["Ticker"]==selected)
        d=hist[selected]
        latest=d.dropna(subset=["SMA50","SMA200","RSI"]).iloc[-1]
        technical_ok=bool(latest.Close>latest.SMA50 and latest.SMA50>latest.SMA200 and 40<=latest.RSI<=68)
        reports=evaluate_team(a,{"technical_ok":technical_ok})
        verified = build_verified_snapshot(a)
        st.markdown("### Python-verified facts")
        st.caption("These values and relationships are calculated by Stonks before AI analysis. Python is authoritative for arithmetic; AI commentary cannot override these checks.")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("21-session return", f"{verified['returns']['21_session_pct']:+.2f}%")
        v2.metric("63-session return", f"{verified['returns']['63_session_pct']:+.2f}%")
        v3.metric("Annualized volatility", f"{verified['volatility_pct']:.2f}%")
        v4.metric("RSI (14)", f"{verified['rsi_14']:.2f}", verified["rsi_classification"].split(" ")[0].title())
        st.dataframe(pd.DataFrame([
            {"Check": "RSI classification", "Verified result": verified["rsi_classification"]},
            {"Check": "Price vs SMA50", "Verified result": verified["relationships"]["price_vs_sma50"]},
            {"Check": "Price vs SMA200", "Verified result": verified["relationships"]["price_vs_sma200"]},
            {"Check": "SMA50 vs SMA200", "Verified result": verified["relationships"]["sma50_vs_sma200"]},
            {"Check": "Trend classification", "Verified result": verified["trend_classification"]},
        ]), use_container_width=True, hide_index=True)
        with st.expander("Transparent rule-based checks (separate from AI opinions)"):
            for report in reports:
                with st.container(border=True):
                    st.markdown(f"**{report['agent']}** · `{report['status']}`")
                    st.write(report["finding"]); st.caption(report["detail"])
        st.markdown("### Run the five-role AI review")
        st.warning("AI output can be wrong. Agents receive role-specific selections of provider-reported financial data plus Python-verified market facts and data-quality warnings; they do not receive live filings or independently audited statements. Full retrieved statements remain available in the Fundamentals panel/export. Their outputs do not execute or authorize orders. Paper trading remains separate and manually triggered.")
        if st.button("Run multi-model AI team",type="primary",disabled=not bool(models)):
            with st.spinner("Running four specialist agents, then the supervisor. This may take a few minutes…"):
                try:
                    fund_data = fundamentals(selected)
                    fund_audit = validate_fundamentals(fund_data)
                    fund_scorecard = build_fundamental_scorecard(fund_data)
                    fund_data_for_ai = {**fund_data, "deterministic_quality_audit": fund_audit,
                                        "fundamental_scorecard": fund_scorecard}
                    specialist,supervisor=run_ollama_team(a,ollama_url,role_models, verified_snapshot=verified, fundamental_snapshot=fund_data_for_ai)
                    deterministic_audit = audit_agent_reports(specialist, verified)
                    model_scores = evaluate_reports(specialist, verified)
                    record_evaluation(model_scores)
                    st.session_state["ollama_model_scores"] = model_scores
                    st.session_state["ollama_reports"]=specialist
                    st.session_state["ollama_supervisor"]=supervisor
                    st.session_state["ollama_fact_audit"]=deterministic_audit
                    st.session_state["ollama_fundamental_audit"]=fund_audit
                    st.session_state["ollama_fundamental_scorecard"]=fund_scorecard
                    st.session_state["ollama_last_ticker"]=selected
                except Exception as e:
                    st.error("An Ollama model request failed. Check that all selected models are installed and Ollama is running.")
                    st.code(str(e))
        if st.session_state.get("ollama_last_ticker")==selected and st.session_state.get("ollama_reports"):
            st.markdown("### Specialist findings")
            for report in st.session_state["ollama_reports"]:
                with st.container(border=True):
                    st.markdown(f"**{report['agent']}** · `{report['model']}` · {report['seconds']} sec")
                    st.write(report["content"])
            scores = st.session_state.get("ollama_model_scores", [])
            st.markdown("### Structured model evaluation")
            st.caption("Scores measure four explicit structured claims against Python facts only. They are not a measure of overall investment-analysis quality.")
            if scores:
                st.dataframe(pd.DataFrame(scores), use_container_width=True, hide_index=True)
            audit = st.session_state.get("ollama_fact_audit", [])
            st.markdown("### Independent Python fact-check")
            st.caption("CHECK means a possible contradiction or incomplete response was detected; it is a review flag, not an automatic verdict. PASS means only that the implemented checks found no known issue.")
            if audit:
                for item in audit:
                    if item["status"] == "CHECK":
                        st.warning(item["message"])
                    else:
                        st.success(item["message"])
            else:
                st.success("No deterministic arithmetic or relationship issues were detected in the verified snapshot.")
            sup=st.session_state.get("ollama_supervisor",{})
            with st.container(border=True):
                st.markdown(f"### Senior Analyst / Supervisor · `{sup.get('model','')}` · {sup.get('seconds','')} sec")
                st.write(sup.get("content",""))
                try:
                    sup_obj = json.loads(sup.get("content", "{}"))
                    compression = sup_obj.get("context_compression", {})
                    if compression:
                        with st.expander("AI context compression and evidence manifest"):
                            st.caption(compression.get("note", ""))
                            st.write("Method:", compression.get("method", ""))
                            st.write("Full financial statements retained in app/export:", compression.get("full_financial_statements_retained_in_app", False))
                            st.write("Approximate specialist input characters:", compression.get("specialist_input_characters", {}))
                            st.write("Approximate Supervisor input characters:", compression.get("supervisor_input_characters", "Not recorded"))
                            st.json(compression.get("role_evidence_manifest", {}))
                except Exception:
                    pass
            history = load_evaluation()
            if history:
                with st.expander("Model evaluation history (saved locally)"):
                    hist_rows=[]
                    for run in history:
                        for row in run.get("results",[]):
                            hist_rows.append({"Run":run.get("timestamp"),"Agent":row.get("agent"),"Model":row.get("model"),"Score":row.get("score"),"Notes":row.get("notes")})
                    if hist_rows:
                        st.dataframe(pd.DataFrame(hist_rows),use_container_width=True,hide_index=True)
    st.download_button("Export research CSV",df.to_csv(index=False).encode(),"stonks_research.csv","text/csv")

with tabs[2]:
    st.subheader("Autonomous paper-trading simulator")
    st.info("Fictional $10,000 account stored locally in paper_account.json. No broker is connected.")
    settings=state["settings"]
    settings["max_trade_pct"]=st.slider("Maximum new trade (% of equity)",1.0,10.0,float(settings["max_trade_pct"]),0.5)
    settings["max_position_pct"]=st.slider("Maximum position (% of equity)",1.0,20.0,float(settings["max_position_pct"]),1.0)
    settings["max_positions"]=st.slider("Maximum open positions",1,10,int(settings["max_positions"]))
    save(state)
    st.write("Agent rules: entry requires research score ≥3, 50-day average above 200-day average, price above 50-day average, and RSI 40–68. Exit if trend weakens, RSI ≥75, paper loss reaches 8%, or paper gain reaches 15%.")
    if st.button("Run paper agent now",type="primary"):
        for msg in run_agent(state,analyses,hist,px): st.write(msg)
        st.rerun()
    if state["positions"]:
        rows=[]
        for t,p in state["positions"].items():
            mark=px.get(t,p["last"])
            rows.append({"Ticker":t,"Shares":p["shares"],"Entry":p["avg"],"Latest":mark,
                         "Unrealized P/L":(mark-p["avg"])*p["shares"]})
        st.markdown("**Open positions**")
        st.dataframe(pd.DataFrame(rows).style.format({"Shares":"{:.4f}","Entry":"${:,.2f}",
            "Latest":"${:,.2f}","Unrealized P/L":"${:+,.2f}"}),use_container_width=True,hide_index=True)
    if state["trades"]:
        trades=pd.DataFrame(state["trades"])
        st.markdown("**Trade ledger**")
        st.dataframe(trades.iloc[::-1],use_container_width=True,hide_index=True)
        st.download_button("Download paper ledger",trades.to_csv(index=False).encode(),"paper_trades.csv","text/csv")
    if st.button("Reset paper account to $10,000"):
        state=blank(); save(state); st.rerun()

with tabs[3]:
    st.subheader("Illustrative historical test")
    st.write("SMA50/SMA200 trend filter compared with buy-and-hold. Uses next-session returns after the prior close signal.")
    t=st.selectbox("Asset to test",list(hist),index=list(hist).index("SPY") if "SPY" in hist else 0)
    d=hist[t].dropna(subset=["SMA50","SMA200"]).copy()
    if len(d)>30:
        exposure=(d.SMA50>d.SMA200).astype(int).shift(1).fillna(0)
        daily=d.Close.pct_change().fillna(0)
        strat=exposure*daily
        curves=pd.DataFrame({"Date":d.index,"Trend strategy":(1+strat).cumprod().values,
                             "Buy and hold":(1+daily).cumprod().values})
        long=curves.melt("Date",var_name="Method",value_name="Growth of $1")
        st.altair_chart(alt.Chart(long).mark_line().encode(x="Date:T",y="Growth of $1:Q",color="Method:N").properties(height=320),use_container_width=True)
        def stats(r):
            total=(1+r).prod()-1; years=max(len(r)/252,.01)
            annual=(1+total)**(1/years)-1 if total>-1 else -1
            curve=(1+r).cumprod(); dd=(curve/curve.cummax()-1).min()
            return total,annual,dd
        s1,s2=stats(strat),stats(daily)
        a,b,c=st.columns(3); a.metric("Strategy total",f"{s1[0]:.1%}"); b.metric("Buy & hold total",f"{s2[0]:.1%}"); c.metric("Strategy max drawdown",f"{s1[2]:.1%}")
        st.caption(f"Annualized: strategy {s1[1]:.1%}; buy & hold {s2[1]:.1%}. Simplified and not proof of future results; excludes taxes, fees, slippage, market impact and robust out-of-sample validation.")


with tabs[4]:
    st.subheader("Fundamental intelligence")
    st.caption("Provider-reported financial statements and ratios. These are fetched from Yahoo Finance through yfinance and are not independently audited or guaranteed complete.")
    ft = st.selectbox("Fundamental ticker", list(hist), key="fundamental_ticker")
    with st.spinner("Retrieving company financial statements and metrics…"):
        fd = fundamentals(ft)
    st.warning(fd["quality"])
    quality_audit = validate_fundamentals(fd)
    qa = quality_audit["summary"]
    st.markdown("### Deterministic data-quality audit")
    qa1, qa2, qa3, qa4 = st.columns(4)
    qa1.metric("Audit status", quality_audit["status"])
    qa2.metric("Errors", qa["errors"])
    qa3.metric("Warnings", qa["warnings"])
    qa4.metric("Statements available", f'{qa["statements_available"]}/3')
    for item in quality_audit["checks"]:
        if item["severity"] == "ERROR":
            st.error(f'{item["code"]}: {item["message"]} {item["detail"]}')
        elif item["severity"] == "WARNING":
            st.warning(f'{item["code"]}: {item["message"]} {item["detail"]}')
        else:
            st.success(item["message"])
    st.caption(quality_audit["use_guidance"])
    scorecard = build_fundamental_scorecard(fd)
    st.markdown("### Fundamental scorecard")
    st.caption(scorecard["label"])
    c1,c2=st.columns(2)
    c1.metric("Overall score", str(scorecard["overall_score"]) if scorecard["overall_score"] is not None else "WITHHELD")
    c2.metric("Calculated metrics", f'{scorecard["coverage"]}/{scorecard["metric_count"]}')
    score_rows=[{"Category":k,"Score":(x["score"] if x["score"] is not None else "Insufficient data"),"Coverage":x["coverage"]} for k,x in scorecard["category_scores"].items()]
    st.dataframe(pd.DataFrame(score_rows),use_container_width=True,hide_index=True)
    st.caption(scorecard["method_note"])
    st.write(f"Provider: {fd['provider']} · Retrieved: {fd['retrieved_utc']} · Latest statement period: {fd['period_end'] or 'not available'}")
    m = fd["metrics"]
    if m:
        pretty = []
        percent_keys = {"profitMargins","operatingMargins","grossMargins","returnOnEquity","returnOnAssets","revenueGrowth","earningsGrowth"}
        money_keys = {"marketCap","enterpriseValue","totalRevenue","freeCashflow","operatingCashflow","totalDebt","totalCash"}
        for k, v in m.items():
            if k == "dividendYield":
                value_text = f"{v:g} (raw provider value; unit needs confirmation)"
            elif k in percent_keys:
                value_text = f"{v:.2%}"
            elif k in money_keys:
                value_text = f"${v:,.0f}"
            else:
                value_text = f"{v:,.3f}" if abs(v) < 10000 else f"{v:,.0f}"
            pretty.append({"Metric": _fundamental_display_name(k), "Provider value": value_text, "Raw field": k})
        st.markdown("### Valuation, profitability and financial health")
        st.dataframe(pd.DataFrame(pretty), use_container_width=True, hide_index=True)
    else:
        st.info("No fundamental metrics were returned for this ticker.")
    for section, title in [
        ("income_statement", "Income statement"),
        ("balance_sheet", "Balance sheet"),
        ("cash_flow", "Cash flow statement")
    ]:
        st.markdown(f"### {title}")
        statement = (fd["statements"].get("annual", fd["statements"]) or {}).get(section)
        if statement and statement.get("rows"):
            frame = pd.DataFrame(statement["rows"], index=statement["periods"]).T
            frame.index.name = "Line item"
            st.dataframe(frame, use_container_width=True)
        else:
            st.caption("Statement unavailable from the data provider.")
    st.markdown("### Quarterly statements")
    for section, title in [("income_statement","Quarterly income statement"),("balance_sheet","Quarterly balance sheet"),("cash_flow","Quarterly cash-flow statement")]:
        st.markdown(f"#### {title}")
        statement=(fd["statements"].get("quarterly",{}) or {}).get(section)
        if statement and statement.get("rows"):
            frame=pd.DataFrame(statement["rows"],index=statement["periods"]).T
            frame.index.name="Line item"
            st.dataframe(frame,use_container_width=True)
        else:
            st.caption("Quarterly statement unavailable from the data provider.")
    if fd["errors"]:
        with st.expander("Data availability notes"):
            for err in fd["errors"]:
                st.write("• " + err)
    st.download_button("Export fundamental snapshot (JSON)",
        json.dumps({**fd, "deterministic_quality_audit": quality_audit, "fundamental_scorecard": scorecard}, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name=f"{ft.lower()}_fundamentals.json", mime="application/json")
    st.info("Ratios may be missing, stale, negative, or not meaningful for some companies and ETFs. Do not compare unlike businesses blindly. This panel does not calculate an intrinsic value or issue a buy/sell signal.")

with tabs[5]:
    st.subheader("Company facts and news")
    t=st.selectbox("Company / ETF",list(hist),key="profile_ticker")
    info=profile(t)
    st.markdown("### "+(info.get("longName") or info.get("shortName") or t))
    st.write(info.get("longBusinessSummary") or "Company description unavailable from provider.")
    facts={k:v for k,v in {"Sector":info.get("sector"),"Industry":info.get("industry"),
        "Market cap":info.get("marketCap"),"Forward P/E":info.get("forwardPE"),
        "Dividend yield":info.get("dividendYield"),"Website":info.get("website")}.items() if v is not None}
    if facts: st.json(facts)
    st.markdown("**Recent provider headlines**")
    items=news(t)
    if not items: st.caption("No headlines returned.")
    for item in items[:8]:
        content=item.get("content",item); title=content.get("title") or item.get("title") or "Untitled"
        provider=content.get("provider",{}); publisher=provider.get("displayName") if isinstance(provider,dict) else item.get("publisher")
        url=content.get("canonicalUrl",{}).get("url") if isinstance(content.get("canonicalUrl"),dict) else item.get("link")
        st.write("**"+title+"**"+(f" — {publisher}" if publisher else ""))
        if url: st.markdown(f"[Open article]({url})")
    st.caption("Provider news is not independently verified or classified for sentiment.")

with tabs[6]:
    st.subheader("What the agents do")
    st.markdown("""
    - **Market Analyst:** classifies trend and recent returns.
    - **Stock Research Agent:** produces a transparent 0–5 heuristic score.
    - **Technical Analyst:** checks price/SMA50, SMA50/SMA200 and RSI entry filters.
    - **Risk Manager:** flags volatility and other simple risk conditions.
    - **Supervisor Agent:** combines the four reports into approve-for-paper-review or hold.
    - **Paper Trading Agent:** remains a separate, manually triggered simulator.

    The five AI research roles call your selected local Ollama models sequentially. Python computes verified numerical facts and relationships before the AI review.
    Each role receives a normalized, explicitly labeled quantitative snapshot plus Python-verified relationships and has different instructions.
    The Supervisor reviews the four specialist reports. These are role-based prompts using one
    shared model, not five separate model instances. The rule-based paper-trading simulator is
    separate; AI reports do not execute or authorize orders. No live brokerage integration exists.

    **Indicators**
    - RSI (14): momentum oscillator from 0–100; 70/30 are common reference levels, not reversal guarantees.
    - SMA50/SMA200: average adjusted closing price over 50/200 trading sessions.
    - Volatility: recent daily-return standard deviation annualized by √252.
    - VOO: an S&P 500 ETF used as a broad-market comparison.

    **Before live trading could responsibly be considered:** licensed reliable market data, corporate-action handling,
    event-driven and out-of-sample backtesting, walk-forward testing, long-duration paper trading, broker order
    validation, idempotency, reconciliation, audit logs, secure credential storage, exposure limits, monitoring,
    kill switches and human oversight. This build intentionally contains no live-trading integration.
    """)
    st.write("Local paper account file: `paper_account.json` beside app.py. Never put broker credentials or API keys in this folder.")

st.divider()
st.caption("Stonks AI v2.1 verified-intelligence build · Paper-only · Yahoo Finance via yfinance · No live brokerage integration.")
