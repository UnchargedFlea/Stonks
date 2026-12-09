"""Transparent rules-based fundamental screening; not a valuation or trading signal."""
import math
def _finite(x): return isinstance(x,(int,float)) and math.isfinite(float(x))
def _find(statement,labels,period=0):
    rows=(statement or {}).get("rows",{}) or {}
    for wanted in labels:
        for label,values in rows.items():
            if label.strip().casefold()==wanted.casefold() and len(values)>period and _finite(values[period]): return float(values[period])
    return None
def _growth(statement,labels):
    a=_find(statement,labels,0); b=_find(statement,labels,1)
    return None if a is None or b in (None,0) else a/b-1
def _score(value,bands,higher=True):
    if value is None: return None
    for threshold,points in bands:
        if (value>=threshold if higher else value<=threshold): return points
    return 20
def build_fundamental_scorecard(snapshot):
    raw=snapshot.get("statements",{}) or {}
    annual=raw.get("annual",raw)
    inc=annual.get("income_statement",{}); bal=annual.get("balance_sheet",{}); cf=annual.get("cash_flow",{})
    revenue=_find(inc,("Operating Revenue","Total Revenue"))
    gross=_find(inc,("Gross Profit",)); op=_find(inc,("Operating Income","Total Operating Income As Reported"))
    net=_find(inc,("Net Income","Net Income Common Stockholders"))
    assets=_find(bal,("Total Assets",)); ca=_find(bal,("Current Assets",)); cl=_find(bal,("Current Liabilities",))
    debt=_find(bal,("Total Debt",)); equity=_find(bal,("Stockholders Equity","Common Stock Equity"))
    ocf=_find(cf,("Operating Cash Flow","Cash Flow From Continuing Operating Activities"))
    fcf=_find(cf,("Free Cash Flow",))
    vals={
      "revenue_growth":_growth(inc,("Operating Revenue","Total Revenue")),
      "net_income_growth":_growth(inc,("Net Income","Net Income Common Stockholders")),
      "gross_margin":gross/revenue if gross is not None and revenue not in (None,0) else None,
      "operating_margin":op/revenue if op is not None and revenue not in (None,0) else None,
      "net_margin":net/revenue if net is not None and revenue not in (None,0) else None,
      "current_ratio":ca/cl if ca is not None and cl not in (None,0) else None,
      "debt_to_equity":debt/equity if debt is not None and equity not in (None,0) else None,
      "operating_cash_flow":ocf,"free_cash_flow":fcf,
      "return_on_assets":net/assets if net is not None and assets not in (None,0) else None}
    specs={
      "Growth":[("revenue_growth",[(.30,100),(.15,80),(.05,60),(0,40)]),("net_income_growth",[(.30,100),(.15,80),(.05,60),(0,40)])],
      "Profitability":[("gross_margin",[(.50,100),(.30,80),(.15,60),(0,40)]),("operating_margin",[(.25,100),(.15,80),(.08,60),(0,40)]),("net_margin",[(.20,100),(.10,80),(.05,60),(0,40)])],
      "Financial health":[("current_ratio",[(2,100),(1.5,80),(1,60),(.75,40)],True),("debt_to_equity",[(.5,100),(1,80),(2,60),(4,40)],False),("return_on_assets",[(.15,100),(.08,80),(.03,60),(0,40)])],
      "Cash flow":[("operating_cash_flow",[(1,100),(0,60)]),("free_cash_flow",[(1,100),(0,60)])]}
    cats={}; all_scores=[]
    for cat,items in specs.items():
        pts=[]
        for item in items:
            key,bands=item[0],item[1]; higher=item[2] if len(item)>2 else True
            p=_score(vals.get(key),bands,higher)
            if p is not None: pts.append(p)
        s=round(sum(pts)/len(pts)) if pts else None
        if s is not None: all_scores.append(s)
        cats[cat]={"score":s,"coverage":f"{len(pts)}/{len(items)}"}
    overall=round(sum(all_scores)/len(all_scores)) if len(all_scores)==4 else None
    return {"overall_score":overall,"label":"DESCRIPTIVE SCREEN — NOT A BUY/SELL SIGNAL",
      "category_scores":cats,"metrics":vals,"coverage":sum(v is not None for v in vals.values()),
      "metric_count":len(vals),"reporting_periods":inc.get("periods",[]),
      "method_note":"Broad screening heuristics, not industry-adjusted valuation. Overall score is withheld unless all four categories have data. Missing values are never treated as zero."}
