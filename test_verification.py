from verification import build_verified_snapshot, audit_agent_reports
from ollama_agents import evaluate_reports

sample={"Ticker":"NVDA","Price":133.13,"21d":-0.253692,"63d":-0.389344,"RSI":42.5318,
        "SMA50":188.6911,"SMA200":200.3259,"Volatility":1.36742,"Score":0,"Trend":"Below 200-day average","Why":[],"Risks":[]}
v=build_verified_snapshot(sample)
good={"claims":{"rsi_classification":"neutral","price_vs_sma50":"below","price_vs_sma200":"below","sma50_vs_sma200":"below"}}
bad={"claims":{"rsi_classification":"oversold","price_vs_sma50":"above","price_vs_sma200":"below","sma50_vs_sma200":"above"}}
reports=[{"agent":"Technical","model":"qwen3:8b","structured":good},
         {"agent":"Market","model":"qwen3:8b","structured":bad}]
audit=audit_agent_reports(reports,v)
assert len([x for x in audit if x["status"]=="CHECK"])==3
scores=evaluate_reports(reports,v)
assert scores[0]["score"]=="100%"
assert scores[1]["score"]=="25%"
# No false positives from ordinary narrative because checker uses structured fields only.
narrative_only=[{"agent":"Narrative","model":"x","content":"SMA50 is below SMA200. RSI is neutral.","structured":None}]
assert "no valid structured" in audit_agent_reports(narrative_only,v)[0]["message"]
print("Stonks v2.3 structured evaluation tests passed.")


# v2.4 regression: explanatory text after a valid RSI label must not cause a false mismatch.
from ollama_agents import evaluate_reports
sample_verified = build_verified_snapshot(sample)
formatted = {"agent":"Risk Manager","model":"test","structured":{
    "claims":{"rsi_classification":"neutral (30 < rsi < 70)",
              "price_vs_sma50":"below","price_vs_sma200":"below","sma50_vs_sma200":"below"}}}
assert evaluate_reports([formatted], sample_verified)[0]["score"] == "100%"
print("v2.4 formatting regression test passed.")


from fundamental_validation import validate_fundamentals

fixture = {
    "ticker":"TEST","provider":"Example provider","retrieved_utc":"2026-12-09T00:00:00+00:00",
    "available_statement_count":3,"available_metric_count":4,
    "metrics":{"operatingCashflow":158.9,"totalDebt":38.1,"freeCashflow":99.2,
               "revenueGrowth":1.032,"earningsGrowth":1.077,"dividendYield":0.76},
    "statements":{
      "income_statement":{"periods":["2026-01-31","2025-01-31"],"rows":{
        "Operating Revenue":[215.9,130.5],"Net Income":[120.1,72.9]}},
      "balance_sheet":{"periods":["2026-01-31","2025-01-31"],"rows":{"Total Debt":[11.0,9.9]}},
      "cash_flow":{"periods":["2026-01-31","2025-01-31"],"rows":{
        "Operating Cash Flow":[102.7,64.1],"Free Cash Flow":[96.7,60.9]}}
    }
}
audit = validate_fundamentals(fixture)
codes = {x["code"] for x in audit["checks"]}
assert audit["status"] == "REVIEW REQUIRED"
assert "period_basis_difference" in codes
assert "growth_period_difference" in codes
assert "percentage_unit_ambiguous" in codes
assert audit["summary"]["errors"] == 0

# Missing statements are surfaced, not silently interpreted as zero.
missing = validate_fundamentals({"ticker":"X","provider":"P","retrieved_utc":"2026-12-09T00:00:00+00:00","metrics":{},"statements":{}})
assert missing["summary"]["warnings"] >= 3
assert missing["status"] == "REVIEW REQUIRED"
print("Stonks v2.5 fundamental validation tests passed.")


from fundamental_validation import validate_fundamentals
from fundamental_scorecard import build_fundamental_scorecard
legacy_fixture={"ticker":"TEST","provider":"P","retrieved_utc":"2026-12-09T00:00:00+00:00",
 "available_statement_count":3,"available_metric_count":0,"metrics":{},
 "statements":{
 "income_statement":{"periods":["2026-01-31","2025-01-31"],"rows":{"Operating Revenue":[200,100],"Gross Profit":[120,60],"Operating Income":[60,30],"Net Income":[40,20]}},
 "balance_sheet":{"periods":["2026-01-31","2025-01-31"],"rows":{"Total Assets":[300,200],"Current Assets":[100,80],"Current Liabilities":[50,40],"Total Debt":[20,30],"Stockholders Equity":[200,100]}},
 "cash_flow":{"periods":["2026-01-31","2025-01-31"],"rows":{"Operating Cash Flow":[50,30],"Free Cash Flow":[40,20]}}}}
assert validate_fundamentals(legacy_fixture)["fundamental_assessment"]=="PROVISIONAL"
card=build_fundamental_scorecard(legacy_fixture)
assert card["overall_score"] is not None and card["category_scores"]["Growth"]["coverage"]=="2/2"
nested={**legacy_fixture,"statements":{"annual":legacy_fixture["statements"],"quarterly":{"income_statement":{"periods":["2026-04-30"],"rows":{"Operating Revenue":[55]}}}}}
nested["metrics"]={"operatingCashflow":999,"revenueGrowth":.9,"earningsGrowth":.8,"dividendYield":.76}
audit=validate_fundamentals(nested)
assert audit["fundamental_assessment"]=="INCOMPLETE"
assert audit["summary"]["quarterly_statements_available"]==1
assert build_fundamental_scorecard({"statements":{"annual":{},"quarterly":{}}})["overall_score"] is None
print("Stonks v2.6 period-aware validation and scorecard tests passed.")


# v2.7 compact-context regression tests: retain key periods, warnings and role-specific evidence.
from ollama_agents import _compact_fundamental_context, _role_fundamentals, _compact_verified_snapshot
fund_fixture = {
 "ticker":"TEST", "provider":"Yahoo Finance via yfinance", "retrieved_utc":"2026-12-09T00:00:00Z",
 "quality":"PROVIDER-REPORTED", "metrics":{"trailingPE":12,"totalDebt":99,"currentRatio":2,"beta":1.4,"revenueGrowth":0.2},
 "statements":{"annual":{"income_statement":{"periods":["2026-01-31","2025-01-31"],"rows":{"Operating Revenue":[200,100],"Net Income":[40,20],"Rare Extra Row":[1,2]}},
 "balance_sheet":{"periods":["2026-01-31"],"rows":{"Total Debt":[50],"Current Assets":[80]}},
 "cash_flow":{"periods":["2026-01-31"],"rows":{"Operating Cash Flow":[30],"Free Cash Flow":[20]}}},
 "quarterly":{"income_statement":{"periods":["2026-04-30"],"rows":{"Operating Revenue":[60]}},
 "balance_sheet":{"periods":["2026-04-30"],"rows":{"Total Debt":[55]}},
 "cash_flow":{"periods":["2026-04-30"],"rows":{"Operating Cash Flow":[9]}}}},
 "deterministic_quality_audit":{"status":"REVIEW REQUIRED","fundamental_assessment":"INCOMPLETE","checks":[{"severity":"WARNING","code":"period_basis_difference"}]},
 "fundamental_scorecard":{"overall_score":None,"coverage":"incomplete"}, "errors":[]}
compact = _compact_fundamental_context(fund_fixture)
assert compact["statements"]["annual"]["income_statement"]["periods"] == ["2026-01-31","2025-01-31"]
assert compact["statements"]["quarterly"]["cash_flow"]["rows"]["Operating Cash Flow"] == [9]
assert compact["deterministic_quality_audit"]["checks"][0]["code"] == "period_basis_difference"
assert "Rare Extra Row" not in compact["statements"]["annual"]["income_statement"]["rows"]
market_fund = _role_fundamentals(compact,"Market Analyst")
risk_fund = _role_fundamentals(compact,"Risk Manager")
assert "beta" in market_fund["metrics"] and "totalDebt" not in market_fund["metrics"]
assert "totalDebt" in risk_fund["metrics"] and "balance_sheet" in risk_fund["statements"]["annual"]
assert market_fund["deterministic_quality_audit"] == risk_fund["deterministic_quality_audit"]
assert "ticker" in _compact_verified_snapshot({"ticker":"TEST","unused_display_field":"drop"})
assert "unused_display_field" not in _compact_verified_snapshot({"ticker":"TEST","unused_display_field":"drop"})
print("v2.7 compact-context evidence preservation tests passed.")
