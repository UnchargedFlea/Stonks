"""Multi-model Ollama workflow with structured conclusions and self-critique."""
import json, time, urllib.request
from pathlib import Path

DEFAULT_URL = "http://localhost:11434"
EVAL_FILE = Path(__file__).with_name("model_evaluation.json")

def ollama_status(base_url=DEFAULT_URL, timeout=5):
    req = urllib.request.Request(base_url.rstrip("/") + "/api/tags", headers={"Accept":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return True, [m.get("name", "") for m in data.get("models", [])]
    except Exception as exc:
        return False, str(exc)

def _chat(base_url, model, system, user, timeout=300, think=False, json_mode=False, num_ctx=4096, num_predict=360):
    payload = {
        "model": model, "stream": False, "keep_alive": "10m",
        "think": think,
        "messages": [{"role":"system","content":system},{"role":"user","content":user}],
        "options": {"temperature":0.1, "num_ctx":int(num_ctx), "num_predict":int(num_predict)}
    }
    if json_mode:
        payload["format"] = "json"
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"), headers={"Content-Type":"application/json"})
    started=time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result=json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail=exc.read().decode("utf-8", errors="replace")[:1200]
        except Exception:
            detail=str(exc)
        raise RuntimeError(f"Ollama HTTP {exc.code} for model '{model}': {detail}") from exc
    message=result.get("message",{})
    content=(message.get("content") or "").strip()
    elapsed=round(time.time()-started,1)
    if not content and message.get("thinking"):
        content="The model returned reasoning but no final answer."
    return content, elapsed

def _parse_structured(content):
    """Accept only complete JSON with expected fields, types and bounded lists."""
    try:
        obj=json.loads(content)
        if not isinstance(obj, dict):
            return None
        required=("observations","interpretation","risks","missing_information","self_critique","claims")
        if not all(k in obj for k in required):
            return None
        for key in required[:-1]:
            if not isinstance(obj.get(key), list) or any(not isinstance(x, str) for x in obj[key]):
                return None
        if not isinstance(obj.get("claims"), dict):
            return None
        claim_keys=("rsi_classification","price_vs_sma50","price_vs_sma200","sma50_vs_sma200")
        if not all(isinstance(obj["claims"].get(k), str) and obj["claims"][k].strip() for k in claim_keys):
            return None
        limits={"observations":3,"interpretation":2,"risks":3,"missing_information":3,"self_critique":2}
        if any(len(obj[k]) > limits[k] for k in limits):
            return None
        return obj
    except Exception:
        return None

def _normalize_report(agent, model, content, seconds, attempts=1, raw_response=None, retry_note=None):
    structured=_parse_structured(content)
    if structured:
        narrative = "\n\n".join([
            "**Observations**\n"+"\n".join(structured.get("observations",[])),
            "**Interpretation**\n"+"\n".join(structured.get("interpretation",[])),
            "**Risks/concerns**\n"+"\n".join(structured.get("risks",[])),
            "**Missing information**\n"+"\n".join(structured.get("missing_information",[])),
            "**Self-critique**\n"+"\n".join(structured.get("self_critique",[]))
        ])
        return {"agent":agent,"model":model,"seconds":seconds,"content":narrative,
                "structured":structured,"structured_ok":True,"attempts":attempts,
                "raw_response":raw_response if raw_response is not None else content,"retry_note":retry_note}
    return {"agent":agent,"model":model,"seconds":seconds,"content":content,
            "structured":None,"structured_ok":False,"attempts":attempts,
            "raw_response":raw_response if raw_response is not None else content,"retry_note":retry_note,
            "validation_error":"Incomplete JSON, missing required fields, incorrect field types, or schema limits exceeded."}

def _generate_specialist(base_url, model, system, user_text, timeout):
    """Generate with adequate output room, then retry once with a compact repair instruction."""
    first, seconds = _chat(base_url, model, system, user_text, timeout=timeout,
                           think=False, json_mode=True, num_ctx=4096, num_predict=520)
    if _parse_structured(first):
        return _normalize_report("", "", first, seconds, attempts=1, raw_response=first), seconds

    retry_system = (system + "\n\nRETRY REQUIREMENT: The previous output failed strict JSON validation. "
        "Return a complete minimal JSON object only. Use 1 observation, 1 interpretation, 1 risk, "
        "up to 2 missing_information items, 1 self_critique item, and all four required claims. "
        "Each item must be one short sentence. No markdown, no extra keys. Finish every JSON bracket.")
    retry_user = user_text + "\n\nReturn the complete schema now. Do not repeat the input data."
    second, retry_seconds = _chat(base_url, model, retry_system, retry_user, timeout=timeout,
                                  think=False, json_mode=True, num_ctx=4096, num_predict=620)
    total = round(seconds + retry_seconds, 1)
    report = _normalize_report("", "", second, total, attempts=2, raw_response=second,
                               retry_note="First response failed strict validation; one concise retry was attempted.")
    if not report["structured_ok"]:
        report["raw_first_response"] = first
    return report, total

def _expected_claims(snapshot):
    return {
        "rsi_classification": snapshot["rsi_classification"].split(" ")[0].lower(),
        "price_vs_sma50": "below" if "BELOW" in snapshot["relationships"]["price_vs_sma50"] else "above" if "ABOVE" in snapshot["relationships"]["price_vs_sma50"] else "equal",
        "price_vs_sma200": "below" if "BELOW" in snapshot["relationships"]["price_vs_sma200"] else "above" if "ABOVE" in snapshot["relationships"]["price_vs_sma200"] else "equal",
        "sma50_vs_sma200": "below" if "BELOW" in snapshot["relationships"]["sma50_vs_sma200"] else "above" if "ABOVE" in snapshot["relationships"]["sma50_vs_sma200"] else "equal"
    }

def evaluate_reports(reports, snapshot):
    """Score structured claims against deterministic Python facts; narrative is not auto-scored."""
    expected=_expected_claims(snapshot)
    rows=[]
    for report in reports:
        structured=report.get("structured")
        if not structured:
            rows.append({"agent":report["agent"],"model":report["model"],"score":"Not scored",
                         "correct":0,"checked":0,"notes":"Structured JSON was not returned; review narrative manually."})
            continue
        claims=structured.get("claims") or {}
        keys=list(expected.keys())
        correct=sum(1 for k in keys if str(claims.get(k,"")).strip().lower().split("(")[0].strip().split()[0:1] == [expected[k]])
        checked=len(keys)
        score=round(correct/checked*100) if checked else 0
        notes="All structured claims match Python facts." if correct==checked else "One or more structured claims differ from Python facts."
        rows.append({"agent":report["agent"],"model":report["model"],"score":f"{score}%",
                     "correct":correct,"checked":checked,"notes":notes})
    return rows

def record_evaluation(rows):
    try:
        history=json.loads(EVAL_FILE.read_text(encoding="utf-8")) if EVAL_FILE.exists() else []
    except Exception:
        history=[]
    history.append({"timestamp":time.strftime("%Y-%m-%d %H:%M:%S"),"results":rows})
    EVAL_FILE.write_text(json.dumps(history[-100:],indent=2),encoding="utf-8")
    return history[-100:]

def load_evaluation():
    try:
        return json.loads(EVAL_FILE.read_text(encoding="utf-8")) if EVAL_FILE.exists() else []
    except Exception:
        return []


def _compact_fundamental_context(snapshot):
    """Compact AI handoff while retaining selected evidence and every audit warning."""
    snapshot = snapshot or {}
    raw = snapshot.get("statements", {}) or {}
    annual = raw.get("annual", raw)
    quarterly = raw.get("quarterly", {})
    selected_labels = {
        "income_statement": ["Operating Revenue", "Total Revenue", "Gross Profit", "Operating Income", "Net Income", "Net Income Common Stockholders"],
        "balance_sheet": ["Total Assets", "Current Assets", "Current Liabilities", "Total Debt", "Stockholders Equity", "Common Stock Equity", "Cash And Cash Equivalents"],
        "cash_flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Free Cash Flow", "Capital Expenditure"]
    }
    def trim_block(block, section, max_periods):
        if not block: return {"periods": [], "rows": {}}
        periods = (block.get("periods") or [])[:max_periods]
        rows = block.get("rows") or {}
        kept = {}
        for wanted in selected_labels[section]:
            for label, values in rows.items():
                if str(label).strip().casefold() == wanted.casefold():
                    kept[label] = (values or [])[:len(periods)]
                    break
        return {"periods": periods, "rows": kept}
    trimmed = {}
    for cadence, source, max_periods in (("annual", annual, 4), ("quarterly", quarterly, 4)):
        trimmed[cadence] = {section: trim_block((source or {}).get(section), section, max_periods) for section in selected_labels}
    metrics = snapshot.get("metrics", {}) or {}
    metric_keys = ["marketCap", "enterpriseValue", "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months", "enterpriseToEbitda", "enterpriseToRevenue", "profitMargins", "operatingMargins", "grossMargins", "returnOnEquity", "returnOnAssets", "debtToEquity", "currentRatio", "quickRatio", "totalRevenue", "revenueGrowth", "earningsGrowth", "freeCashflow", "operatingCashflow", "totalDebt", "totalCash", "dividendYield", "beta"]
    return {
        "ticker": snapshot.get("ticker"), "provider": snapshot.get("provider"),
        "retrieved_utc": snapshot.get("retrieved_utc"), "quality": snapshot.get("quality"),
        "metrics_provider_period_basis": "NOT SPECIFIED BY PROVIDER IN THIS SNAPSHOT",
        "metrics": {k: metrics[k] for k in metric_keys if k in metrics},
        "statements": trimmed,
        "deterministic_quality_audit": snapshot.get("deterministic_quality_audit", {}),
        "fundamental_scorecard": snapshot.get("fundamental_scorecard", {}),
        "errors": (snapshot.get("errors") or [])[:12]
    }

def _compact_verified_snapshot(snapshot):
    """Explicit allow-list prevents irrelevant display metadata from inflating prompts."""
    s = snapshot or {}
    return {k: s[k] for k in ("ticker", "currency", "price_usd", "returns", "rsi_14", "rsi_classification", "rsi_threshold_note", "sma50_usd", "sma200_usd", "volatility_pct", "relationships", "trend_classification", "rule_score_0_to_5", "positive_conditions", "risk_flags", "authority_note") if k in s}

def _role_fundamentals(compact, role):
    """Send only role-relevant metric subsets; never strip source/date/audit metadata."""
    if role == "Market Analyst":
        keep = {"marketCap", "enterpriseValue", "beta", "revenueGrowth", "earningsGrowth"}
        sections = []
    elif role == "Technical Analyst":
        keep = {"beta"}
        sections = []
    elif role == "Stock Research Analyst":
        keep = {"marketCap", "enterpriseValue", "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months", "enterpriseToEbitda", "enterpriseToRevenue", "profitMargins", "operatingMargins", "grossMargins", "returnOnEquity", "returnOnAssets", "revenueGrowth", "earningsGrowth", "totalRevenue"}
        sections = ["income_statement"]
    else:  # Risk Manager receives full risk-relevant evidence.
        keep = {"debtToEquity", "currentRatio", "quickRatio", "freeCashflow", "operatingCashflow", "totalDebt", "totalCash", "dividendYield", "beta", "profitMargins", "operatingMargins"}
        sections = ["balance_sheet", "cash_flow"]
    out = {k: compact[k] for k in ("ticker", "provider", "retrieved_utc", "quality", "metrics_provider_period_basis", "deterministic_quality_audit", "errors") if k in compact}
    out["metrics"] = {k: v for k, v in compact.get("metrics", {}).items() if k in keep}
    out["statements"] = {cadence: {section: compact.get("statements", {}).get(cadence, {}).get(section, {"periods": [], "rows": {}}) for section in sections} for cadence in ("annual", "quarterly")}
    if role == "Stock Research Analyst": out["fundamental_scorecard"] = compact.get("fundamental_scorecard", {})
    return out

def _concise_specialist_handoff(report):
    obj = report.get("structured") or {}
    return {"agent": report.get("agent"), "model": report.get("model"), "structured_ok": bool(report.get("structured_ok")),
            "observations": obj.get("observations", ""), "interpretation": obj.get("interpretation", ""),
            "risks": obj.get("risks", ""), "missing_information": obj.get("missing_information", []),
            "self_critique": obj.get("self_critique", []), "claims": obj.get("claims", {}),
            "attempts": report.get("attempts", 1), "validation_error": report.get("validation_error"),
            "raw_response_excerpt": (report.get("raw_response") or "")[:700] if not report.get("structured_ok") else ""}

def run_ollama_team(analysis, base_url=DEFAULT_URL, model_map=None, timeout=300, verified_snapshot=None, fundamental_snapshot=None):
    defaults={"Market Analyst":"qwen3:8b", "Stock Research Analyst":"Melioda96/Qwen-Open-Finance-R-8B", "Technical Analyst":"qwen3:8b", "Risk Manager":"qwen3:8b", "Supervisor":"qwen3.8:27b"}
    models={**defaults, **(model_map or {})}
    if verified_snapshot is None:
        from verification import build_verified_snapshot
        verified_snapshot = build_verified_snapshot(analysis)
    expected=_expected_claims(verified_snapshot)
    compact_verified = _compact_verified_snapshot(verified_snapshot)
    fundamental_snapshot = fundamental_snapshot or {"quality":"NOT PROVIDED","metrics":{},"statements":{},"errors":["No fundamental snapshot supplied."]}
    compact_fundamentals = _compact_fundamental_context(fundamental_snapshot)
    schema_example={"observations":["Up to 3 concise evidence-based bullets; include figures when relevant."], "interpretation":["Up to 2 cautious interpretations."], "risks":["Up to 3 evidence-linked risks."], "missing_information":["List missing evidence."], "self_critique":["Up to 2 limitations."], "claims":{"rsi_classification":"neutral","price_vs_sma50":"below","price_vs_sma200":"below","sma50_vs_sma200":"below"}}
    rules=("You are a cautious research specialist in an educational investing research app. Use ONLY supplied evidence. "
      "Python-verified values and relationships are authoritative; do not recalculate or contradict them. _pct fields are already percentages. "
      "Do not invent prices, ratios, facts, news, filings, dates or events. Missing facts must be NOT PROVIDED. "
      "Fundamentals are provider-reported Yahoo Finance data, not audited or independently verified. Preserve annual/quarterly labels and period dates; never merge periods. "
      "Explicitly report every ERROR and WARNING in deterministic_quality_audit relevant to your role; do not suppress unresolved data conflicts or ambiguous units. "
      "No buy/sell recommendations or trade signals. Return ONLY valid JSON. Keep every field concise and obey the bullet limits in the schema: "+json.dumps(schema_example,separators=(",",":")))
    roles=[
      ("Market Analyst","Focus on price regime, returns, volatility, beta and absent market/sector context."),
      ("Stock Research Analyst","Analyze valuation, growth, profitability and supplied income-statement periods. Mention the scorecard's coverage and limitations."),
      ("Technical Analyst","Focus on RSI, moving-average alignment, price relationships, momentum and technical limitations."),
      ("Risk Manager","Focus on leverage, liquidity, cash, cash flow, volatility and data-quality risks. Do not infer insolvency from one ratio.")]
    reports=[]
    role_evidence={}
    for name,task in roles:
        role_fund = _role_fundamentals(compact_fundamentals, name)
        role_evidence[name] = {"quantitative_snapshot": True, "fundamental_metrics": sorted(role_fund.get("metrics",{})),
                               "statement_sections": [sec for sec, block in role_fund.get("statements",{}).get("annual",{}).items() if block.get("periods") or block.get("rows")],
                               "audit_included": True, "source_and_retrieval_date_included": True}
        system=rules+" Role: "+name+". "+task
        user_text=("Python-verified quantitative snapshot:\n"+json.dumps(compact_verified,ensure_ascii=False,separators=(",",":"))+
                   "\n\nRole-specific provider-reported fundamental evidence:\n"+json.dumps(role_fund,ensure_ascii=False,separators=(",",":")))
        report,seconds=_generate_specialist(base_url,models[name],system,user_text,timeout)
        report["agent"]=name
        report["model"]=models[name]
        reports.append(report)
    # Supervisor receives structured, concise handoffs only; no duplicated full narratives or statement tables.
    specialist_handoffs=[_concise_specialist_handoff(r) for r in reports]
    bundle={"python_verified_snapshot":compact_verified,
            "provider_fundamental_summary":{"ticker":compact_fundamentals.get("ticker"),"provider":compact_fundamentals.get("provider"),"retrieved_utc":compact_fundamentals.get("retrieved_utc"),"quality":compact_fundamentals.get("quality"),"metrics":compact_fundamentals.get("metrics"),"annual_periods":{k:v.get("periods",[]) for k,v in compact_fundamentals.get("statements",{}).get("annual",{}).items()},"quarterly_periods":{k:v.get("periods",[]) for k,v in compact_fundamentals.get("statements",{}).get("quarterly",{}).items()}},
            "fundamental_quality_audit":compact_fundamentals.get("deterministic_quality_audit",{}),
            "fundamental_scorecard":compact_fundamentals.get("fundamental_scorecard",{}),
            "expected_structured_claims":expected,"specialist_reports":specialist_handoffs}
    supervisor_system=("You are the Senior Analyst / Supervisor. Audit Python facts and concise specialist handoffs. Python is authoritative for arithmetic. "
      "A specialist with structured_ok=false is a FAILED INPUT, not a neutral finding and not evidence that no risk exists. "
      "Explicitly list failed specialists in data_integrity and missing_evidence; do not infer conclusions from partial raw text. "
      "Identify disagreements, unsupported statements, missing evidence, weak logic and overconfidence. Do not treat consensus as proof or invent facts. "
      "Preserve all material data-quality ERRORs/WARNINGs and unresolved period/unit conflicts. State that full source statements remain in the app if detail is not in this handoff. "
      "Return ONLY concise JSON with keys: data_integrity, fundamental_assessment, disagreements, unsupported_claims, missing_evidence, overall_assessment, status. "
      "fundamental_assessment must be INCOMPLETE whenever deterministic fundamental audit says INCOMPLETE; otherwise PROVISIONAL. "
      "status must be one of HOLD — INSUFFICIENT EVIDENCE; WATCH — MORE RESEARCH NEEDED; ELIGIBLE FOR HUMAN-REVIEWED PAPER TEST. Never authorize real-money trading. Keep each list to at most 4 concise items.")
    supervisor_text,seconds=_chat(base_url,models["Supervisor"],supervisor_system,"Audit this compact evidence bundle:\n"+json.dumps(bundle,ensure_ascii=False,separators=(",",":")),timeout=timeout,think=False,json_mode=True,num_ctx=8192,num_predict=420)
    try: supervisor_obj=json.loads(supervisor_text)
    except Exception: supervisor_obj={"raw_supervisor_response":supervisor_text}
    audit=fundamental_snapshot.get("deterministic_quality_audit",{}) or {}
    gate=audit.get("fundamental_assessment","INCOMPLETE")
    supervisor_obj["fundamental_assessment"]=gate
    if gate=="INCOMPLETE": supervisor_obj["fundamental_assessment_reason"]="Deterministic Python checks found unresolved critical warnings or missing core annual statements."
    supervisor_obj["context_compression"]={"method":"Role-specific evidence plus structured specialist handoffs", "full_financial_statements_retained_in_app":True,
        "specialist_input_characters":{r["agent"]:len(json.dumps(_role_fundamentals(compact_fundamentals,r["agent"]),ensure_ascii=False))+len(json.dumps(compact_verified,ensure_ascii=False)) for r in reports},
        "supervisor_input_characters":len(json.dumps(bundle,ensure_ascii=False)), "role_evidence_manifest":role_evidence,
        "note":"Character counts are approximate prompt-size indicators, not tokenizer counts. No source data was deleted from the app/export."}
    supervisor_content=json.dumps(supervisor_obj,indent=2,ensure_ascii=False)
    supervisor={"model":models["Supervisor"],"seconds":seconds,"content":supervisor_content}
    return reports,supervisor

