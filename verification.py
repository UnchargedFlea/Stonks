"""Deterministic verification layer for Stonks AI v2.2.

Python is authoritative for arithmetic and simple threshold classifications.
Text auditing is conservative and reports possible contradictions for human review.
"""
import math
import re

def _relation(a, b, a_name, b_name):
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return "NOT AVAILABLE"
    if a > b:
        return f"{a_name} is ABOVE {b_name}"
    if a < b:
        return f"{a_name} is BELOW {b_name}"
    return f"{a_name} is EQUAL TO {b_name}"

def _rsi_classification(rsi):
    # Conventional technical-analysis guide, not a prediction or trading signal.
    if rsi >= 70:
        return "OVERBOUGHT (RSI >= 70)"
    if rsi <= 30:
        return "OVERSOLD (RSI <= 30)"
    return "NEUTRAL (30 < RSI < 70)"

def build_verified_snapshot(analysis):
    price = float(analysis["Price"])
    sma50 = float(analysis["SMA50"])
    sma200 = float(analysis["SMA200"])
    r21 = float(analysis["21d"])
    r63 = float(analysis["63d"])
    vol = float(analysis["Volatility"])
    rsi = float(analysis["RSI"])

    p50 = _relation(price, sma50, "Price", "SMA50")
    p200 = _relation(price, sma200, "Price", "SMA200")
    s50_200 = _relation(sma50, sma200, "SMA50", "SMA200")

    if price > sma200 and sma50 > sma200:
        trend = "Price above SMA200 and SMA50 above SMA200 (positive long-term alignment)"
    elif price < sma200 and sma50 < sma200:
        trend = "Price below SMA200 and SMA50 below SMA200 (negative long-term alignment)"
    elif price < sma200:
        trend = "Price below SMA200 (weak relative to long-term average)"
    else:
        trend = "Mixed alignment; price is above SMA200 but averages do not fully confirm"

    return {
        "ticker": analysis["Ticker"],
        "currency": "USD",
        "price_usd": round(price, 4),
        "returns": {
            "21_session_decimal": r21,
            "21_session_pct": round(r21 * 100, 4),
            "63_session_decimal": r63,
            "63_session_pct": round(r63 * 100, 4),
            "unit_note": "Returns are expressed below as percentages. A source decimal fraction is multiplied by 100 exactly once."
        },
        "rsi_14": round(rsi, 4),
        "rsi_classification": _rsi_classification(rsi),
        "rsi_threshold_note": "Conventional guide: RSI >= 70 overbought; RSI <= 30 oversold; otherwise neutral. This is not a forecast.",
        "sma50_usd": round(sma50, 4),
        "sma200_usd": round(sma200, 4),
        "volatility_decimal": vol,
        "volatility_pct": round(vol * 100, 4),
        "relationships": {
            "price_vs_sma50": p50,
            "price_vs_sma200": p200,
            "sma50_vs_sma200": s50_200
        },
        "trend_classification": trend,
        "rule_score_0_to_5": int(analysis.get("Score", 0)),
        "positive_conditions": list(analysis.get("Why", [])),
        "risk_flags": list(analysis.get("Risks", [])),
        "authority_note": "Python-calculated values and relationships are authoritative over conflicting AI commentary."
    }

def _relationship_claims(text):
    """Return directional claims found in text. Direction means first item relative to second."""
    claims = []
    t = re.sub(r"\s+", " ", text.lower())

    patterns = [
        # SMA50 relative to SMA200
        (r"(?:sma\s*50|50[- ]day (?:sma|moving average|average)).{0,65}?\b(above|below|over|under)\b.{0,35}?(?:sma\s*200|200[- ]day (?:sma|moving average|average))", "sma50_vs_sma200"),
        (r"(?:sma\s*200|200[- ]day (?:sma|moving average|average)).{0,65}?\b(above|below|over|under)\b.{0,35}?(?:sma\s*50|50[- ]day (?:sma|moving average|average))", "sma200_vs_sma50"),
        # Price relative to a moving average
        (r"\bprice\b.{0,55}?\b(above|below|over|under)\b.{0,35}?(?:sma\s*50|50[- ]day (?:sma|moving average|average))", "price_vs_sma50"),
        (r"\bprice\b.{0,55}?\b(above|below|over|under)\b.{0,35}?(?:sma\s*200|200[- ]day (?:sma|moving average|average))", "price_vs_sma200"),
        (r"(?:sma\s*50|50[- ]day (?:sma|moving average|average)).{0,55}?\b(above|below|over|under)\b.{0,25}?\bprice\b", "sma50_vs_price"),
        (r"(?:sma\s*200|200[- ]day (?:sma|moving average|average)).{0,55}?\b(above|below|over|under)\b.{0,25}?\bprice\b", "sma200_vs_price"),
    ]
    for pattern, pair in patterns:
        for m in re.finditer(pattern, t):
            direction = m.group(1)
            # Ignore obvious negated claims such as "not below".
            prefix = t[max(0, m.start()-12):m.start()]
            if re.search(r"\bnot\s+$|\bnever\s+$", prefix):
                continue
            claims.append((pair, "above" if direction in ("above", "over") else "below", m.group(0)))
    # Plural construction seen in reports: "both moving averages below the price".
    for m in re.finditer(r"(?:both |the )?(?:short[- ] and medium[- ]term |50[- ]day and 200[- ]day )?moving averages?\s+\b(above|below)\b\s+(?:the )?price", t):
        claims.append(("both_mas_vs_price", "above" if m.group(1) == "above" else "below", m.group(0)))
    return claims

def _expected_direction(verified, pair):
    rel = verified["relationships"]
    mapping = {
        "sma50_vs_sma200": ("sma50_vs_sma200", False),
        "sma200_vs_sma50": ("sma50_vs_sma200", True),
        "price_vs_sma50": ("price_vs_sma50", False),
        "sma50_vs_price": ("price_vs_sma50", True),
        "price_vs_sma200": ("price_vs_sma200", False),
        "sma200_vs_price": ("price_vs_sma200", True),
    }
    if pair == "both_mas_vs_price":
        # This compound statement is only fully supported if both moving averages
        # have the same relationship to price.
        a = rel["price_vs_sma50"]
        b = rel["price_vs_sma200"]
        if "BELOW" in a and "BELOW" in b:
            return "below"
        if "ABOVE" in a and "ABOVE" in b:
            return "above"
        return None
    key, invert = mapping[pair]
    value = rel[key]
    if "ABOVE" in value:
        direction = "above"
    elif "BELOW" in value:
        direction = "below"
    else:
        return None
    if invert:
        return "below" if direction == "above" else "above"
    return direction

def audit_agent_reports(reports, verified):
    """Compare explicit structured claims to Python facts. Never infer from loose prose keywords."""
    findings=[]
    expected={
        "rsi_classification": verified["rsi_classification"].split(" ")[0].lower(),
        "price_vs_sma50": "below" if "BELOW" in verified["relationships"]["price_vs_sma50"] else "above" if "ABOVE" in verified["relationships"]["price_vs_sma50"] else "equal",
        "price_vs_sma200": "below" if "BELOW" in verified["relationships"]["price_vs_sma200"] else "above" if "ABOVE" in verified["relationships"]["price_vs_sma200"] else "equal",
        "sma50_vs_sma200": "below" if "BELOW" in verified["relationships"]["sma50_vs_sma200"] else "above" if "ABOVE" in verified["relationships"]["sma50_vs_sma200"] else "equal"
    }
    for report in reports:
        name=report.get("agent","Agent")
        structured=report.get("structured")
        if not structured:
            findings.append({"status":"CHECK","message":f"{name}: no valid structured response was returned; narrative needs manual review."})
            continue
        claims=structured.get("claims") or {}
        for key,truth in expected.items():
            actual=str(claims.get(key,"")).strip().lower()
            if actual != truth:
                findings.append({"status":"CHECK","message":f"{name}: structured claim '{key}' was '{actual or 'missing'}'; Python verified '{truth}'."})
    if not findings:
        findings.append({"status":"PASS","message":"All returned structured RSI and moving-average claims match Python's verified facts. Narrative interpretation is not automatically proven correct."})
    return findings
