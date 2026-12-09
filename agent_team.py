"""Stonks modular rule-based agent team. No external LLMs or broker access."""
def evaluate_team(analysis, market_context=None):
    t = analysis["Ticker"]
    trend = analysis["Trend"]
    rsi = float(analysis["RSI"])
    score = int(analysis["Score"])
    vol = float(analysis["Volatility"])
    market = market_context or {}
    reports = []

    market_ok = trend == "Uptrend"
    reports.append({
        "agent": "Market Analyst",
        "status": "FAVORABLE" if market_ok else "CAUTION",
        "finding": f"{t}: {trend}; 21-session return {analysis['21d']:+.2%}; "
                   f"63-session return {analysis['63d']:+.2%}.",
        "detail": "Classifies the current price trend from historical prices; it does not forecast."
    })

    research_ok = score >= 3
    reports.append({
        "agent": "Stock Research Agent",
        "status": "PASS" if research_ok else "WATCH",
        "finding": f"Rule-based research score {score}/5.",
        "detail": "; ".join(analysis.get("Why", []))
    })

    technical_ok = bool(market.get("technical_ok", False))
    reports.append({
        "agent": "Technical Analyst",
        "status": "PASS" if technical_ok else "NO ENTRY",
        "finding": f"RSI {rsi:.1f}; price vs SMA50 and SMA50 vs SMA200 checked.",
        "detail": "Entry filter: price > SMA50, SMA50 > SMA200, and RSI between 40 and 68."
    })

    risk_ok = (vol <= 0.60 and rsi < 70 and len(analysis.get("Risks", [])) <= 1)
    reports.append({
        "agent": "Risk Manager",
        "status": "PASS" if risk_ok else "CAUTION",
        "finding": f"20-day annualized volatility estimate {vol:.1%}; "
                   f"{len(analysis.get('Risks', []))} risk flag(s).",
        "detail": "; ".join(analysis.get("Risks", [])) or "No flags from this limited checklist."
    })

    approved = market_ok and research_ok and technical_ok and risk_ok
    reports.append({
        "agent": "Supervisor Agent",
        "status": "APPROVE PAPER REVIEW" if approved else "HOLD / NO TRADE",
        "finding": ("All rule checks passed. Eligible for the existing paper-agent rules."
                    if approved else "One or more checks did not pass; no trade is recommended by this ruleset."),
        "detail": "This is a deterministic rules engine, not an AI prediction or investment recommendation."
    })
    return reports
