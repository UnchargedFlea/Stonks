"""Deterministic quality checks for provider-reported fundamental snapshots.

Checks metadata, statement coverage/periods, nulls, obvious unit ambiguity, and
summary-vs-statement differences. Differences across provider fields are warnings,
not proof of an error, because the provider may use different period bases.
"""
from datetime import datetime
import math

STATEMENT_NAMES = ("income_statement", "balance_sheet", "cash_flow")

def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))

def _row_value(snapshot, statement, labels, period_index=0):
    rows = (snapshot.get("statements", {}).get(statement, {}) or {}).get("rows", {}) or {}
    for wanted in labels:
        for label, values in rows.items():
            if label.strip().casefold() == wanted.casefold():
                if len(values) > period_index and _number(values[period_index]):
                    return float(values[period_index]), label
    return None, None

def validate_fundamentals(snapshot):
    metrics = snapshot.get("metrics", {}) or {}
    raw_statements = snapshot.get("statements", {}) or {}
    statements = raw_statements.get("annual", raw_statements) or {}
    quarterly = raw_statements.get("quarterly", {}) or {}
    checks = []
    def add(severity, code, message, detail=""):
        checks.append({"severity": severity, "code": code, "message": message, "detail": detail})

    if not snapshot.get("ticker"):
        add("ERROR", "missing_ticker", "Ticker metadata is missing.")
    if not snapshot.get("provider"):
        add("WARNING", "missing_provider", "Provider metadata is missing.")
    if not snapshot.get("retrieved_utc"):
        add("WARNING", "missing_timestamp", "Retrieval timestamp is missing.")
    else:
        try:
            datetime.fromisoformat(snapshot["retrieved_utc"].replace("Z", "+00:00"))
        except Exception:
            add("WARNING", "invalid_timestamp", "Retrieval timestamp is not valid ISO-8601.")

    available = 0
    for name in STATEMENT_NAMES:
        block = statements.get(name) or {}
        periods = block.get("periods") or []
        rows = block.get("rows") or {}
        if rows:
            available += 1
            if not periods:
                add("WARNING", "periods_missing", f"{name} has rows but no period labels.")
            if len(periods) > 1 and len(set(periods)) != len(periods):
                add("WARNING", "duplicate_periods", f"{name} contains duplicate period labels.")
            if len(periods) > 1:
                try:
                    parsed = [datetime.fromisoformat(str(p)[:10]) for p in periods]
                    if parsed != sorted(parsed, reverse=True):
                        add("WARNING", "period_order", f"{name} periods are not newest-first.")
                except Exception:
                    add("WARNING", "period_parse", f"{name} period labels could not be normalized.")
            if not any(any(_number(v) for v in vals) for vals in rows.values()):
                add("ERROR", "no_numeric_statement_values", f"{name} contains no usable numeric values.")
        else:
            add("WARNING", "statement_unavailable", f"{name} was not returned by the provider.")

    if snapshot.get("available_statement_count", available) != available:
        add("WARNING", "statement_count_mismatch", "Statement count metadata does not match returned statements.")
    if snapshot.get("available_metric_count", len(metrics)) != len(metrics):
        add("WARNING", "metric_count_mismatch", "Metric count metadata does not match returned metrics.")

    # Provider summary values may be TTM while statements are fiscal-year. Flag, don't reconcile blindly.
    comparisons = [
        ("operatingCashflow", "cash_flow", ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"), "operating cash flow"),
        ("totalDebt", "balance_sheet", ("Total Debt",), "total debt"),
        ("freeCashflow", "cash_flow", ("Free Cash Flow",), "free cash flow"),
    ]
    for metric_key, statement, labels, label in comparisons:
        summary = metrics.get(metric_key)
        statement_value, row_name = _row_value(snapshot, statement, labels)
        if _number(summary) and statement_value is not None:
            scale = max(abs(float(summary)), abs(statement_value), 1.0)
            difference = abs(float(summary) - statement_value) / scale
            if difference > 0.15:
                add("WARNING", "period_basis_difference",
                    f"Summary {label} differs from latest annual statement value.",
                    f"Summary={float(summary):,.0f}; statement {row_name}={statement_value:,.0f}. "
                    "Could reflect trailing-twelve-month versus fiscal-year or provider-definition differences; verify period basis before use.")

    growth_map = [
        ("revenueGrowth", "income_statement", ("Operating Revenue", "Total Revenue"), "revenue"),
        ("earningsGrowth", "income_statement", ("Net Income", "Net Income Common Stockholders"), "net income"),
    ]
    for metric_key, statement, labels, label in growth_map:
        provider_growth = metrics.get(metric_key)
        current, row = _row_value(snapshot, statement, labels, 0)
        previous, _ = _row_value(snapshot, statement, labels, 1)
        if _number(provider_growth) and current is not None and previous not in (None, 0):
            annual_growth = current / previous - 1
            if abs(float(provider_growth) - annual_growth) > 0.20:
                add("WARNING", "growth_period_difference",
                    f"Provider {label} growth differs from two-period annual-statement calculation.",
                    f"Provider={float(provider_growth):.1%}; annual-statement calculation={annual_growth:.1%}. "
                    "The fields may use different periods or definitions.")

    dividend = metrics.get("dividendYield")
    if _number(dividend) and 0.5 < float(dividend) <= 100:
        add("WARNING", "percentage_unit_ambiguous",
            "Dividend yield unit may be ambiguous.",
            f"Raw provider value={float(dividend):g}. Confirm whether this field is a fraction or percentage before formatting.")

    quarterly_available = sum(1 for name in STATEMENT_NAMES if (quarterly.get(name) or {}).get("rows"))
    critical_codes = {"period_basis_difference", "growth_period_difference", "percentage_unit_ambiguous"}
    critical_warnings = [x for x in checks if x["severity"] == "ERROR" or
                         (x["severity"] == "WARNING" and x["code"] in critical_codes)]
    fundamental_status = "INCOMPLETE" if critical_warnings or available < 3 else "PROVISIONAL"
    if not checks:
        add("PASS", "basic_checks_pass", "No obvious structural or reconciliation warnings were detected.")
    errors = sum(1 for x in checks if x["severity"] == "ERROR")
    warnings = sum(1 for x in checks if x["severity"] == "WARNING")
    status = "BLOCKED" if errors else "REVIEW REQUIRED" if warnings else "BASIC CHECKS PASSED"
    return {
        "status": status,
        "summary": {"errors": errors, "warnings": warnings, "checks": len(checks), "statements_available": available,
                    "quarterly_statements_available": quarterly_available},
        "fundamental_assessment": fundamental_status,
        "checks": checks,
        "use_guidance": (
            "Do not treat flagged summary values as reconciled facts. Use statement values only with their displayed period labels; "
            "keep provider metrics separate and explicitly label their period basis as unknown unless supplied. "
            "If fundamental_assessment is INCOMPLETE, the Supervisor must explicitly label the fundamental assessment INCOMPLETE."
        )
    }
