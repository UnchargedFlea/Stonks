STONKS AI — FINAL STARTER BUILD (PAPER TRADING ONLY), WINDOWS 11

1. Extract this ZIP to a new folder such as Desktop\Stonks-Final.
2. Double-click Start Stonks.bat.
3. First run creates a Python virtual environment and installs dependencies.
4. Browser opens at http://localhost:8501. Keep the terminal window open.

INCLUDES
- Market dashboard, watchlist and charts
- SMA20/50/200, RSI, returns and volatility
- Transparent price-based research score and risk notes
- Company profile facts and provider news when available
- Simple SMA50/SMA200 historical comparison with buy-and-hold
- Fictional $10,000 local paper account
- Rule-based paper trading agent with position sizing limits
- Local trade ledger and CSV export

LIMITATIONS
This is a learning prototype, not a production trading system.
NO live brokerage connection or real order execution exists.
Agent roles are Python rules, not independent generative AI models.
Yahoo Finance data may be delayed, incomplete, revised, rate-limited or unavailable.
Backtesting is simplified, omits important real-world costs and does not predict future performance.
The paper strategy is illustrative and not known to be profitable.

The local fictional account is saved in paper_account.json beside app.py.
Do not put broker passwords, API keys or webhook secrets in this folder.
This software is educational only and is not financial advice.


AGENT TEAM UPDATE
- agent_team.py contains five modular rule-based agents.
- The Agent team tab displays each agent's report and the Supervisor result.
- Agents share a structured analysis object; this is not an LLM multi-agent system.
- Paper trading remains manually triggered and simulated only. No live broker connection.


OLLAMA AI AGENT CONNECTION
1. Install and open Ollama for Windows.
2. In PowerShell, run: ollama list
3. Confirm the model appears as qwen3.8:27b (or edit the model name in the Agent team tab).
4. Keep Ollama running. Its local API is normally available at http://localhost:11434.
5. Start Stonks, open Agent team, click Test Ollama connection, then Run local AI agent team.
6. Four specialist roles run sequentially, followed by the Supervisor. The same local model is reused.
7. First response can take several minutes on a large model.

No OpenAI API key is needed. Stonks calls the local Ollama HTTP API on your own computer.
The model only receives the quantitative snapshot shown in the app; it does not independently
browse the web, SEC filings, or news. AI output is not a trade signal. The existing paper trader
is separate and requires a manual button press. No live brokerage or real order execution is included.


STONKS AI v2 — MULTI-MODEL TEAM
- Market Analyst: Qwen3:8B (default)
- Financial Research Analyst: Qwen Open Finance R 8B (default)
- Technical Analyst: Qwen3:8B (default)
- Risk Manager: Qwen3:8B (default)
- Senior Analyst / Supervisor: Qwen3.8:27B (default)

Open Agent team > Test Ollama connection. Stonks reads installed model names from Ollama.
Choose any installed model for each role. The default assignments are suggestions and can be changed.
The app asks for concise final responses and sets think=false for faster responses where supported.
A complete run makes five sequential model calls and may take several minutes. Keep Ollama running.

IMPORTANT LIMITATIONS AND SAFEGUARDS
- Models only receive the quantitative price/indicator snapshot in the app. No SEC filings,
  verified fundamentals, current valuation ratios, or live news are passed into these prompts.
- Missing facts must be marked NOT PROVIDED. Model outputs still require independent verification;
  prompts cannot guarantee factual accuracy.
- Rule-based risk checks are not replaced by AI. AI reports never authorize or execute orders.
- Paper trading is fictional and separate. No live brokerage connection or real orders exist.


STONKS AI v2.1 — VERIFIED INTELLIGENCE LAYER
- Python computes explicit percentage returns and volatility percentages.
- Python computes price/SMA50, price/SMA200, and SMA50/SMA200 relationships.
- AI agents receive clearly labeled normalized values and are instructed not to recalculate them.
- A separate Python fact-check panel flags common moving-average contradictions and return-unit mistakes.
- The deterministic checks are deliberately conservative and are not a complete semantic fact checker.
- Python's calculations are authoritative for arithmetic; AI reports remain fallible research commentary.
- No live brokerage connection or real-money order execution is included.


STONKS AI v2.2 — VERIFIED INTELLIGENCE LAYER
New in v2.2:
- Python calculates conventional RSI labels: overbought >=70, oversold <=30, otherwise neutral.
- Agents are instructed to use the Python RSI label exactly.
- Fact-checker checks RSI classification contradictions.
- Moving-average and price relationship checks now inspect individual agent reports and handle reversed phrasing.
- Compound claims such as "both moving averages are below price" are checked.
- Possible incomplete/truncated responses are flagged for review.
- CHECK means a possible issue was detected; it is not an automatic verdict.
- PASS only means the implemented checks did not find a known issue. No semantic audit can guarantee correctness.
- No live brokerage connection or real-money order execution is included.


STONKS AI v2.3 — STRUCTURED INTELLIGENCE & MODEL EVALUATION
- Specialist agents are asked for constrained JSON responses with observations, interpretation, risks, missing information, self-critique and explicit structured claims.
- Python compares four structured RSI/moving-average claims directly against verified facts. It no longer tries to infer contradictions from loose prose keyword matches.
- Each agent receives a simple structured-claim score (four checks only). This is NOT an overall measure of research quality.
- Scores and timestamps are saved locally in model_evaluation.json for comparison across runs.
- Supervisor receives structured conclusions and narrative reports, and audits disagreements and missing evidence.
- If a model fails to return valid structured JSON, the report is marked not scored and requires manual review.
- No live brokerage connection or real-money order execution is included.


STONKS AI v2.4 — FUNDAMENTAL INTELLIGENCE
- New Fundamentals tab: provider-reported income statement, balance sheet and cash-flow statement.
- Displays valuation, profitability, leverage, liquidity, growth and cash-flow metrics when returned.
- Exports a JSON snapshot for the selected ticker.
- AI specialists and Supervisor receive the same fundamental snapshot as contextual evidence.
- Source-quality label explicitly says provider-reported / not independently verified.
- Missing statements and fields are identified rather than fabricated.
- Data is retrieved from Yahoo Finance through yfinance; availability, freshness and definitions can vary.
- This is not direct SEC filing ingestion, audited-data verification, intrinsic-value modelling, or a trade signal.
- No live broker connection or real-money order execution has been added.


STONKS AI v2.5 — FUNDAMENTAL DATA INTEGRITY
- Adds deterministic fundamental_validation.py checks.
- Audits provider metadata, statement availability, period labels/order, and count consistency.
- Compares selected provider summary fields with latest statement values; differences are WARNINGS because TTM/fiscal-year bases may differ.
- Compares provider growth metrics with simple two-period annual statement calculations; mismatches are WARNINGS, not assumed errors.
- Flags ambiguous dividend-yield units; displays the raw provider value rather than blindly converting it to a percentage.
- Shows ERROR/WARNING/PASS audit status in the Fundamentals tab.
- Passes the deterministic audit into the AI evidence bundle and instructs agents to surface warnings rather than reconcile incompatible periods.
- Does not claim SEC-level verification, audit assurance, or investment valuation.
- No live trading or brokerage execution.


STONKS AI v2.6 — PERIOD-AWARE FUNDAMENTAL INTELLIGENCE
- Retrieves annual and quarterly income statements, balance sheets and cash-flow statements separately where Yahoo Finance exposes them.
- Quarterly and annual data are shown separately; the app does not silently combine periods.
- Adds transparent rules-based Growth, Profitability, Financial Health and Cash Flow category scores.
- Overall score is withheld unless all four categories have sufficient data; missing values are not treated as zero.
- Scores are broad screening heuristics, not industry-adjusted valuation or buy/sell recommendations.
- Deterministic audit marks the fundamental assessment INCOMPLETE when critical period/growth/unit warnings remain or core annual statements are missing.
- The Supervisor is programmatically required to emit fundamental_assessment=INCOMPLETE when the Python gate says so.
- No live brokerage connection or real-money order execution.


STONKS AI v2.6.1 — OLLAMA REQUEST SIZE FIX
- Sends a compact, bounded fundamental evidence package to local models instead of the entire annual/quarterly statement export.
- Keeps key metrics, selected statement line items, reporting periods, deterministic audit and scorecard.
- This reduces prompt/context pressure that can cause Ollama HTTP 400 errors on large statement payloads.
- HTTP errors now include Ollama's response body and model name for clearer troubleshooting.
- Full statements remain available in the Fundamentals UI and JSON export.


STONKS AI v2.7 — ROLE-SPECIFIC COMPACT AI CONTEXT
- Keeps the complete retrieved annual/quarterly statements in the app and JSON export; compaction changes only what is sent to each model.
- Uses an explicit Python-verified quantitative snapshot allow-list.
- Sends role-specific financial evidence: market context to Market Analyst, income/valuation data to Stock Research, and balance-sheet/cash-flow risk data to Risk Manager.
- Preserves source, retrieval timestamp, provider-quality label and the complete deterministic audit in each specialist handoff.
- Limits specialist JSON output length and sends only concise structured findings to the Supervisor, avoiding duplicated narratives and full statement tables.
- Supervisor receives key financial metrics, reporting-period labels, scorecard, audit warnings, Python facts and specialist findings.
- Specialist requests use a 4,096-token context setting; Supervisor request uses 8,192. Larger context may increase RAM/VRAM use and response time.
- Adds an evidence manifest and approximate prompt character counts to the Supervisor report. Character counts are not tokenizer token counts.
- Regression tests check that selected annual/quarterly periods and audit warnings survive compaction, while irrelevant rows are omitted.
- Compression can change AI conclusions; compare results and manually inspect the full evidence before relying on any interpretation.
- No live brokerage connection or real-money order execution.


V2.8 RELIABLE SPECIALIST OUTPUTS
- Specialist response allowance increased from 300 to 520 tokens.
- Responses are strictly checked for complete JSON, required fields, correct field types, all four claims, and concise list limits.
- A failed response gets one retry with a shorter output instruction and 620-token allowance.
- Failed outputs and a bounded diagnostic excerpt are retained for troubleshooting.
- The Supervisor treats structured_ok=false as a failed input, never as a neutral/no-risk finding.
- This changes agent output handling only. Financial source data, Python calculations and audit warnings are preserved.
- No brokerage integration or live trading is added.
