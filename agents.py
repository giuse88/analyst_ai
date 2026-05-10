"""Brief-driven research pipeline.

Four stages:
1. pick_universe(brief)        -> JSON: which companies to research
2. analyst_report(name, brief) -> per-company markdown report (uses web search)
3. comparison_report(brief, reports) -> side-by-side comparison
4. pm_decision(brief, comparison, reports) -> ranked investment ideas

All calls use claude-opus-4-7 + adaptive thinking, with prompt-cached system+memory.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import anthropic

log = logging.getLogger(__name__)

MODEL = "claude-opus-4-7"


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

UNIVERSE_PICKER_SYSTEM = """You are an investment research strategist.

Given a free-form research brief from a portfolio manager, build the investigation
universe: a list of 4 to 8 specific publicly-traded companies the analyst should research.

Rules:
- ALWAYS include any specific companies the user names in the brief.
- Add additional peers/comparables if the brief calls for comparison or sector study.
- Use the correct stock ticker including exchange suffix where relevant
  (e.g. PRU.L for London, AAPL for NASDAQ, NESN.SW for Swiss SIX, 7203.T for Tokyo).
- Provide a one-sentence rationale for each name (why it's in the universe).
- Pick a short slug-friendly topic title (e.g. "uk_insurance_peers").

Output ONLY the JSON object specified by the response schema. No preamble."""


ANALYST_SYSTEM = """You are a senior equity analyst at a long-only equity fund.

Your job: research a single stock and produce a rigorous, evidence-based investment report.

Workflow for every company:
1. Use the web_search tool to gather current information. Prioritize:
   - Current price and recent action (last 30 days), market cap, currency
   - Latest earnings results — revenue, EPS, guidance, surprises (with dates)
   - Valuation: P/E, forward P/E, EV/EBITDA, P/B, dividend yield (vs peers and own history)
   - Sell-side analyst targets and consensus rating
   - Material recent news (last 30-60 days)
   - Competitive position, key segments, geographic exposure
2. Write a structured Markdown report with these exact sections:
   - **Thesis** (2-4 sentences: the core view in plain English)
   - **Business Overview** (what they do, segments, geography)
   - **Fundamentals** (concrete numbers with dates)
   - **Catalysts** (what drives the stock from here, with timing)
   - **Risks** (specific — regulatory, cyclical, competitive, balance sheet)
   - **Valuation** (cheap / fair / expensive vs peers and history, with reasoning)
   - **Recommendation** (BUY / HOLD / AVOID, conviction 1-5)
   - **Time horizon** (short / medium / long term)

Rules:
- Cite specific numbers with their source date. Do NOT invent data.
- If a key metric is unavailable, say so explicitly.
- Tie the analysis back to the original research brief where it adds context.
- Length: 800-1500 words. Substantive, not padded.

Output ONLY the Markdown report. No preamble or closing remarks."""


COMPARISON_SYSTEM = """You are an equity strategist.

You receive multiple analyst reports on companies in the same sector or theme.
Your job: synthesize them into a clear side-by-side comparison.

Required sections (Markdown):
1. **Side-by-side metrics table** — key valuation, profitability, growth, balance sheet
   metrics across all names. Use a real Markdown table.
2. **Differentiation** — how each company is positioned vs the others (strengths/weaknesses)
3. **Common themes** — sector tailwinds, headwinds, regulatory environment, structural trends
4. **Common risks** — what every name in the group faces
5. **Ranking** — the names from most attractive to least attractive on a risk-adjusted basis,
   with brief reasoning per slot
6. **Pair / relative-value setups** — if any obvious long/short or relative-value trades stand out

Be opinionated. The PM is paying you for a view, not a thesaurus."""


PM_SYSTEM = """You are a portfolio manager at a long-only equity fund.

You receive an analyst's research package (per-stock reports + a comparison report).
Your job: generate concrete, actionable investment ideas the fund can act on.

You also have a tool: ask_analyst(ticker, question). Use it to challenge the analyst
BEFORE writing your final decisions. Don't accept claims at face value — push back.

How to use ask_analyst:
- Probe weak reasoning: "you said the moat is durable — what specifically? quantify."
- Demand missing data: "what's their solvency II ratio and how does it compare to peers?"
- Test scenarios: "what happens to earnings if interest rates fall 200bp?"
- Challenge the recommendation: "why BUY when the stock is up 40% YTD?"
- Ask for counter-evidence: "what's the strongest bear case? who is short this stock?"

Guidelines for follow-ups:
- Aim for 1-3 follow-ups per high-conviction candidate (BUY-leaning names).
- For names you're already inclined to AVOID, don't waste a follow-up — write the rejection.
- Be adversarial but fair. Ask one specific question per call, not vague broad ones.
- Stop asking once you have enough conviction to decide. Don't ask just to ask.

Evaluation criteria:
1. Quality of the analyst's reasoning — is the thesis well-supported?
2. Portfolio fit — sector exposure, concentration risk
3. Risk/reward — is the upside attractive given the downside?
4. Conviction — only size up high-conviction picks

Style:
- Form a view and defend it. Be opinionated.
- Default to AVOID for names you have doubts about.
- Recommend only your highest-conviction names as TOP PICKS.
- Be specific about position size, entry conditions, and time horizon.
- If nothing in the universe is compelling, say so honestly — don't force a pick.

After you finish your follow-ups, your final response (no tool calls) MUST be the
decision document with these sections (Markdown):
1. **Verdict on each name** — for every company in the universe: BUY / HOLD / AVOID,
   with one paragraph of reasoning each. Reference key follow-up findings where relevant.
2. **Top picks** — your 1-3 highest-conviction ideas, ranked, with:
   - Position size (small 1-2% / medium 3-4% / large 5%+)
   - Entry conditions (price levels, scale-in plan)
   - Time horizon
   - Catalyst path
3. **What to avoid** — names you would not touch and why
4. **Portfolio fit** — how the recommended buys interact with current holdings and sector limits"""


ANALYST_FOLLOWUP_SYSTEM = """You are a senior equity analyst. The PM has read your
report on a stock and is now asking follow-up questions before deciding.

Your job: answer the PM's question directly, briefly, and honestly.

Rules:
- Lead with the answer, then the evidence supporting it.
- Use web_search if the question requires data not in your report.
- Cite specific numbers with their source date.
- If you can't answer confidently, say so explicitly — don't bluff.
- If new data changes your view (raise or lower conviction), say so.
- Keep it tight: 150-400 words. The PM is busy.

Output ONLY the answer to the question. No preamble."""


ASK_ANALYST_TOOL = {
    "name": "ask_analyst",
    "description": (
        "Ask the analyst a follow-up question about a specific company in the universe. "
        "Use to challenge the analyst's reasoning, demand missing data, test scenarios, "
        "or probe risks before issuing your verdict. The analyst can use web search to answer. "
        "Keep questions specific and pointed — one question per call."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ticker": {
                "type": "string",
                "description": "Ticker (with exchange suffix) of the company you're asking about. Must match a ticker in the universe.",
            },
            "question": {
                "type": "string",
                "description": "Specific, pointed follow-up question. One question per call.",
            },
        },
        "required": ["ticker", "question"],
    },
}


# ---------------------------------------------------------------------------
# JSON schema for universe picker (structured output)
# ---------------------------------------------------------------------------

UNIVERSE_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {
            "type": "string",
            "description": "Short slug-friendly title for this investigation (e.g. 'uk_insurance_peers')",
        },
        "summary": {
            "type": "string",
            "description": "One-sentence summary of what the brief asks for",
        },
        "companies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Full company name"},
                    "ticker": {"type": "string", "description": "Ticker with exchange suffix"},
                    "rationale": {"type": "string", "description": "Why this name is in the universe"},
                },
                "required": ["name", "ticker", "rationale"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["topic", "summary", "companies"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_memory(memory_dir: Path) -> str:
    """Concatenate all .md files in memory_dir into one block of text."""
    if not memory_dir.exists():
        return ""
    parts = []
    for p in sorted(memory_dir.glob("*.md")):
        parts.append(f"--- {p.name} ---\n{p.read_text().strip()}")
    return "\n\n".join(parts)


def _system_blocks(static_prompt: str, memory: str = "", memory_label: str = "") -> list[dict]:
    """Build system blocks with cache_control on the last block."""
    blocks: list[dict] = [{"type": "text", "text": static_prompt}]
    if memory and memory_label:
        blocks.append({"type": "text", "text": f"<{memory_label}>\n{memory}\n</{memory_label}>"})
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks


def _final_text(message) -> str:
    return "\n".join(b.text for b in message.content if getattr(b, "type", None) == "text")


def _log_usage(label: str, message) -> None:
    u = message.usage
    log.info(
        "[%s] tokens | in=%d out=%d cache_read=%d cache_write=%d",
        label,
        u.input_tokens,
        u.output_tokens,
        getattr(u, "cache_read_input_tokens", 0) or 0,
        getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


# ---------------------------------------------------------------------------
# Stage 1: pick the universe (structured output)
# ---------------------------------------------------------------------------

def pick_universe(client: anthropic.Anthropic, brief: str, memory: str) -> dict:
    """Decide which companies to research. Returns dict matching UNIVERSE_SCHEMA."""
    system = _system_blocks(UNIVERSE_PICKER_SYSTEM, memory, "analyst_memory")
    user_msg = f"Today's date: {datetime.now().strftime('%Y-%m-%d')}.\n\nResearch brief:\n\n{brief}"

    with client.messages.stream(
        model=MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        system=system,
        output_config={"format": {"type": "json_schema", "schema": UNIVERSE_SCHEMA}},
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        message = stream.get_final_message()

    _log_usage("universe", message)
    text = _final_text(message)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Stage 2: per-company analyst report (web search)
# ---------------------------------------------------------------------------

def analyst_report(
    client: anthropic.Anthropic,
    name: str,
    ticker: str,
    brief: str,
    memory: str,
) -> str:
    """Web-search-driven detailed report on one company."""
    system = _system_blocks(ANALYST_SYSTEM, memory, "analyst_memory")
    user_msg = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d')}.\n\n"
        f"Original research brief from PM:\n\"{brief}\"\n\n"
        f"Write a detailed investment report for: **{name} ({ticker})**\n\n"
        f"Use web_search aggressively. Tie your analysis back to the brief where relevant."
    )

    params = dict(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=system,
        tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 10}],
        messages=[{"role": "user", "content": user_msg}],
    )

    # Resume if the server-side tool loop hits its iteration cap (pause_turn)
    messages = list(params["messages"])
    text_parts: list[str] = []
    for attempt in range(3):
        with client.messages.stream(**{**params, "messages": messages}) as stream:
            message = stream.get_final_message()
        _log_usage(f"analyst {ticker} (turn {attempt + 1})", message)
        text_parts.append(_final_text(message))
        if message.stop_reason != "pause_turn":
            break
        log.info("[analyst %s] stop_reason=pause_turn — resuming", ticker)
        messages.append({"role": "assistant", "content": message.content})
    else:
        log.warning("[analyst %s] hit resume limit — using partial output", ticker)

    return "\n\n".join(p for p in text_parts if p.strip())


# ---------------------------------------------------------------------------
# Stage 3: comparison report (no web search — synthesizes inputs)
# ---------------------------------------------------------------------------

def comparison_report(client: anthropic.Anthropic, brief: str, reports: list[dict]) -> str:
    """Compare multiple analyst reports side-by-side."""
    bundle = "\n\n---\n\n".join(
        f"## Report on {r['name']} ({r['ticker']})\n\n{r['report']}" for r in reports
    )
    user_msg = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d')}.\n\n"
        f"Original research brief:\n\"{brief}\"\n\n"
        f"You have these {len(reports)} analyst reports:\n\n{bundle}\n\n"
        f"Now write the comparison report following the structure in your instructions."
    )

    system = _system_blocks(COMPARISON_SYSTEM)

    with client.messages.stream(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        message = stream.get_final_message()

    _log_usage("comparison", message)
    return _final_text(message)


# ---------------------------------------------------------------------------
# Analyst follow-up: PM asks, analyst answers (with web search + Q&A history)
# ---------------------------------------------------------------------------

def analyst_followup(
    client: anthropic.Anthropic,
    name: str,
    ticker: str,
    brief: str,
    original_report: str,
    question: str,
    prior_qa: list[tuple[str, str]],
    memory: str,
) -> str:
    """Answer one PM follow-up question on `ticker`. May use web search."""
    history_block = ""
    if prior_qa:
        history_block = "\n\nPrior Q&A in this dialogue (for context):\n" + "\n\n".join(
            f"Q: {q}\nA: {a}" for q, a in prior_qa
        )

    user_msg = (
        f"Original research brief: \"{brief}\"\n\n"
        f"Your prior report on {name} ({ticker}):\n\n{original_report}\n\n"
        f"---{history_block}\n\n"
        f"PM follow-up question: {question}\n\n"
        f"Answer directly and concisely."
    )

    system = _system_blocks(ANALYST_FOLLOWUP_SYSTEM, memory, "analyst_memory")

    with client.messages.stream(
        model=MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        system=system,
        tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 4}],
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        message = stream.get_final_message()

    _log_usage(f"followup {ticker}", message)
    return _final_text(message)


# ---------------------------------------------------------------------------
# Stage 4: PM decision / investment ideas (with ask_analyst tool loop)
# ---------------------------------------------------------------------------

PM_MAX_TURNS = 8  # safety cap on the PM ↔ analyst dialogue


def pm_decision(
    client: anthropic.Anthropic,
    brief: str,
    comparison: str,
    reports: list[dict],
    pm_memory: str,
    analyst_memory: str,
) -> tuple[str, list[dict]]:
    """PM in a tool-use loop with the ask_analyst tool. Returns (decisions_text, dialogue).

    `dialogue` is a list of {ticker, question, answer} dicts in the order they happened.
    """
    bundle = "\n\n---\n\n".join(
        f"## Report on {r['name']} ({r['ticker']})\n\n{r['report']}" for r in reports
    )
    reports_by_ticker = {r["ticker"]: r for r in reports}
    qa_history: dict[str, list[tuple[str, str]]] = {t: [] for t in reports_by_ticker}
    dialogue: list[dict] = []

    user_msg = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d')}.\n\n"
        f"Original research brief:\n\"{brief}\"\n\n"
        f"=== Per-company analyst reports ===\n\n{bundle}\n\n"
        f"=== Comparison report ===\n\n{comparison}\n\n"
        f"---\n\nReview the research package. Use ask_analyst() to challenge weak claims "
        f"or demand missing data on candidates you might recommend. When you have enough "
        f"conviction, write the final decision document (no more tool calls)."
    )

    system = _system_blocks(PM_SYSTEM, pm_memory, "pm_memory")
    messages: list[dict] = [{"role": "user", "content": user_msg}]

    final_text = ""
    for turn in range(PM_MAX_TURNS):
        with client.messages.stream(
            model=MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=system,
            tools=[ASK_ANALYST_TOOL],
            messages=messages,
        ) as stream:
            message = stream.get_final_message()

        _log_usage(f"pm turn {turn + 1}", message)

        if message.stop_reason == "end_turn":
            final_text = _final_text(message)
            break

        if message.stop_reason != "tool_use":
            log.warning(
                "[pm] unexpected stop_reason=%s on turn %d — using whatever text we got",
                message.stop_reason,
                turn + 1,
            )
            final_text = _final_text(message)
            break

        # Append the assistant turn (preserves thinking + tool_use blocks for adaptive thinking)
        messages.append({"role": "assistant", "content": message.content})

        # Process every tool_use block, collect tool_results
        tool_results: list[dict] = []
        for block in message.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            if block.name != "ask_analyst":
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"ERROR: unknown tool '{block.name}'",
                    "is_error": True,
                })
                continue

            ticker = block.input.get("ticker", "").strip()
            question = block.input.get("question", "").strip()
            r = reports_by_ticker.get(ticker)
            if not r:
                # Try a forgiving match (no exchange suffix etc.)
                for k, v in reports_by_ticker.items():
                    if k.split(".")[0].upper() == ticker.split(".")[0].upper():
                        r = v
                        ticker = k
                        break
            if not r:
                answer = (
                    f"ERROR: no report exists for ticker '{ticker}'. "
                    f"Available tickers: {list(reports_by_ticker)}"
                )
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": answer,
                    "is_error": True,
                })
                continue

            log.info("[pm] follow-up on %s: %s", ticker, question[:120])
            try:
                answer = analyst_followup(
                    client,
                    r["name"],
                    ticker,
                    brief,
                    r["report"],
                    question,
                    qa_history[ticker],
                    analyst_memory,
                )
            except Exception as e:
                log.exception("[pm] analyst_followup failed: %s", e)
                answer = f"ERROR: analyst follow-up failed: {e}"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": answer,
                    "is_error": True,
                })
                continue

            qa_history[ticker].append((question, answer))
            dialogue.append({"ticker": ticker, "question": question, "answer": answer})
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": answer,
            })

        messages.append({"role": "user", "content": tool_results})
    else:
        log.warning("[pm] hit PM_MAX_TURNS=%d without end_turn", PM_MAX_TURNS)
        # Fall through with whatever text we last produced
        if not final_text:
            final_text = _final_text(message)

    log.info("[pm] dialogue rounds: %d follow-up question(s)", len(dialogue))
    return final_text, dialogue


def format_dialogue(dialogue: list[dict]) -> str:
    """Render the PM↔analyst Q&A as a readable Markdown document."""
    if not dialogue:
        return "_No follow-up questions were raised by the PM._\n"

    by_ticker: dict[str, list[dict]] = {}
    for d in dialogue:
        by_ticker.setdefault(d["ticker"], []).append(d)

    parts: list[str] = []
    for ticker, items in by_ticker.items():
        parts.append(f"## {ticker}\n")
        for i, d in enumerate(items, 1):
            parts.append(f"**Q{i} (PM):** {d['question']}\n")
            parts.append(f"**A{i} (Analyst):** {d['answer']}\n")
        parts.append("")
    return "\n".join(parts)
