#!/usr/bin/env python3
"""Interactive investment research runner.

Prompts for a research brief, picks the universe, runs the analyst on each name,
synthesizes a comparison, and generates ranked investment ideas. Saves all artifacts
under research/<YYYY-MM-DD>_<slug>/.

Usage:
    python investigate.py
    python investigate.py "investigate UK insurance industry, compare PRU/AV/MNG/LGEN"
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import anthropic

from agents import (
    analyst_report,
    comparison_report,
    format_dialogue,
    load_memory,
    pick_universe,
    pm_decision,
)

BASE = Path(__file__).resolve().parent
ANALYST_MEMORY = BASE / "analyst" / "memory"
PM_MEMORY = BASE / "pm" / "memory"
RESEARCH = BASE / "research"


def slugify(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")[:60] or "investigation"


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def prompt_brief() -> str:
    """Multi-line stdin: empty line OR Ctrl-D ends the brief."""
    print("=" * 64)
    print(" Investment research session")
    print("=" * 64)
    print("What do you want to investigate?")
    print("(Type your brief. End with a blank line, or Ctrl-D.)")
    print()
    lines: list[str] = []
    try:
        while True:
            prompt_str = "> " if not lines else "  "
            line = input(prompt_str).rstrip()
            if not line:
                if lines:
                    break
                continue
            lines.append(line)
    except EOFError:
        print()
    return " ".join(lines).strip()


def confirm(prompt: str, default: bool = True) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    try:
        ans = input(prompt + suffix).strip().lower()
    except EOFError:
        return default
    if not ans:
        return default
    return ans in ("y", "yes")


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 1

    if len(sys.argv) > 1:
        brief = " ".join(sys.argv[1:]).strip()
    else:
        brief = prompt_brief()

    if not brief:
        print("No brief provided. Exiting.", file=sys.stderr)
        return 1

    today = datetime.now().strftime("%Y-%m-%d")
    slug = slugify(brief)
    run_dir = RESEARCH / f"{today}_{slug}"
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(run_dir)
    log = logging.getLogger("investigate")

    (run_dir / "brief.md").write_text(f"# Research Brief ({today})\n\n{brief}\n")
    log.info("Run dir: %s", run_dir)
    log.info("Brief: %s", brief[:200] + ("..." if len(brief) > 200 else ""))

    client = anthropic.Anthropic()
    analyst_mem = load_memory(ANALYST_MEMORY)
    pm_mem = load_memory(PM_MEMORY)
    log.info(
        "Memory loaded | analyst=%d chars, pm=%d chars",
        len(analyst_mem),
        len(pm_mem),
    )

    # ---- Stage 1: universe ----
    log.info("Stage 1/4: picking universe...")
    universe = pick_universe(client, brief, analyst_mem)
    (run_dir / "universe.json").write_text(json.dumps(universe, indent=2))
    companies = universe["companies"]
    log.info(
        "Universe (%d names): %s",
        len(companies),
        ", ".join(f"{c['name']} ({c['ticker']})" for c in companies),
    )

    print()
    print("Proposed universe:")
    for c in companies:
        print(f"  - {c['name']} ({c['ticker']}) — {c['rationale']}")
    print()
    if not confirm("Proceed with research?"):
        log.info("Aborted by user")
        print("Aborted. Brief and universe saved to:", run_dir)
        return 0

    # ---- Stage 2: per-company reports ----
    reports: list[dict] = []
    for i, c in enumerate(companies, 1):
        name, ticker = c["name"], c["ticker"]
        log.info("Stage 2/4: report %d/%d — %s (%s)", i, len(companies), name, ticker)
        try:
            report_text = analyst_report(client, name, ticker, brief, analyst_mem)
            if not report_text.strip():
                log.error("[%s] empty report — skipping", ticker)
                continue
            file_slug = slugify(ticker) or slugify(name)
            path = reports_dir / f"{file_slug}.md"
            path.write_text(f"# {name} ({ticker})\n\n_{today}_\n\n{report_text.strip()}\n")
            reports.append({"name": name, "ticker": ticker, "report": report_text, "path": str(path)})
            log.info("  saved -> %s", path)
        except Exception as e:
            log.exception("[%s] failed: %s", ticker, e)

    if not reports:
        log.error("No reports produced — stopping before comparison/decision")
        return 1

    # ---- Stage 3: comparison ----
    log.info("Stage 3/4: comparison report...")
    comparison = comparison_report(client, brief, reports)
    (run_dir / "comparison.md").write_text(
        f"# Comparison Report ({today})\n\n_Brief: {brief}_\n\n{comparison.strip()}\n"
    )
    log.info("  saved -> comparison.md")

    # ---- Stage 4: PM ↔ analyst dialogue, then decision ----
    log.info("Stage 4/4: PM reviewing + asking follow-ups...")
    decisions, dialogue = pm_decision(client, brief, comparison, reports, pm_mem, analyst_mem)
    (run_dir / "decisions.md").write_text(
        f"# Investment Ideas ({today})\n\n_Brief: {brief}_\n\n{decisions.strip()}\n"
    )
    log.info("  saved -> decisions.md")

    (run_dir / "dialogue.md").write_text(
        f"# PM ↔ Analyst Dialogue ({today})\n\n"
        f"_Brief: {brief}_\n\n"
        f"_{len(dialogue)} follow-up question(s) asked across "
        f"{len({d['ticker'] for d in dialogue})} ticker(s)._\n\n"
        f"{format_dialogue(dialogue)}"
    )
    log.info("  saved -> dialogue.md (%d Q&As)", len(dialogue))

    print()
    print("=" * 64)
    print(" Done. Open the dossier:")
    print(f"   {run_dir}")
    print()
    print(" Recommended reading order:")
    print(f"   1. {run_dir / 'decisions.md'}      (final ideas)")
    print(f"   2. {run_dir / 'dialogue.md'}       (PM↔analyst Q&A)")
    print(f"   3. {run_dir / 'comparison.md'}     (side-by-side)")
    print(f"   4. {reports_dir}/*.md  (per-company)")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
