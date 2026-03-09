"""
nanoresearch.py — Agents that remember what they tried learn faster than agents that don't.

The proof:
  An agent optimizes a policy through iterative experiments.
  In "informed" mode, it reads structured findings from all prior experiments.
  In "blind" mode, it sees only the current policy and score.
  Compare learning curves. Does memory accelerate optimization?

Usage:
  python nanoresearch.py --mode informed --iterations 20
  python nanoresearch.py --mode blind --iterations 20
  python plot.py
"""

import argparse
import json
import os
import time
import re
from pathlib import Path

import anthropic

from prepare import run_simulation, ORACLE_PROFIT, PRODUCTS, COST, PRICE

# ── Config ───────────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 4096

DOMAIN_BRIEF = """You are optimizing a daily inventory ordering policy for a Boston flower shop.

Five perishable products, ordered each morning, sold throughout the day. Unsold stock is thrown away.
No mid-day reorders. One shot per day per product.

Products: roses ($8 cost, $25 price), tulips ($4/$14), orchids ($15/$45), sunflowers ($3/$10), lilies ($4/$13).

Key facts:
- Valentine's Day (Feb 14) is the biggest day for roses.
- Mother's Day (2nd Sunday in May) is huge for lilies and orchids.
- Weekends are stronger than weekdays.
- When roses sell out, some customers buy tulips instead (substitution).
- Sunflowers have a strong summer season.
- Your sales data is CENSORED: you only see min(ordered, true_demand). Stock-outs are invisible.

The policy receives: day (0-364), product name, sales_history (censored), order_history.
It returns an integer order quantity. The simulation is deterministic.

Oracle profit (perfect information): ${oracle:,.0f}. Your job: close the gap.
""".format(oracle=ORACLE_PROFIT)


# ── Findings I/O ─────────────────────────────────────────────────────────────

def load_findings(path: str) -> list[dict]:
    """Load structured findings from JSONL."""
    if not os.path.exists(path):
        return []
    findings = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                findings.append(json.loads(line))
    return findings


def save_finding(path: str, finding: dict):
    """Append a single finding to JSONL."""
    with open(path, "a") as f:
        f.write(json.dumps(finding) + "\n")


def format_findings_for_prompt(findings: list[dict], max_recent: int = 30) -> str:
    """Format findings as readable context for the agent."""
    if not findings:
        return "No prior findings. This is the first experiment."

    recent = findings[-max_recent:]
    lines = [f"=== {len(findings)} prior experiments ({len(recent)} most recent shown) ===\n"]

    # Summary stats
    kept = [f for f in findings if f.get("status") == "keep"]
    discarded = [f for f in findings if f.get("status") == "discard"]
    lines.append(f"Kept: {len(kept)}  |  Discarded: {len(discarded)}")
    if kept:
        best = max(kept, key=lambda f: f["profit"])
        lines.append(f"Best so far: ${best['profit']:,.0f} ({best['pct_oracle']:.1f}%) — {best['description']}")
    lines.append("")

    for f in recent:
        status = "✓ KEPT" if f.get("status") == "keep" else "✗ DISCARDED"
        lines.append(f"[#{f['iteration']}] {status}  ${f['profit']:,.0f} ({f['pct_oracle']:.1f}%)")
        lines.append(f"  Hypothesis: {f['hypothesis']}")
        lines.append(f"  Change: {f['description']}")
        if f.get("key_finding"):
            lines.append(f"  Finding: {f['key_finding']}")
        lines.append("")

    return "\n".join(lines)


# ── Agent ────────────────────────────────────────────────────────────────────

def build_prompt(current_policy: str, current_profit: float, findings: list[dict], mode: str) -> str:
    """Build the prompt for the agent."""
    pct = current_profit / ORACLE_PROFIT * 100

    prompt = DOMAIN_BRIEF + "\n"
    prompt += f"CURRENT POLICY (profit: ${current_profit:,.0f}, {pct:.1f}% of oracle):\n"
    prompt += f"```python\n{current_policy}\n```\n\n"

    if mode == "informed" and findings:
        prompt += "PRIOR FINDINGS:\n"
        prompt += format_findings_for_prompt(findings)
        prompt += "\n"
    elif mode == "blind":
        prompt += "(No prior findings available.)\n\n"

    prompt += """Propose ONE specific change to improve the policy. Think carefully:
- What pattern in the domain might the current policy be missing?
- If there are prior findings, what worked? What didn't? What's untried?
- Focus on the biggest remaining gap.

Respond in EXACTLY this format:

HYPOTHESIS: <one sentence — what you think will improve profit and why>

DESCRIPTION: <one sentence — what you're changing in the code>

```python
<complete new policy.py — the entire file, not just a diff>
```"""

    return prompt


def extract_code(response: str) -> str:
    """Extract Python code block from agent response."""
    pattern = r"```python\s*\n(.*?)```"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_field(response: str, field: str) -> str:
    """Extract a labeled field from the response."""
    pattern = rf"{field}:\s*(.+?)(?:\n\n|\n[A-Z]+:|\n```|$)"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def run_agent_iteration(
    client: anthropic.Anthropic,
    current_policy: str,
    current_profit: float,
    findings: list[dict],
    mode: str,
    iteration: int,
) -> dict:
    """Run one iteration of the agent loop. Returns a finding."""

    prompt = build_prompt(current_policy, current_profit, findings, mode)

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.content[0].text

    hypothesis = extract_field(text, "HYPOTHESIS")
    description = extract_field(text, "DESCRIPTION")
    new_code = extract_code(text)

    if new_code is None:
        return {
            "iteration": iteration,
            "profit": current_profit,
            "pct_oracle": current_profit / ORACLE_PROFIT * 100,
            "status": "error",
            "hypothesis": hypothesis or "N/A",
            "description": "Failed to extract code from response",
            "key_finding": "Agent response did not contain a valid Python code block.",
        }

    # Evaluate the proposed policy
    new_profit = run_simulation(new_code)

    if new_profit == float("-inf"):
        return {
            "iteration": iteration,
            "profit": current_profit,
            "pct_oracle": current_profit / ORACLE_PROFIT * 100,
            "status": "crash",
            "hypothesis": hypothesis,
            "description": description,
            "key_finding": "Policy crashed during simulation.",
        }

    delta = new_profit - current_profit
    kept = delta > 0

    finding = {
        "iteration": iteration,
        "profit": new_profit if kept else current_profit,
        "new_profit": new_profit,
        "delta": delta,
        "pct_oracle": (new_profit if kept else current_profit) / ORACLE_PROFIT * 100,
        "status": "keep" if kept else "discard",
        "hypothesis": hypothesis,
        "description": description,
        "key_finding": "",
    }

    if kept:
        finding["key_finding"] = f"Improved by ${delta:,.0f}. Change: {description}"
    else:
        finding["key_finding"] = f"Regressed by ${-delta:,.0f}. {description} does not help."

    return finding, new_code if kept else None


# ── Main loop ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="nanoresearch — agents that remember learn faster")
    parser.add_argument("--mode", choices=["informed", "blind"], required=True,
                        help="informed = reads prior findings, blind = no memory")
    parser.add_argument("--iterations", type=int, default=20,
                        help="number of experiments to run")
    parser.add_argument("--findings", type=str, default=None,
                        help="path to findings JSONL (default: findings_{mode}.jsonl)")
    parser.add_argument("--resume", action="store_true",
                        help="resume from existing findings file")
    args = parser.parse_args()

    findings_path = args.findings or f"findings_{args.mode}.jsonl"
    policy_path = "policy.py"

    # Load or initialize
    if args.resume and os.path.exists(findings_path):
        findings = load_findings(findings_path)
        print(f"Resuming from {len(findings)} prior findings")
    else:
        findings = []
        if os.path.exists(findings_path) and not args.resume:
            # Back up existing findings
            backup = findings_path + ".bak"
            os.rename(findings_path, backup)
            print(f"Backed up existing findings to {backup}")

    # Read current policy
    current_policy = Path(policy_path).read_text()
    current_profit = run_simulation(current_policy)
    pct = current_profit / ORACLE_PROFIT * 100

    print(f"\n{'='*60}")
    print(f"  nanoresearch — mode: {args.mode}")
    print(f"  Oracle:  ${ORACLE_PROFIT:>12,.0f}")
    print(f"  Start:   ${current_profit:>12,.0f}  ({pct:.1f}%)")
    print(f"  Target:  {args.iterations} iterations")
    print(f"  Findings: {findings_path}")
    print(f"{'='*60}\n")

    client = anthropic.Anthropic()
    start_profit = current_profit

    for i in range(1, args.iterations + 1):
        iteration_num = len(findings) + 1
        print(f"[{i}/{args.iterations}] Experiment #{iteration_num}...", end=" ", flush=True)

        try:
            result = run_agent_iteration(
                client, current_policy, current_profit,
                findings if args.mode == "informed" else [],
                args.mode, iteration_num,
            )

            # run_agent_iteration returns (finding, new_code) or just finding on error
            if isinstance(result, tuple):
                finding, new_code = result
            else:
                finding = result
                new_code = None

            # Update state if improvement
            if new_code is not None:
                current_policy = new_code
                current_profit = finding["profit"]
                Path(policy_path).write_text(new_code)

            # Record finding
            findings.append(finding)
            save_finding(findings_path, finding)

            status = finding["status"].upper()
            profit = finding.get("new_profit", finding["profit"])
            pct = finding["pct_oracle"]
            delta = finding.get("delta", 0)
            delta_str = f"+${delta:,.0f}" if delta > 0 else f"-${-delta:,.0f}" if delta < 0 else "$0"

            print(f"{status:>8}  ${profit:>10,.0f}  ({pct:.1f}%)  {delta_str:>10}  {finding['description'][:50]}")

        except Exception as e:
            print(f"ERROR: {e}")
            error_finding = {
                "iteration": iteration_num,
                "profit": current_profit,
                "pct_oracle": current_profit / ORACLE_PROFIT * 100,
                "status": "error",
                "hypothesis": "N/A",
                "description": f"API/system error: {str(e)[:100]}",
                "key_finding": str(e)[:200],
            }
            findings.append(error_finding)
            save_finding(findings_path, error_finding)

        # Brief pause to avoid rate limits
        time.sleep(1)

    # Summary
    end_profit = current_profit
    end_pct = end_profit / ORACLE_PROFIT * 100
    kept = sum(1 for f in findings if f.get("status") == "keep")
    total = len(findings)

    print(f"\n{'='*60}")
    print(f"  Done. {args.iterations} iterations in {args.mode} mode.")
    print(f"  Start:   ${start_profit:>12,.0f}  ({start_profit/ORACLE_PROFIT*100:.1f}%)")
    print(f"  End:     ${end_profit:>12,.0f}  ({end_pct:.1f}%)")
    print(f"  Gain:    ${end_profit - start_profit:>12,.0f}")
    print(f"  Kept:    {kept}/{total} experiments")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
