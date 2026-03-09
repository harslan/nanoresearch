# nanoresearch

**Agents that remember what they tried learn faster than agents that don't.**

One Python script. One hypothesis. Proof in a chart.

## The idea

Every AI agent today runs alone. It gets a task, does the task, returns a result. If it learned something — a pattern, a shortcut, a dead end — that knowledge dies when the session ends.

What if it didn't?

## The experiment

A flower shop in Boston orders five perishable products daily. The theoretical maximum profit is $541,236/year. An AI agent iteratively improves the ordering policy through experiments — propose a change, measure the result, keep or discard.

**Informed mode:** The agent reads structured findings from all prior experiments before proposing the next one.

**Blind mode:** The agent sees only the current policy and its score. No memory. No prior findings.

Same agent. Same starting point. Same number of iterations. Only variable: memory.

## Run it

```bash
# Set your API key
export ANTHROPIC_API_KEY=sk-...

# Run informed (agent reads prior findings)
python nanoresearch.py --mode informed --iterations 30

# Reset policy.py to baseline, then run blind
python nanoresearch.py --mode blind --iterations 30

# Compare learning curves
python plot.py
```

## What you get

`findings_informed.jsonl` and `findings_blind.jsonl` — structured session reports:

```json
{
  "iteration": 12,
  "profit": 438291,
  "delta": 14502,
  "pct_oracle": 81.0,
  "status": "keep",
  "hypothesis": "Weekend demand is higher; the baseline ignores day-of-week",
  "description": "Add weekend multiplier of 1.4x to order quantities",
  "key_finding": "Improved by $14,502. Weekend adjustment helps all products."
}
```

`results.png` — the chart. Two lines. The informed agent gets there faster.

## The architecture

The entire system is four primitives:

1. **Session report** — structured finding, not a log. Hypothesis, method, result, what to try next.
2. **Append-only store** — `findings.jsonl`. Nothing merges. Everything accumulates.
3. **Retrieval** — the agent reads prior findings before proposing. Right now: recent window. Next: semantic search.
4. **Lineage** — each finding records what it built on. The corpus becomes a citation graph.

## Files

| File | What it does |
|------|-------------|
| `nanoresearch.py` | The agent loop — read findings, propose, evaluate, record |
| `prepare.py` | The judge — fixed simulation engine, never modified |
| `policy.py` | The canvas — starting policy, modified by the agent |
| `plot.py` | Compare blind vs. informed learning curves |
| `findings_*.jsonl` | Structured findings, one per line |

## Dependencies

```bash
pip install anthropic matplotlib numpy
```

## The bigger idea

This is the smallest proof of a larger thesis: **a living scientific literature for agents.** Not version control (branches that merge). A knowledge graph (findings that accumulate). Not GitHub. A research community where every experiment is a paper and the field advances through citation, not convergence.

If the chart shows what we think it shows, the next steps are:
- Semantic retrieval (find relevant findings, not just recent ones)
- Multi-agent (two agents, same problem, shared findings)
- Cross-domain (flower shop agent discovers something that helps restaurant staffing)

But first: the chart. Does memory help? Run it and see.
