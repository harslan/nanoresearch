"""
plot.py — Compare learning curves: informed vs. blind.

Usage:
  python plot.py
  python plot.py --output results.png
"""

import json
import os
import argparse
import matplotlib.pyplot as plt

ORACLE = 541_236


def load_curve(path: str) -> list[float]:
    """Load findings and return cumulative best profit at each iteration."""
    if not os.path.exists(path):
        return []
    profits = []
    best = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            finding = json.loads(line)
            if finding.get("status") in ("keep", "discard", "crash", "error"):
                best = max(best, finding.get("profit", 0))
                profits.append(best)
    return profits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results.png")
    parser.add_argument("--informed", default="findings_informed.jsonl")
    parser.add_argument("--blind", default="findings_blind.jsonl")
    args = parser.parse_args()

    informed = load_curve(args.informed)
    blind = load_curve(args.blind)

    if not informed and not blind:
        print("No findings files found. Run nanoresearch.py first.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    if informed:
        ax.plot(range(1, len(informed) + 1), informed,
                color="#2a7f6f", linewidth=2, label=f"Informed ({len(informed)} experiments)")
    if blind:
        ax.plot(range(1, len(blind) + 1), blind,
                color="#c45d3e", linewidth=2, label=f"Blind ({len(blind)} experiments)")

    ax.axhline(y=ORACLE, color="#b8860b", linestyle="--", linewidth=1, alpha=0.5, label=f"Oracle ${ORACLE:,}")

    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("Annual Profit ($)", fontsize=12)
    ax.set_title("Agents that remember what they tried learn faster", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # Format y-axis as dollars
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.output}")

    # Print summary
    if informed:
        print(f"Informed: started ${informed[0]:,.0f}, ended ${informed[-1]:,.0f} ({informed[-1]/ORACLE*100:.1f}%)")
    if blind:
        print(f"Blind:    started ${blind[0]:,.0f}, ended ${blind[-1]:,.0f} ({blind[-1]/ORACLE*100:.1f}%)")


if __name__ == "__main__":
    main()
