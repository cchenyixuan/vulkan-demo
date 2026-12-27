"""balance_shares.py LOG [LOG ...] - from the [balance] lines of chain bench logs: every check's fluid share per slab
(before the move of that check), the largest share over the run, and what it means for K real cards: a step lasts as
long as the most loaded card needs, so the fluid-load efficiency is 1 / (K * largest share), here averaged over
the checks (each check stands for the 500 steps before it)."""
import re
import sys

for path in sys.argv[1:]:
    text = open(path, encoding="utf-8", errors="replace").read()
    rows = re.findall(r"\[balance\] frame (\d+): cuts (\[[\d, ]+\]) -> (\[[\d, ]+\]) \(wanted [^)]*\), shares ([\d. /]+) %", text)
    if not rows:
        print(f"{path}: no balance lines")
        continue
    shares = [[float(value) / 100.0 for value in row[3].split("/")] for row in rows]
    slab_count = len(shares[0])
    largest = [max(row) for row in shares]
    mean_largest = sum(largest) / len(largest)
    total = re.search(r"TOTAL: (\d+) steps in ([\d.]+)s", text)
    final = re.search(r"final: total=([\d,]+) \(expected ([\d,]+)\) drift=(-?\d+)", text)
    print(f"{path.split('/')[-1]}: K = {slab_count}, {len(rows)} checks, cuts {rows[0][1]} -> {rows[-1][2]}")
    print(f"   largest share: first check {100 * largest[0]:.1f} %, mean {100 * mean_largest:.1f} %, worst "
          f"{100 * max(largest):.1f} % (even = {100 / slab_count:.1f} %); fluid-load efficiency on K cards "
          f"1 / (K * mean largest share) = {100 / (slab_count * mean_largest):.0f} %")
    print("   shares at checks 1, 6, 12, 18, 23: " + " | ".join(
        " ".join(f"{100 * value:.0f}" for value in shares[index]) for index in (0, 5, 11, 17, len(shares) - 1)
        if index < len(shares)))
    if total and final:
        print(f"   {total.group(1)} steps in {total.group(2)} s on two cards; drift {final.group(3)}")
