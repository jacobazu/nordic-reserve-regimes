"""The backtest in pieces, for github (.github/workflows/backtest.yml). Every model, no look-ahead.
    python src/backtest.py names N OF     the series of piece N
    python src/backtest.py r1 N OF        round 1 models on them, to results/all_nla_r1
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import explore  # noqa: E402
from round2 import name  # noqa: E402


def main():
    what, n, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    part = [s for i, s in enumerate(explore.SERIES) if i % of == n]
    if what == "names":
        return print(" ".join(name(*s) for s in part))
    (explore.ROOT / "results" / "all_nla_r1").mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        pool.map(explore.run, [(p, a, "all_nla_r1", []) for p, a in part], chunksize=1)


if __name__ == "__main__":
    main()
