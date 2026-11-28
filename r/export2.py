"""Round 2's pooled daily losses as csv for r/check2.R.
    python r/export2.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from round2_eval import CANDIDATES, CHECKS, DROP, NOT_DAILY, R1, losses, pooled  # noqa: E402

OUT = ROOT / "results" / "round2" / "r"
OUT.mkdir(parents=True, exist_ok=True)
daily = [m for m in R1 + CANDIDATES + ["all models"] if m not in NOT_DAILY]
L = losses(daily + CHECKS)
Ld = L[~((L["product"] == DROP[0]) & (L.area == DROP[1]))]
for tag, x in [("locked", L), ("drop", Ld)]:
    for loss in ("mse", "crps"):
        pooled(x, loss).to_csv(OUT / f"pooled_{loss}_{tag}.csv")
Lt = losses(["yesterday", "LEAR", "TabPFN"])
Lt = Lt[~((Lt["product"] == DROP[0]) & (Lt.area == DROP[1]))]
for loss in ("mse", "crps"):
    pooled(Lt, loss).to_csv(OUT / f"tabpfn_{loss}.csv")
print("written to", OUT)
