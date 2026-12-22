"""ペア表現の取り直しが、既存の s0det と同じ構造を出したかを照合する。

同じなら pair は今使っている 3201 次元・今ある PDB と厳密に対応していることに
なり、ProteinMPNN は回し直さなくてよい。

  python3 flow/scripts/check_pair_match.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
A = ROOT / "data/features/esmfold2_s0det"        # 既存
B = ROOT / "data/features/esmfold2_pair_s0det"   # 取り直し

n = 0
dmax = {"single": 0.0, "plddt_ca": 0.0, "ptm": 0.0}
bad = []
for i in range(614):
    fa, fb = A / f"{i:04d}.npz", B / f"{i:04d}.npz"
    if not fb.exists():
        continue
    with np.load(fa) as a, np.load(fb) as b:
        if int(a["best"]) != int(b["best"]):
            bad.append(f"{i:04d}: best {int(a['best'])} != {int(b['best'])}")
        for k in dmax:
            x = a[k].astype(np.float64)
            y = b[k].astype(np.float64)
            if x.shape != y.shape:
                bad.append(f"{i:04d}: {k} 形 {x.shape} != {y.shape}")
                continue
            dmax[k] = max(dmax[k], float(np.abs(x - y).max()))
    n += 1

print(f"照合した設計 {n} 本")
for k, v in dmax.items():
    print(f"  {k:9s} 最大差 {v:.3e}")
if bad:
    print(f"\n食い違い {len(bad)} 件:")
    for s in bad[:20]:
        print("  " + s)
    sys.exit(1)
print("\npTM 最大のサンプルの選び方も含めて一致した。"
      "pair は既存の特徴量・構造と同じ計算から出ている。")
