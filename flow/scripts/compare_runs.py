"""2 つの評価結果を研究単位で並べ、床 (約 0.039) と判定基準 (2) を当てる。

  python3 flow/scripts/compare_runs.py <基準の out> <比べる out> [--min-pos 5]

判定基準は測る前に決めてある:
  (1) 平均の差が床 (研究間 SD 0.13 / sqrt(11) = 約 0.039) を超えること
  (2) 少数側が 5 件以上ある研究の過半で改善していること

少数側が小さい研究 1 本で平均が動く罠に 4 回かかっているので、
--min-pos で絞った集計も必ず併記する。
"""
import argparse, csv, json, pathlib
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("other")
ap.add_argument("--min-pos", type=int, default=5)
a = ap.parse_args()


def load(d):
    d = pathlib.Path(d)
    rows = {r["article"]: r for r in csv.DictReader(open(d / "per_article.csv"))}
    m = json.load(open(d / "metrics.json"))
    return rows, m


rb, mb = load(a.base)
ro, mo = load(a.other)
arts = [k for k in rb if k in ro]

print(f"基準   {a.base}  ({mb['n_dims']} 次元, {mb['features']})")
print(f"比べる {a.other}  ({mo['n_dims']} 次元, {mo['features']})\n")

print(f"{'研究':16s} {'n':>4s} {'少数側':>5s}  {'基準':>6s} {'比べる':>6s} {'差':>7s}")
rec = []
for k in sorted(arts, key=lambda x: -int(rb[x]["n"])):
    r = rb[k]
    # 古い結果は n_success、新しい結果は n_pos で同じものを指す
    n = int(r["n"])
    npos = int(r["n_pos"] if "n_pos" in r else r["n_success"])
    minor = min(npos, n - npos)
    x, y = float(rb[k]["auroc_logit_avg"]), float(ro[k]["auroc_logit_avg"])
    mark = " " if minor >= a.min_pos else "*"
    print(f"{k:16s} {n:4d} {minor:5d}{mark} {x:6.3f} {y:6.3f} {y-x:+7.3f}")
    rec.append((k, n, minor, x, y))

rec = np.array([(n, m_, x, y) for _, n, m_, x, y in rec], float)
n_, minor_, x_, y_ = rec.T
print(f"\n* = 少数側が {a.min_pos} 件未満 (1 本で平均が動くので別扱い)")


def line(tag, sel):
    if sel.sum() == 0:
        print(f"  {tag}: 該当なし"); return
    dx, dy = x_[sel], y_[sel]
    d = dy - dx
    print(f"  {tag:28s} 研究 {int(sel.sum()):2d} 本  "
          f"平均 {dx.mean():.3f} -> {dy.mean():.3f} ({d.mean():+.3f})  "
          f"差の中央値 {np.median(d):+.3f}  改善 {int((d>0).sum())}/{int(sel.sum())}")


print("\n判定")
line("全 11 研究", np.ones(len(n_), bool))
line(f"少数側 {a.min_pos} 件以上だけ", minor_ >= a.min_pos)
w = (n_ * (y_ - x_)).sum() / n_.sum()
print(f"  {'件数重み付けの差':28s} {w:+.3f}")
d_all = (y_ - x_).mean()
print(f"\n  (1) 床 0.039:  差 {d_all:+.3f} -> "
      f"{'超えた' if abs(d_all) > 0.039 else '超えない'}")
sel = minor_ >= a.min_pos
imp = int(((y_ - x_)[sel] > 0).sum())
print(f"  (2) 過半で改善: {imp}/{int(sel.sum())} -> "
      f"{'通る' if imp * 2 > sel.sum() else '通らない'}")
