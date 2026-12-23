#!/usr/bin/env python3
"""手元のモデルの点数と PLM_Sol の確率を「混ぜて」測る。

なぜ連結ではなく混合を試すのか:
  3,201 次元に PLM_Sol の確率 1 列を足しても何も動かなかった
  (soluble 0.611 -> 0.610、success 0.802 -> 0.804)。
  ところが研究ごとに見ると、PLM_Sol 単独のほうが手元のモデルより
  大きく勝っている研究がある (soluble の Koepnick_2019 で 0.772 対 0.514、
  Koga_2012 で 0.763 対 0.520)。
  3,201 列のなかに 1 列混ぜても学習器が拾えないだけで、情報そのものは
  あるのかもしれない。そこで、学習器に拾わせるのをやめて、
  出来上がった 2 つの点数を研究の中で順位に直してから足す。

重みは先に決める:
  w = 0.5 (half-and-half) を本命とする。
  w を振った曲線も出すが、これは診断であって成績ではない。
  結果を見てから w を選べば、段階 C と同じ選択バイアスが入る。

使い方:
  python3 flow/scripts/plmsol_blend.py \
      --scores flow/results/2026-12-23_plmsol/250_base_sol_scores/scores.csv \
      --plmsol data/features/plmsol_s0det/mean.npy \
      --out flow/results/2026-12-23_plmsol/blend_sol_3201.json
"""
import argparse
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"


def auroc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), float)
    sr = s[o]
    i = 0
    while i < len(sr):                     # 同値は平均順位
        j = i
        while j + 1 < len(sr) and sr[j + 1] == sr[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def to_rank01(v):
    """研究の中で順位に直して 0〜1 に収める。点数の尺度を揃えるため。"""
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.full(len(v), 0.5)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), float)
    sv = v[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r / (len(v) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True,
                    help="16_eval_target.py --save-scores が出した scores.csv")
    ap.add_argument("--plmsol", default="data/features/plmsol_s0det/mean.npy")
    ap.add_argument("--column", default="logit_avg",
                    help="scores.csv のどの列を使うか")
    ap.add_argument("--weight", type=float, default=0.5,
                    help="PLM_Sol 側の重み。本命は 0.5")
    ap.add_argument("--min-pos", type=int, default=5,
                    help="少数側がこの件数以上ある研究だけを別に集計する")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # PLM_Sol の確率を Name で引けるようにする
    rows = list(csv.DictReader(open(CSV)))
    prob = np.load(ROOT / args.plmsol).ravel()
    by_name = {r["Name"].strip(): prob[i] for i, r in enumerate(rows)}

    recs = list(csv.DictReader(open(args.scores)))
    arts = sorted({r["article"] for r in recs})
    ws = [round(w, 2) for w in np.arange(0.0, 1.01, 0.1)]

    per, curve = [], {w: [] for w in ws}
    for a in arts:
        sub = [r for r in recs if r["article"] == a]
        y = np.array([int(r["y"]) for r in sub])
        if len(set(y.tolist())) < 2:
            continue
        own = to_rank01([float(r[args.column]) for r in sub])
        ext = to_rank01([by_name[r["Name"].strip()] for r in sub])
        row = {"article": a, "n": len(sub), "n_pos": int(y.sum()),
               "n_min": int(min(y.sum(), len(y) - y.sum())),
               "own": auroc(y, own), "plmsol": auroc(y, ext),
               "blend": auroc(y, (1 - args.weight) * own + args.weight * ext)}
        per.append(row)
        for w in ws:
            curve[w].append(auroc(y, (1 - w) * own + w * ext))

    def mean(k):
        return float(np.mean([r[k] for r in per]))

    big = [r for r in per if r["n_min"] >= args.min_pos]
    print(f"{'研究':16s} {'n':>4s} {'少数側':>5s} {'手元':>7s} {'PLM_Sol':>8s} "
          f"{'混ぜた':>7s} {'差':>7s}")
    for r in per:
        mark = " " if r["n_min"] >= args.min_pos else "*"
        print(f"{r['article']:16s} {r['n']:4d} {r['n_min']:4d}{mark} "
              f"{r['own']:7.3f} {r['plmsol']:8.3f} {r['blend']:7.3f} "
              f"{r['blend']-r['own']:+7.3f}")
    print(f"\n* = 少数側が {args.min_pos} 件未満")
    print(f"\n重み w = {args.weight} (先に決めた値)")
    print(f"  手元だけ      {mean('own'):.3f}")
    print(f"  PLM_Sol だけ  {mean('plmsol'):.3f}")
    print(f"  混ぜた        {mean('blend'):.3f}   "
          f"差 {mean('blend')-mean('own'):+.3f}")
    imp = sum(1 for r in big if r["blend"] > r["own"])
    print(f"  少数側 {args.min_pos} 件以上の研究 {len(big)} 本のうち改善 {imp}/{len(big)}")

    print("\n--- 重みを振った曲線 (これは診断であって成績ではない) ---")
    print(f"{'w':>5s} {'研究平均':>8s}")
    for w in ws:
        print(f"{w:5.1f} {np.mean(curve[w]):8.3f}")
    print("  曲線の最大を成績として報告してはいけない。"
          "結果を見てから w を選ぶと選択バイアスが入る。")

    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(
            {"scores": args.scores, "column": args.column,
             "weight": args.weight, "per_article": per,
             "mean_own": mean("own"), "mean_plmsol": mean("plmsol"),
             "mean_blend": mean("blend"),
             "n_improved_big": imp, "n_big": len(big),
             "curve": {str(w): float(np.mean(curve[w])) for w in ws}},
            ensure_ascii=False, indent=1), encoding="utf8")
        print(f"\n書き出し: {o}")


if __name__ == "__main__":
    main()
