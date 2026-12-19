"""段階 C-3 の結果を、ベース 3,201 次元と段階 C-2 の BO 250 次元と突き合わせる。

3 つの数字の意味が違うので、並べて初めて選択バイアスの大きさが見える。

  ベース      3,201 次元をそのまま使う。特徴量選択の探索をしていないので
              選択バイアスはない。
  C-2         11 研究のテスト成績の平均を目的関数にして 200 試行まわし、
              いちばん良かった試行の値を報告したもの。テスト成績を見て
              選んでいるので高く出る。
  C-3         外側 11 fold。パラメータは内側 10 fold だけで決め、
              取り置いたテスト研究には一切触れていない。
              新しい論文に対する実力の推定値はこれ。

使い方
------
  ./.venv/bin/python -I scripts/11_c3_compare.py
  ./.venv/bin/python -I scripts/11_c3_compare.py \
      --base flow/results/2026-12-18_flow-baseline/03_tomita3201_s0det/per_article.csv \
      --c2   flow/results/2026-12-19_stage-c \
      --c3   flow/results/2026-12-19_stage-c3
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / "results/2026-12-16_eval_tomita3201_all614/per_article.csv"
C2 = ROOT / "results/2026-12-17_stage-c-bo250"
C3 = ROOT / "results/2026-12-18_stage-c3-nested"


def summary(c, n):
    return (f"平均 {c.mean():.3f}  SD {c.std(ddof=1):.3f}  "
            f"重み付け {np.average(c, weights=n):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="ベースの per_article.csv (リポジトリ相対)")
    ap.add_argument("--c2", default=None, help="段階 C-2 の出力ディレクトリ (リポジトリ相対)")
    ap.add_argument("--c3", default=None, help="段階 C-3 の出力ディレクトリ (リポジトリ相対)")
    args = ap.parse_args()

    global BASE, C2, C3
    if args.base:
        BASE = ROOT / args.base
    if args.c2:
        C2 = ROOT / args.c2
    if args.c3:
        C3 = ROOT / args.c3

    base = pd.read_csv(BASE)[["article", "n", "auroc_logit_avg"]]
    base = base.rename(columns={"auroc_logit_avg": "base"})
    c2 = pd.read_csv(C2 / "bo250_result.csv")[["article", "auroc_logit_avg"]]
    c2 = c2.rename(columns={"auroc_logit_avg": "c2"})
    c3 = pd.read_csv(C3 / "per_article.csv")
    c3s = c3[["article", "auroc_logit_avg", "inner_best_value"]].rename(
        columns={"auroc_logit_avg": "c3", "inner_best_value": "c3_inner"})

    m = base.merge(c2, on="article").merge(c3s, on="article").sort_values("article")
    m["c3-base"] = m["c3"] - m["base"]
    m["c3-c2"] = m["c3"] - m["c2"]

    print("=" * 78)
    print("研究ごとの AUROC (ロジット平均)")
    print("=" * 78)
    print(m.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print()
    print("=" * 78)
    print("全体")
    print("=" * 78)
    print(f"  ベース 3,201 次元          {summary(m['base'], m['n'])}")
    print(f"  C-2  BO 250 次元 (楽観)    {summary(m['c2'], m['n'])}")
    print(f"  C-3  入れ子 LOO (実力)     {summary(m['c3'], m['n'])}")
    print()
    print(f"  C-3 − ベース  単純平均 {m['c3'].mean() - m['base'].mean():+.3f}  "
          f"重み付け {np.average(m['c3'], weights=m['n']) - np.average(m['base'], weights=m['n']):+.3f}")
    print(f"  C-3 − C-2     単純平均 {m['c3'].mean() - m['c2'].mean():+.3f}  "
          f"これが選択バイアスの大きさ")

    print()
    print("=" * 78)
    print("内側で見えていた成績と、外側の実際の成績の差")
    print("=" * 78)
    print("  内側 10 fold の最良値は、その 10 研究の成績を見ながら選んだ値なので")
    print("  楽観的になる。取り置いたテスト研究の成績と比べると、")
    print("  どれだけ上振れしていたかが fold ごとに分かる。")
    print()
    g = c3[["article", "inner_best_value", "inner_trial0_value", "auroc_logit_avg"]].copy()
    g["差"] = g["auroc_logit_avg"] - g["inner_best_value"]
    g = g.rename(columns={"inner_best_value": "内側最良",
                          "inner_trial0_value": "内側初期点",
                          "auroc_logit_avg": "外側"})
    print(g.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  内側最良の平均 {g['内側最良'].mean():.3f} / "
          f"外側の平均 {g['外側'].mean():.3f} / "
          f"差の平均 {g['差'].mean():+.3f}")

    print()
    print("=" * 78)
    print("fold ごとに内側で選ばれたパラメータ")
    print("=" * 78)
    print("  11 fold で同じ値に落ち着くなら、その規則はデータの偶然ではない。")
    print("  ばらつくなら、C-2 の最良パラメータは 1 回引いた当たりくじにすぎない。")
    print()
    pp = pd.read_csv(C3 / "best_params.csv").sort_values("article")
    print(pp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cols = [c for c in pp.columns if c != "article"]
    sd = pp[cols].std(ddof=1)
    c2p = json.loads((C2 / "best_params.json").read_text(encoding="utf8"))["params"]
    print("\n  パラメータごとの中央値・標準偏差と、C-2 の最良値")
    for c in cols:
        print(f"    {c:20s} 中央値 {pp[c].median():6.3f}  "
              f"SD {sd[c]:5.3f}   C-2 {c2p[c]:6.3f}")

    print()
    print("=" * 78)
    print("250 次元のブロック構成 (fold ごと)")
    print("=" * 78)
    bb = pd.read_csv(C3 / "block_counts.csv").sort_values("article")
    print(bb.to_string(index=False))
    bcols = [c for c in bb.columns if c != "article"]
    print("\n  中央値 " + "  ".join(f"{c} {bb[c].median():.0f}" for c in bcols))

    print()
    print("=" * 78)
    print("11 fold すべてで選ばれた次元")
    print("=" * 78)
    sets = []
    for f in sorted(C3.glob("fold_*.json")):
        sets.append(set(json.loads(f.read_text(encoding="utf8"))["selected_idx"]))
    common = set.intersection(*sets) if sets else set()
    print(f"  共通 {len(common)} 次元 / 各 fold 250 次元")
    z = np.load(C2 / "bo250_selected_idx.npz")
    c2common = set.intersection(*[set(z[k].tolist()) for k in z.files])
    print(f"  (段階 C-2 の 11 fold 共通は {len(c2common)} 次元、冨田さんの報告は 32 次元)")

    m.to_csv(C3 / "compare.csv", index=False)
    print(f"\n-> {C3 / 'compare.csv'}")


if __name__ == "__main__":
    main()
