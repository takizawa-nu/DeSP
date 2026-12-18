"""特徴量ブロックを指定して、研究単位 leave-one-out で評価する。

冨田さんの手続きに合わせる (Notion「特徴量集めと…」§3, §4):
  LogReg  : StandardScaler + LogisticRegression(max_iter=5000)  既定
  XGBoost : XGBClassifier(tree_method='hist', n_jobs=16, random_state=0,
                          eval_metric='logloss') 既定、標準化なし
  結合    : ロジットの平均
  評価    : 11 研究それぞれを held-out test にする。検証セットもハイパーパラメータ
            選択も特徴量選択もしない。単純平均 ± SD と件数で重み付けた平均を出す。

**データ範囲の注意**: 冨田さんはラベルを「成功 269 / 失敗 345」と書いており、
これは 614 件全部である (論文が AlphaFold の評価用に除いた 44 件を除いていない)。
冨田さんの数値と比べるときは --subset all614 を使う。
論文の数値と比べるときは --subset no_pdb (570 件)。

使い方:
  ./.venv/bin/python -I scripts/03_eval_features.py --features paper6 --subset all614
  ./.venv/bin/python -I scripts/03_eval_features.py --features esmc_600m --subset all614
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

PAPER6 = ["AlphaFold2 pLDDT 3 recycles", "AlphaFold2 pLDDT 25 recycles",
          "ESMFold pLDDT", "MPNN Score", "AlphaFold2 PAE", "AlphaFold3 pLDDT"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def build_X(df, spec, keep):
    """spec はカンマ区切り。paper6 か、data/features/<name>/mean.npy の <name>。"""
    blocks, names = [], []
    for part in spec.split(","):
        part = part.strip()
        if part == "paper6":
            blocks.append(df[PAPER6].to_numpy(float))
            names.append(("paper6", 6))
        else:
            m = np.load(ROOT / "data/features" / part / "mean.npy")
            blocks.append(m[keep].astype(np.float64))
            names.append((part, m.shape[1]))
    X = np.hstack(blocks)
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--subset", default="all614", choices=["all614", "no_pdb"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="",
                    help="書き出し先 (リポジトリ相対)。既定は results/2026-12-16_eval_<tag>")
    args = ap.parse_args()

    full = pd.read_csv(CSV)
    keep = np.ones(len(full), bool) if args.subset == "all614" else (~full["pdb"]).to_numpy()
    df = full[keep].reset_index(drop=True)
    y = df["Experimental Success"].astype(int).to_numpy()
    X, blocks = build_X(df, args.features, keep)
    print(f"{args.subset}: {len(df)} 件 (成功 {y.sum()} / 失敗 {(1-y).sum()})")
    print(f"特徴量: {blocks} -> {X.shape[1]} 次元")

    import xgboost as xgb
    rows = []
    for art in sorted(df["article"].unique()):
        te = (df["article"] == art).to_numpy()
        tr = ~te
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=5000).fit(sc.transform(X[tr]), y[tr])
        bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                               eval_metric="logloss").fit(X[tr], y[tr])
        p_lr = lr.predict_proba(sc.transform(X[te]))[:, 1]
        p_bx = bx.predict_proba(X[te])[:, 1]
        p_av = 1 / (1 + np.exp(-(logit(p_lr) + logit(p_bx)) / 2))
        r = {"article": art, "n": int(te.sum()), "n_success": int(y[te].sum())}
        for nm, p in [("logreg", p_lr), ("xgboost", p_bx), ("logit_avg", p_av)]:
            r[f"auroc_{nm}"] = roc_auc_score(y[te], p) if y[te].min() != y[te].max() else np.nan
            r[f"auprc_{nm}"] = average_precision_score(y[te], p) if y[te].min() != y[te].max() else np.nan
        rows.append(r)
    per = pd.DataFrame(rows)

    print("\n--- 研究ごとの AUROC ---")
    print(per[["article", "n", "n_success", "auroc_logreg", "auroc_xgboost",
               "auroc_logit_avg"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    summ = {}
    print("\n--- まとめ (研究単位 LOO) ---")
    print(f"{'学習器':14s} {'単純平均':>8s} {'SD':>7s} {'件数重み付け':>12s}")
    for nm in ["logreg", "xgboost", "logit_avg"]:
        d = per.dropna(subset=[f"auroc_{nm}"])
        m, s = d[f"auroc_{nm}"].mean(), d[f"auroc_{nm}"].std(ddof=1)
        w = np.average(d[f"auroc_{nm}"], weights=d["n"])
        summ[nm] = {"mean": float(m), "sd": float(s), "weighted": float(w)}
        print(f"{nm:14s} {m:8.3f} {s:7.3f} {w:12.3f}")

    tag = args.tag or f"{args.features.replace(',', '+')}_{args.subset}"
    out = ROOT / args.out if args.out else ROOT / "results" / f"2026-12-16_eval_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_article.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "features": args.features, "subset": args.subset,
        "n": len(df), "n_success": int(y.sum()), "n_dims": int(X.shape[1]),
        "blocks": blocks, "summary": summ,
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
