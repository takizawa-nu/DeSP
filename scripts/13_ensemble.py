"""複数の特徴量セットを、連結ではなく**予測を重ねて**評価する。

614 件に対して次元を足すと LogReg が落ちる、というのが
flow/results/2026-12-21_resid の 11 条件で一貫していた所見である。
2,560 次元のモデル 2 本のロジット平均は、5,120 次元のモデル 1 本より行儀が良い。

学習器と評価は 03_eval_features.py と完全に同じ:
  LogReg  : StandardScaler + LogisticRegression(max_iter=5000)
  XGBoost : XGBClassifier(tree_method='hist', n_jobs=16, random_state=0,
                          eval_metric='logloss')
  群ごとに LogReg と XGBoost のロジットを平均し、さらに群をまたいで平均する。
  評価    : 研究単位 leave-one-out、614 件

ついでに、群どうしのホールドアウト予測の相関も出す。
**相関が高ければ重ねても意味がない**ので、ここを先に見る。

使い方
------
  ./.venv/bin/python -I scripts/13_ensemble.py \
      --groups esmc_6b esmc_6b_ends_cls \
      --out flow/results/2026-12-21_cls/07_ensemble
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", required=True,
                    help="data/features/<name>/mean.npy の <name> を並べる。"
                         "1 群の中で足したいときは カンマ区切り")
    ap.add_argument("--out", required=True, help="書き出し先 (リポジトリ相対)")
    args = ap.parse_args()

    import xgboost as xgb

    df = pd.read_csv(CSV)
    y = df["Experimental Success"].astype(int).to_numpy()
    arts = df["article"].to_numpy()

    Xs = []
    for g in args.groups:
        parts = [np.load(ROOT / "data/features" / p.strip() / "mean.npy")
                 for p in g.split(",")]
        X = np.hstack(parts).astype(np.float64)
        assert len(X) == len(df), f"{g}: {X.shape}"
        Xs.append(X)
        print(f"群 {g:40s} {X.shape[1]:6d} 次元")
    print(f"614 件 (成功 {y.sum()} / 失敗 {(1 - y).sum()})\n")

    n = len(df)
    # 群ごとの、研究単位 LOO のホールドアウトロジット
    gl = np.zeros((len(Xs), n))
    gl_lr = np.zeros((len(Xs), n))
    gl_bx = np.zeros((len(Xs), n))

    for art in sorted(set(arts)):
        te, tr = arts == art, arts != art
        for k, X in enumerate(Xs):
            sc = StandardScaler().fit(X[tr])
            lr = LogisticRegression(max_iter=5000).fit(sc.transform(X[tr]), y[tr])
            bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                                   eval_metric="logloss").fit(X[tr], y[tr])
            a = logit(lr.predict_proba(sc.transform(X[te]))[:, 1])
            b = logit(bx.predict_proba(X[te])[:, 1])
            gl_lr[k, te], gl_bx[k, te] = a, b
            gl[k, te] = (a + b) / 2
        print(f"  {art} 済み", flush=True)

    ens = gl.mean(axis=0)

    def per_article(score):
        rows = []
        for art in sorted(set(arts)):
            te = arts == art
            if y[te].min() == y[te].max():
                rows.append((art, int(te.sum()), np.nan))
                continue
            rows.append((art, int(te.sum()), roc_auc_score(y[te], score[te])))
        return pd.DataFrame(rows, columns=["article", "n", "auroc"])

    def summ(score):
        d = per_article(score).dropna(subset=["auroc"])
        return (d["auroc"].mean(), d["auroc"].std(ddof=1),
                np.average(d["auroc"], weights=d["n"]))

    print("\n--- 群ごとと、重ねたもの (研究単位 LOO) ---")
    print(f"{'':44s}{'単純平均':>9s}{'SD':>8s}{'重み付け':>10s}")
    out_rows = []
    for k, g in enumerate(args.groups):
        m, s, w = summ(gl[k])
        out_rows.append({"name": g, "kind": "群", "mean": m, "sd": s, "weighted": w})
        print(f"{g:44s}{m:9.3f}{s:8.3f}{w:10.3f}")
    m, s, w = summ(ens)
    out_rows.append({"name": "重ねたもの", "kind": "ensemble",
                     "mean": m, "sd": s, "weighted": w})
    print(f"{'重ねたもの (群のロジット平均)':40s}{m:9.3f}{s:8.3f}{w:10.3f}")

    # 学習器だけで重ねた場合も見る
    for nm, arr in [("LogReg だけ重ねる", gl_lr), ("XGBoost だけ重ねる", gl_bx)]:
        m2, s2, w2 = summ(arr.mean(axis=0))
        out_rows.append({"name": nm, "kind": "ensemble",
                         "mean": m2, "sd": s2, "weighted": w2})
        print(f"{nm:42s}{m2:9.3f}{s2:8.3f}{w2:10.3f}")

    print("\n--- 群どうしのホールドアウト予測の相関 ---")
    print("  高ければ、同じものを見ている。重ねても意味がない。")
    cors = {}
    for i in range(len(Xs)):
        for j in range(i + 1, len(Xs)):
            pe = np.corrcoef(gl[i], gl[j])[0, 1]
            sp = pd.Series(gl[i]).corr(pd.Series(gl[j]), method="spearman")
            cors[f"{args.groups[i]} × {args.groups[j]}"] = {
                "pearson": float(pe), "spearman": float(sp)}
            print(f"  {args.groups[i]} × {args.groups[j]}")
            print(f"    ピアソン {pe:+.3f}   スピアマン {sp:+.3f}")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(out / "summary.csv", index=False)
    pa = per_article(ens).rename(columns={"auroc": "auroc_ensemble"})
    for k, g in enumerate(args.groups):
        pa[f"auroc_{g}"] = per_article(gl[k])["auroc"]
    pa.to_csv(out / "per_article.csv", index=False)
    np.savez(out / "logits.npz", groups=np.array(args.groups), logits=gl,
             ensemble=ens, y=y, article=arts)
    (out / "metrics.json").write_text(json.dumps(
        {"groups": args.groups, "n": n, "n_success": int(y.sum()),
         "dims": [int(X.shape[1]) for X in Xs],
         "summary": out_rows, "correlation": cors},
        ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
