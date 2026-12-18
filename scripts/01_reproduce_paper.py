"""論文 (Garcia et al. 2026) の結果を、同梱の 6 指標だけで再現する。

やること:
  1. 構造が解かれている 44 件を除く (論文と同じ)
  2. 各指標単独の AUROC をブートストラップで出す (論文 Fig.3b)
  3. 各指標単独の AUROC を研究単位 leave-one-out で出す (論文 Fig.3c)
  4. 6 指標を統合したロジスティック回帰を研究単位 LOO で評価する (論文 Fig.5)
  5. 平均 pLDDT 上位 50% に絞ったときの成功率を出す (論文 Fig.S9)

合わせるべき数値 (論文):
  ESMFold pLDDT 単独   0.72 ± 0.05 (ブートストラップ)
  AlphaFold3 pLDDT     0.60 ± 0.06 (最下位)
  LogReg 統合          0.72 ± 0.14 (研究単位 LOO)
  上位 50% の成功率     39% -> 57%
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"
OUT = ROOT / "results/2026-12-16_reproduce-paper"   # 既定 (fuwa 時代)

# 値が大きいほど成功しやすい指標は +1、小さいほど成功しやすい指標は -1。
# MPNN score は「低いほど良い」、PAE も「低いほど良い」と論文が明記している。
METRICS = {
    "AlphaFold2 pLDDT 3 recycles": +1,
    "AlphaFold2 pLDDT 25 recycles": +1,
    "ESMFold pLDDT": +1,
    "MPNN Score": -1,
    "AlphaFold2 PAE": -1,
    "AlphaFold3 pLDDT": +1,
}
SEED = 0
N_BOOT = 1000


def bootstrap_auroc(y, score, n=N_BOOT, seed=SEED):
    """全データを復元抽出して AUROC の平均と標準偏差を出す (論文 Methods 4.6)。"""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], score[idx]))
    return float(np.mean(vals)), float(np.std(vals))


def loo_by_article(df, fit_predict):
    """研究単位 leave-one-out。論文 1 本を丸ごと held-out test にする。

    fit_predict(train_df, test_df) -> test_df の行ごとのスコア
    返り値: 論文ごとの AUROC を入れた DataFrame
    """
    rows = []
    for art in sorted(df["article"].unique()):
        te = df[df["article"] == art]
        tr = df[df["article"] != art]
        if te["y"].nunique() < 2:
            rows.append({"article": art, "n": len(te), "auroc": np.nan})
            continue
        s = fit_predict(tr, te)
        rows.append({
            "article": art,
            "n": len(te),
            "n_success": int(te["y"].sum()),
            "auroc": roc_auc_score(te["y"], s),
            "auprc": average_precision_score(te["y"], s),
        })
    return pd.DataFrame(rows)


def summarize(per_article):
    """論文の報告形式 (単純平均 ± SD) と、件数で重み付けた平均の両方を返す。"""
    d = per_article.dropna(subset=["auroc"])
    return {
        "mean": float(d["auroc"].mean()),
        "sd": float(d["auroc"].std(ddof=1)),
        "weighted_mean": float(np.average(d["auroc"], weights=d["n"])),
        "n_articles": int(len(d)),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="書き出し先 (リポジトリ相対)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    print(f"読み込み: {df.shape[0]} 行")

    # 構造が解かれている 44 件を除く (AlphaFold の評価を歪めないため)
    df = df[~df["pdb"]].reset_index(drop=True)
    df["y"] = df["Experimental Success"].astype(int)
    print(f"pdb==True の 44 件を除外 -> {df.shape[0]} 行"
          f" (成功 {df['y'].sum()} / {len(df)} = {df['y'].mean():.1%})")

    assert df[list(METRICS)].notna().all().all(), "6 指標に欠損がある"

    report = {
        "n_rows": int(len(df)),
        "n_success": int(df["y"].sum()),
        "success_rate": float(df["y"].mean()),
    }

    # --- 2 & 3. 指標単独 -------------------------------------------------
    single = []
    for col, sign in METRICS.items():
        s = sign * df[col].to_numpy(float)
        bm, bs = bootstrap_auroc(df["y"].to_numpy(), s)
        per = loo_by_article(df, lambda tr, te, c=col, g=sign: g * te[c].to_numpy(float))
        summ = summarize(per)
        single.append({
            "metric": col,
            "boot_auroc": bm, "boot_sd": bs,
            "loo_auroc": summ["mean"], "loo_sd": summ["sd"],
            "loo_weighted": summ["weighted_mean"],
        })
    single = pd.DataFrame(single).sort_values("boot_auroc", ascending=False)
    report["single_metrics"] = single.to_dict("records")

    print("\n--- 指標単独 ---")
    print(single.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- 4. 6 指標を統合したロジスティック回帰 ---------------------------
    cols = list(METRICS)

    def fit_lr(tr, te):
        sc = StandardScaler().fit(tr[cols])
        lr = LogisticRegression(max_iter=5000).fit(sc.transform(tr[cols]), tr["y"])
        return lr.predict_proba(sc.transform(te[cols]))[:, 1]

    per_lr = loo_by_article(df, fit_lr)
    summ_lr = summarize(per_lr)
    report["logreg_all_metrics"] = summ_lr
    report["logreg_per_article"] = per_lr.to_dict("records")

    print("\n--- 6 指標統合 LogReg (研究単位 LOO) ---")
    print(per_lr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n単純平均 {summ_lr['mean']:.3f} ± {summ_lr['sd']:.3f}"
          f" / 件数重み付け {summ_lr['weighted_mean']:.3f}")

    # 係数 (全件で学習したモデル。論文 Fig.5b に対応)
    sc = StandardScaler().fit(df[cols])
    lr_all = LogisticRegression(max_iter=5000).fit(sc.transform(df[cols]), df["y"])
    coefs = dict(zip(cols, map(float, lr_all.coef_[0])))
    report["logreg_coefficients"] = coefs
    print("\n--- 係数 (標準化後、全件で学習) ---")
    for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:32s} {v:+.3f}")

    # --- 5. 上位 50% に絞ったときの成功率 --------------------------------
    # 論文の「39% -> 57%」は、AF2 と ESMFold の "両方で" 上位 50% に入る設計を
    # 残す読み方 (積集合) のときに一致する。平均値で絞る読み方では 53.3% にしか
    # ならない。AF2 は既定プロトコル (3 recycles) を使う。
    base = float(df["y"].mean())
    af2, af2_25, esm = ("AlphaFold2 pLDDT 3 recycles",
                        "AlphaFold2 pLDDT 25 recycles", "ESMFold pLDDT")
    hi = lambda c: df[c] >= df[c].quantile(0.5)
    filt = {}
    for name, mask in [
        ("AF2 (3 recycles) 単独", hi(af2)),
        ("AF2 (25 recycles) 単独", hi(af2_25)),
        ("ESMFold 単独", hi(esm)),
        ("2 指標の平均で上位 50%", ((df[af2_25] + df[esm]) / 2)
            >= ((df[af2_25] + df[esm]) / 2).quantile(0.5)),
        ("AF2(3) と ESMFold の両方 <- 論文", hi(af2) & hi(esm)),
    ]:
        sub = df[mask]
        filt[name] = {"n": int(len(sub)), "success_rate": float(sub["y"].mean())}
    report["top50_success_rate"] = {"baseline": base, **filt}

    print(f"\n--- 上位 50% に絞ったときの成功率 (元は {base:.1%}) ---")
    for k, v in filt.items():
        print(f"  {k:34s} n={v['n']:3d}  {v['success_rate']:.1%}")

    # --- 指標どうしの相関 (論文 Fig.4: 0.45〜0.83) ------------------------
    corr = df[cols].corr(method="spearman").abs()
    iu = np.triu_indices(len(cols), 1)
    off = corr.values[iu]
    # AF2 の 3 / 25 recycles は同じ指標の設定違いなので論文は別扱いしている
    pair = float(corr.loc[af2, af2_25])
    rest = [v for v in off if abs(v - pair) > 1e-12]
    report["spearman"] = {
        "all_min": float(off.min()), "all_max": float(off.max()),
        "af2_3_vs_25": pair,
        "excl_recycle_pair_min": float(min(rest)),
        "excl_recycle_pair_max": float(max(rest)),
    }
    print(f"\n--- 指標どうしの |Spearman| ---")
    print(f"  AF2 3 vs 25 recycles を除く: {min(rest):.2f} 〜 {max(rest):.2f}"
          f"  (論文: 0.45〜0.83)")
    print(f"  AF2 3 vs 25 recycles:       {pair:.2f}  (論文: 0.94)")

    (OUT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    single.to_csv(OUT / "single_metrics.csv", index=False)
    per_lr.to_csv(OUT / "logreg_per_article.csv", index=False)
    print(f"\n書き出し: {OUT}")


if __name__ == "__main__":
    main()
