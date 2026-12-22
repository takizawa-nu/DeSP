#!/usr/bin/env python3
"""先行研究 (Garcia 2026 自身の回帰モデル) とうちの 3,201 次元を同じ土俵で比べる。

Garcia 論文 §4.6 と Figure 5 は、6 つの信頼度指標をロジスティック回帰で束ねて
実験成功を予測し、研究単位 leave-one-out (各論文を held-out) で評価している。
報告値は ROC AUC 0.72 +/- 0.14。この台本はそれを手元で再構成し、うちの 3,201
次元と研究ごとに対応づけて差を測る。

依存は csv と numpy だけ。sklearn も pandas も要らないので、
ログインノードの素の python3 でそのまま走る。

    python3 flow/scripts/compare_prior.py

ロジスティック回帰は sklearn ではなく numpy の素朴な勾配降下で、
L2 は sklearn の C=1.0 に相当する強さにしてある。論文の 0.72 +/- 0.14 を
再現できていることで、実装が十分であることを確かめている。
"""

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"
EF2 = ROOT / "data/features/esmfold2_s0det"
OURS = ROOT / "flow/results/2026-12-18_flow-baseline/03_tomita3201_s0det/per_article.csv"

# 論文が束ねた 6 指標。CSV の列名そのまま。
METRICS = [
    "AlphaFold2 pLDDT 3 recycles",
    "AlphaFold2 pLDDT 25 recycles",
    "ESMFold pLDDT",
    "MPNN Score",
    "AlphaFold2 PAE",
    "AlphaFold3 pLDDT",
]
# 小さいほど良い指標。単独の AUROC を測るときは符号を反転する。
LOWER_IS_BETTER = {"MPNN Score", "AlphaFold2 PAE"}


def auroc(score, label):
    """label は bool の配列。片側しかなければ nan を返す。"""
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n1 = int(label.sum())
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (rank[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_logreg(X, y, l2=1.0, iters=4000, lr=0.1):
    """標準化済みの X に対する素朴なロジスティック回帰。切片は罰則なし。"""
    Z = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / len(y)
        g[:-1] += l2 * w[:-1] / len(y)
        w -= lr * g
    return w


def loo_by_article(X, y, article, l2=1.0):
    """研究単位 leave-one-out。held-out 研究ごとの AUROC を返す。"""
    out = {}
    for art in sorted(set(article)):
        te = article == art
        tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        w = fit_logreg((X[tr] - mu) / sd, y[tr].astype(float), l2=l2)
        Z = np.hstack([(X[te] - mu) / sd, np.ones((int(te.sum()), 1))])
        out[art] = auroc(Z @ w, y[te])
    return out


def t_two_sided(t, df):
    """自由度 df の t 分布の両側 p。正則化不完全ベータを数値積分で。"""
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    n = 200000
    s = sum(((i + 0.5) * x / n) ** (a - 1) * (1 - (i + 0.5) * x / n) ** (b - 1)
            for i in range(n)) * x / n
    return s / (math.gamma(a) * math.gamma(b) / math.gamma(a + b))


def sign_test(d):
    """引き分けを除いた符号検定の両側 p。"""
    pos = int((d > 0).sum())
    neg = int((d < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = max(pos, neg)
    p = 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, p)


def summary(name, vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    return f"{name:<34} 平均 {v.mean():.3f} / SD {v.std(ddof=1):.3f}"


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf8")))
    article = np.array([r["article"] for r in rows])
    y = np.array([r["Experimental Success"] == "TRUE" for r in rows])
    arts = sorted(set(article))
    print(f"設計 {len(rows)} 本 / 研究 {len(arts)} 本 / 陽性 {int(y.sum())} 本\n")

    # --- 1. 単独指標 (研究ごとに測って平均。学習しないので LOO は要らない) ---
    print("== 単独指標 ==")
    X6 = np.array([[float(r[m]) for m in METRICS] for r in rows])
    for j, m in enumerate(METRICS):
        s = X6[:, j] * (-1 if m in LOWER_IS_BETTER else 1)
        print(summary(m, [auroc(s[article == a], y[article == a]) for a in arts]))

    # うちの ESMFold2 の pLDDT 単独。新しい折り畳みモデルのぶんを切り分けるため。
    pl = np.array([float(np.mean(np.load(EF2 / f"{i:04d}.npz")["plddt_ca"]))
                   for i in range(len(rows))])
    print(summary("ESMFold2 pLDDT (CA 平均) ※うち",
                  [auroc(pl[article == a], y[article == a]) for a in arts]))

    # --- 2. 論文の回帰モデル ---
    print("\n== 論文 §4.6 / Figure 5 の回帰 (研究単位 LOO) ==")
    base = loo_by_article(X6, y, article)
    print(summary("6 指標ロジスティック回帰 (再構成)", list(base.values())))
    print("  論文の報告値: 0.72 +/- 0.14")

    # CSV に入っている論文自身の LOO 予測。44 本は空欄 (pdb あり) なので除く。
    has = np.array([r["Predicted Probability"].strip() != "" for r in rows])
    pp = np.array([float(r["Predicted Probability"]) if h else np.nan
                   for r, h in zip(rows, has)])
    print(summary("Predicted Probability 列 (論文の予測)",
                  [auroc(pp[(article == a) & has], y[(article == a) & has])
                   for a in arts]))
    print(f"  ({int(has.sum())} 本に予測値あり。空欄 {int((~has).sum())} 本は除いた)")

    # --- 3. うちの 3,201 次元との対応のある比較 ---
    if not OURS.exists():
        print(f"\n{OURS.relative_to(ROOT)} が無いので比較は飛ばす")
        return
    ours = {r["article"]: float(r["auroc_logit_avg"])
            for r in csv.DictReader(open(OURS, encoding="utf8"))}
    print("\n== 対応のある比較 ==")
    print(f"{'研究':<16}{'件数':>5}{'論文6指標':>10}{'うち3201':>10}{'差':>9}")
    d = []
    for a in arts:
        diff = ours[a] - base[a]
        d.append(diff)
        print(f"{a:<16}{int((article == a).sum()):>5}"
              f"{base[a]:>10.3f}{ours[a]:>10.3f}{diff:>+9.3f}")
    d = np.array(d)
    print()
    print(summary("論文 6 指標", list(base.values())))
    print(summary("うち 3,201 次元", [ours[a] for a in arts]))
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = d.mean() / se
    print(f"\n差: 平均 {d.mean():+.3f} / SD {d.std(ddof=1):.3f} / SE {se:.3f}")
    print(f"  対応のある t 検定: t = {t:.2f} (自由度 {len(d) - 1})、"
          f"両側 p = {t_two_sided(t, len(d) - 1):.4f}")
    print(f"  符号検定: {int((d > 0).sum())} 勝 {int((d < 0).sum())} 敗 "
          f"{int((d == 0).sum())} 分、両側 p = {sign_test(d):.4f}")


if __name__ == "__main__":
    main()
