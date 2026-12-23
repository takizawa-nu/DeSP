"""ブロックごとに「どの研究から来た設計か」をどれだけ当てられるかを測る。

12-23 の切り出し (`flow/results/2026-12-23_structparts/`) で、`mpnn_enc` の 128 次元が
`success` でも `soluble` でも害の側にいると分かった。仮説は「`mpnn_enc` は配列を
条件づけずに構造だけから作られる表現なので、研究単位 LOO では **どの fold か** を
ほぼ名指ししてしまい、研究をまたぐと効かなくなる」。これを確かめる。

**大事な注意**: どのブロックも、研究をある程度は名指しする。1 つの論文の設計は
同じ fold を共有しているので、構造由来の量が研究と相関するのは当たり前である。
だから「`mpnn_enc` は研究を当てられる」だけでは説明にならない。**害の無いブロックより
強く当てられる**ことが要る。そこで `mpnn_dec` (同じ 128 次元、害が無い) との対比を
主役に置く。次元数が揃っているので、次元数の効果を打ち消せる。

3 通りで測る
------------

1. **分散分解 (eta^2)** — 各次元を標準化したうえで、全分散のうち研究間にある割合を
   次元ごとに出して平均する。学習器も乱数も要らない。`Sequence Length` を使わないと
   決めたときと同じ物差し (あのときは 81.5 %)。
   **雑音だけのブロックでも (k-1)/(n-1) = 10/613 = 0.016 は出る**ので、そこと比べる。

2. **研究 ID を当てる probe** — 11 クラスの多クラス分類を層化 5 分割で。
   研究単位 LOO は使えない (伏せた研究のラベルは学習側に無い)。
   最頻クラス (Koepnick_2019 の 172/614 = 0.280) を基準線にする。

3. **ESM C との重なり** — ESM C 2,560 次元からそのブロックを線形に当てられるか
   (半分で当てはめ、半分で測る R^2)。足しても何も増えないのが「すでに入っているから」
   なのかを見る。pair 表現のときと同じ診断。

使い方
------
  singularity exec "$SIF" "$PY" -I scripts/23_study_probe.py --out <書き出し先>
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

BLOCKS = [
    ("plddt", "blk_plddt_s0det", 1),
    ("mpnn_enc", "blk_enc_s0det", 128),
    ("mpnn_dec", "blk_dec_s0det", 128),
    ("ef2_single", "blk_single_s0det", 384),
    ("esmc6b", "esmc_6b", 2560),
]


def load(tag, want):
    X = np.load(ROOT / "data/features" / tag / "mean.npy").astype(np.float64)
    assert X.shape == (614, want), f"{tag}: {X.shape}, {want} 次元のはず"
    return X


def eta2(X, g):
    """各次元の『全分散のうち研究間にある割合』を出して平均する。"""
    Z = StandardScaler().fit_transform(X)
    grand = Z.mean(axis=0)
    ss_tot = ((Z - grand) ** 2).sum(axis=0)
    ss_bet = np.zeros(Z.shape[1])
    for lab in np.unique(g):
        m = g == lab
        ss_bet += m.sum() * (Z[m].mean(axis=0) - grand) ** 2
    frac = ss_bet / np.maximum(ss_tot, 1e-12)
    return dict(mean=float(frac.mean()), median=float(np.median(frac)),
                p90=float(np.percentile(frac, 90)), max=float(frac.max()))


def probe(X, g, seed=0):
    """研究 ID を当てる。層化 5 分割。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.empty(len(g), dtype=object)
    for tr, te in skf.split(X, g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=5000)
        clf.fit(sc.transform(X[tr]), g[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    return dict(acc=float(accuracy_score(g, pred)),
                macro_f1=float(f1_score(g, pred, average="macro")))


def overlap_r2(src, dst, seed=0):
    """src から dst を線形に当てられるか。半分で当てはめ、半分で測る。

    2,560 次元を 307 件で当てはめるので、罰則が弱いと当てはめすぎて測れない
    (alpha=1 だと plddt 1 次元で R^2 が -575 になった)。alpha は当てはめ側だけの
    交差確認で選ぶ。
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(src))
    a, b = idx[: len(src) // 2], idx[len(src) // 2:]
    sx, sy = StandardScaler().fit(src[a]), StandardScaler().fit(dst[a])
    r = RidgeCV(alphas=np.logspace(0, 6, 25)).fit(sx.transform(src[a]),
                                                  sy.transform(dst[a]))
    Y = sy.transform(dst[b])
    # 出力が 1 次元だと predict が (n,) を返す。(n,1) の Y と引き算すると
    # (n,n) に拡張されて別物になるので、形を揃える (plddt で R^2 が -467 になった)。
    P = r.predict(sx.transform(src[b])).reshape(Y.shape)
    ss_res = ((Y - P) ** 2).sum(axis=0)
    ss_tot = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    per = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return dict(r2_pooled=float(1.0 - ss_res.sum() / ss_tot.sum()),
                r2_median=float(np.median(per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="書き出し先 (リポジトリ相対)")
    ap.add_argument("--seeds", type=int, default=3, help="probe の分割を何通り試すか")
    args = ap.parse_args()

    df = pd.read_csv(CSV)
    assert len(df) == 614, len(df)
    g = df["article"].astype(str).str.strip().to_numpy()
    labs, cnt = np.unique(g, return_counts=True)
    major = float(cnt.max() / cnt.sum())
    print(f"研究 {len(labs)} 本、最頻 {labs[cnt.argmax()]} {cnt.max()}/{cnt.sum()} "
          f"= {major:.3f} が probe の基準線")
    print(f"雑音だけのブロックでも出る eta^2 = (k-1)/(n-1) = "
          f"{(len(labs)-1)/(len(g)-1):.4f}\n")

    E = load("esmc_6b", 2560)
    out = {"n": 614, "n_articles": int(len(labs)), "majority": major,
           "eta2_noise_floor": (len(labs) - 1) / (len(g) - 1), "blocks": {}}

    print(f"{'ブロック':12s} {'次元':>5s} | {'eta^2 平均':>9s} {'中央':>7s} {'90%':>7s} | "
          f"{'ID 正解率':>9s} {'macro F1':>9s} | {'ESM C から R^2':>13s}")
    print("-" * 92)
    for name, tag, dim in BLOCKS:
        X = load(tag, dim)
        e = eta2(X, g)
        accs, f1s = [], []
        for s in range(args.seeds):
            p = probe(X, g, seed=s)
            accs.append(p["acc"]); f1s.append(p["macro_f1"])
        r2 = None if name == "esmc6b" else overlap_r2(E, X)
        rec = dict(dim=dim, eta2=e,
                   probe_acc_mean=float(np.mean(accs)),
                   probe_acc_sd=float(np.std(accs)),
                   probe_macro_f1_mean=float(np.mean(f1s)),
                   overlap_from_esmc=r2)
        out["blocks"][name] = rec
        r2s = "—" if r2 is None else f"{r2['r2_pooled']:13.3f}"
        print(f"{name:12s} {dim:>5d} | {e['mean']:9.3f} {e['median']:7.3f} "
              f"{e['p90']:7.3f} | {np.mean(accs):9.3f} {np.mean(f1s):9.3f} | {r2s}")

    if args.out:
        d = ROOT / args.out
        d.mkdir(parents=True, exist_ok=True)
        (d / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                      encoding="utf8")
        print(f"\n-> {d/'probe.json'}")


if __name__ == "__main__":
    main()
