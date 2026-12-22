"""ESMFold2 のペア表現 (L, L, 256) を、設計 1 本あたりの固定長に畳む。

04_extract_esmfold2.py --save-pair が書いた npz を読んで、
data/features/<名前>/mean.npy (614, d) を作る。16_eval_target.py は
--features にこのディレクトリ名を並べれば読んでくれるので、評価側の
変更は要らない。

畳み方は **先に決めておく**。残基ごとの集約で 3 回同じ罠にはまったので
(段階 C の gain、sd の Huang_2016、q10)、統計量を探し回る形にはしない。

  ef2pair_mean_<tag>  (256)  i, j 両方向の平均。勝ち続けている mean と同じ畳み方
  ef2pair_band_<tag>  (768)  配列上の距離で 3 帯に分けて帯ごとに平均
                             1<=|i-j|<6 / 6<=|i-j|<12 / |i-j|>=12
                             対角 (|i-j|=0) は残基ごとの量なので外す。
                             そこは single が既に見ている
  ef2pae_sum_<tag>    (8)    PAE / PDE マップの要約。それぞれ
                             全体平均 / 長距離帯 (|i-j|>=12) の平均 / 90 % 点 / 最大

診断も出す: single (384) を pair_mean (256) に線形回帰したときの R^2。
この 2 つは模型の中で線形写像 1 枚ぶんしか離れていないので、**高いはず**
である。高ければ pair_mean は single の焼き直しだという予想が立つ。

使い方:
  python3 scripts/17_build_pair.py --tag pair_s0det
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BANDS = [(1, 6), (6, 12), (12, 10**9)]


def summarize(m, far):
    """(L, L) のマップを 4 個の数にする。"""
    return [float(m.mean()), float(m[far].mean()),
            float(np.percentile(m, 90)), float(m.max())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pair_s0det")
    ap.add_argument("--n", type=int, default=614)
    ap.add_argument("--single-tag", default="s0det",
                    help="診断で比べる既存の single の出力先 (esmfold2_<これ>)")
    args = ap.parse_args()

    src = ROOT / f"data/features/esmfold2_{args.tag}"
    assert src.is_dir(), f"{src} が無い"

    P, B, S, singles = [], [], [], []
    for i in range(args.n):
        f = src / f"{i:04d}.npz"
        assert f.exists(), f"{f} が無い"
        with np.load(f) as z:
            pair = z["pair"].astype(np.float32)        # (L, L, 256)
            L = pair.shape[0]
            assert pair.shape == (L, L, 256), f"{i}: {pair.shape}"
            singles.append(z["single"].astype(np.float32).mean(0))   # (384,)

            P.append(pair.mean(axis=(0, 1)))

            sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
            row = []
            for lo, hi in BANDS:
                sel = (sep >= lo) & (sep < hi)
                assert sel.any(), f"{i}: 帯 [{lo},{hi}) が空 (L={L})"
                row.append(pair[sel].mean(axis=0))
            B.append(np.concatenate(row))

            far = sep >= 12
            S.append(summarize(z["pae"].astype(np.float32), far)
                     + summarize(z["pde"].astype(np.float32), far))

        if (i + 1) % 100 == 0:
            print(f"  {i+1} / {args.n}", flush=True)

    out = {
        f"ef2pair_mean_{args.tag}": (np.array(P, np.float32),
                                     "pair の i, j 両方向の平均 (256)"),
        f"ef2pair_band_{args.tag}": (np.array(B, np.float32),
                                     "pair を配列上の距離 3 帯に分けて帯ごとに平均 "
                                     "(1<=|i-j|<6 / 6<=|i-j|<12 / |i-j|>=12、対角は外す) (768)"),
        f"ef2pae_sum_{args.tag}": (np.array(S, np.float32),
                                   "PAE / PDE それぞれの 全体平均 / 長距離平均 / "
                                   "90% 点 / 最大 (8)"),
    }
    for name, (M, desc) in out.items():
        assert len(M) == args.n, f"{name}: {M.shape}"
        d = ROOT / "data/features" / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "mean.npy", M)
        (d / "spec.json").write_text(json.dumps(
            {"source": f"data/features/esmfold2_{args.tag}",
             "built_by": "scripts/17_build_pair.py",
             "dims": int(M.shape[1]), "desc": desc},
            ensure_ascii=False, indent=1), encoding="utf8")
        print(f"{name}: {M.shape} -> {d.relative_to(ROOT)}/mean.npy")

    # 診断: single (384) は pair_mean (256) の線形関数か。
    # 説明変数 256 + 切片に対し標本 614 なので、全部で当てはめると見かけ上
    # 高く出る。半分で当てはめてもう半分で測る (2 通り) ことで水増しを避ける。
    X = np.array(P, np.float64)
    Y = np.array(singles, np.float64)
    n = len(X)
    if n < 2 * (X.shape[1] + 2):
        print(f"\n診断は飛ばす (標本 {n} 本では説明変数 {X.shape[1]} 本に足りない)")
        return
    rs = np.random.default_rng(0).permutation(n)
    half = [rs[: n // 2], rs[n // 2:]]
    r2s = []
    for tr, te in (half, half[::-1]):
        mx, my = X[tr].mean(0), Y[tr].mean(0)
        A = np.hstack([X[tr] - mx, np.ones((len(tr), 1))])
        coef, *_ = np.linalg.lstsq(A, Y[tr] - my, rcond=None)
        pred = np.hstack([X[te] - mx, np.ones((len(te), 1))]) @ coef + my
        ss_res = ((Y[te] - pred) ** 2).sum(0)
        ss_tot = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
        r2s.append(1 - ss_res / np.maximum(ss_tot, 1e-12))
    r2 = np.mean(r2s, axis=0)
    print(f"\n診断 single(384) ~ pair_mean(256) の R^2 (半分で当てはめ半分で測る): "
          f"中央値 {np.median(r2):.3f} / 平均 {r2.mean():.3f} / "
          f"最小 {r2.min():.3f} / 最大 {r2.max():.3f}")
    print("  高ければ pair_mean は single の焼き直しだという予想が立つ")


if __name__ == "__main__":
    main()
