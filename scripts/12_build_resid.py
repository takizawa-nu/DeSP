"""残基ごとの表現から、平均以外の集約も入れた特徴量を組み立てる。

冨田さんの 3,201 次元は、5 つのブロックをすべて**残基方向に平均**している。
平均は「どこが弱いか」を消す。デノボ設計が失敗する原因はたいてい局所的な
弱点 (詰まりの悪いループ、ほつれた末端) なので、平均で消える情報の方が
特徴量の絞り方の工夫より大きいのではないか、というのがここの仮説である。

ブロック (括弧内は 1 残基あたりの次元数)

  plddt        (  1)  ESMFold2 の pLDDT (CA, 0〜1)
  esmc6b       (2560)  チューニング前 ESM C 6B 最終層
  mpnn_enc     ( 128)  ProteinMPNN エンコーダー最終層ノード
  mpnn_dec     ( 128)  ProteinMPNN デコーダー最終層隠れ状態
  ef2_single   ( 384)  ESMFold2 信頼度ヘッド single_states
                -----
                3,201  1 つの集約につきこの幅

集約 (いずれも残基方向。(L, d) → (d,))

  mean    平均。冨田さんの 3,201 次元と同じもの
  sd      標準偏差 (ddof=0)。ばらつき
  min     最小。いちばん弱い残基
  max     最大
  q10     下位 10% 分位点。min より頑健な「弱いところ」
  q90     上位 10% 分位点
  wmean   pLDDT で重み付けした平均。信頼できる残基を重く見る
  term    両末端 10 残基の平均 − 中央部の平均。末端のほつれ
  w5min   長さ 5 の窓で平均を取ってからの最小。連続した弱い区間

出力は --aggs に並べた順に 3,201 次元ずつ連結する。先頭が mean なら
最初の 3,201 次元は data/features/tomita3201<_tag>/mean.npy と完全一致する
(--verify で確かめられる)。

出力: data/features/resid_<out-tag>/mean.npy  (614, 3201 * 集約の数)

使い方
------
  ./.venv/bin/python -I scripts/12_build_resid.py \
      --struct-tag s0det --aggs mean,sd,q10,q90 --out-tag s0det_m4 --verify
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

# 冨田さんの hstack と同じ順序。1 残基あたりの次元数を添える。
BLOCKS = [("plddt", 1), ("esmc6b", 2560), ("mpnn_enc", 128),
          ("mpnn_dec", 128), ("ef2_single", 384)]
WIDTH = sum(d for _, d in BLOCKS)          # 3201

AGGS = ["mean", "sd", "min", "max", "q10", "q90", "wmean", "term", "w5min"]
TERM_N = 10                                 # term で末端とみなす残基数
WIN = 5                                     # w5min の窓幅


def aggregate(A, agg, w):
    """A は (L, d) の float32。w は (L,) の重み (pLDDT)。返り値は (d,)。"""
    L = A.shape[0]
    if agg == "mean":
        return A.mean(axis=0)
    if agg == "sd":
        return A.std(axis=0)
    if agg == "min":
        return A.min(axis=0)
    if agg == "max":
        return A.max(axis=0)
    if agg == "q10":
        return np.percentile(A, 10, axis=0)
    if agg == "q90":
        return np.percentile(A, 90, axis=0)
    if agg == "wmean":
        s = w.sum()
        # 重みが全部 0 になることは pLDDT では起きないが、念のため平均に落とす
        return A.mean(axis=0) if s <= 0 else (w[:, None] * A).sum(axis=0) / s
    if agg == "term":
        # 末端を取れないほど短い鎖では 0 (差が無い) とする
        if L < 2 * TERM_N + 1:
            return np.zeros(A.shape[1], np.float32)
        ends = (A[:TERM_N].mean(axis=0) + A[-TERM_N:].mean(axis=0)) / 2
        return ends - A[TERM_N:-TERM_N].mean(axis=0)
    if agg == "w5min":
        if L < WIN:
            return A.mean(axis=0)
        # 累積和で長さ WIN の移動平均を作り、その最小を取る
        c = np.cumsum(np.vstack([np.zeros((1, A.shape[1]), np.float64), A]), axis=0)
        mv = (c[WIN:] - c[:-WIN]) / WIN
        return mv.min(axis=0).astype(np.float32)
    raise ValueError(f"知らない集約: {agg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--struct-tag", default="s0det",
                    help="esmfold2<_tag> と mpnn_ef2<_tag> を読む")
    ap.add_argument("--mpnn-tag", default=None,
                    help="mpnn_ef2<_tag> を別のタグから読む。既定は --struct-tag と同じ")
    ap.add_argument("--esmc", default="esmc_6b",
                    help="data/features/<ここ>/per_residue.npy と offsets.npy を読む")
    ap.add_argument("--aggs", default="mean",
                    help=f"カンマ区切り。使えるもの: {','.join(AGGS)}")
    ap.add_argument("--out-tag", required=True,
                    help="data/features/resid_<ここ> に書く")
    ap.add_argument("--plddt-scale", type=float, default=1.0,
                    help="pLDDT ブロックに掛ける。標準化も木の分岐も尺度に依らない")
    ap.add_argument("--split", action="store_true",
                    help="集約ごとに data/features/resid_<out-tag>_<集約>/ にも書き分ける。"
                         "03_eval_features.py の --features にカンマ区切りで渡せる")
    ap.add_argument("--verify", action="store_true",
                    help="先頭が mean のとき、tomita3201<_struct-tag> と一致するか確かめる")
    args = ap.parse_args()

    aggs = [a.strip() for a in args.aggs.split(",") if a.strip()]
    bad = [a for a in aggs if a not in AGGS]
    assert not bad, f"知らない集約: {bad}"
    assert len(set(aggs)) == len(aggs), "集約が重複している"

    t = args.struct_tag.strip()
    m = t if args.mpnn_tag is None else args.mpnn_tag.strip()
    EF2 = ROOT / f"data/features/esmfold2{'_' + t if t else ''}"
    MPN = ROOT / f"data/features/mpnn_ef2{'_' + m if m else ''}"
    ESM = ROOT / "data/features" / args.esmc
    out_tag = args.out_tag.removeprefix("resid_")
    OUT = ROOT / f"data/features/resid_{out_tag}"

    n = len(pd.read_csv(args.csv))
    offs = np.load(ESM / "offsets.npy")
    assert len(offs) == n + 1, f"offsets が {len(offs)} 本。{n + 1} のはず"
    per = np.load(ESM / "per_residue.npy", mmap_mode="r")

    X = np.zeros((n, WIDTH * len(aggs)), np.float32)
    lens = np.zeros(n, np.int32)

    for i in range(n):
        a = np.load(EF2 / f"{i:04d}.npz")
        b = np.load(MPN / f"{i:04d}.npz")
        plddt = a["plddt_ca"].astype(np.float32)           # (L,)
        L = len(plddt)
        lens[i] = L

        mats = {
            "plddt": plddt[:, None],
            "esmc6b": np.asarray(per[offs[i]:offs[i + 1]], np.float32),
            "mpnn_enc": b["enc"].astype(np.float32),
            "mpnn_dec": b["dec"].astype(np.float32),
            "ef2_single": a["single"].astype(np.float32),
        }
        for nm, d in BLOCKS:
            assert mats[nm].shape == (L, d), \
                f"{i:04d} の {nm} が {mats[nm].shape}。({L}, {d}) のはず"

        for j, agg in enumerate(aggs):
            col = j * WIDTH
            for nm, d in BLOCKS:
                X[i, col:col + d] = aggregate(mats[nm], agg, plddt)
                col += d

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    # pLDDT の尺度は集約のあとに掛ける。どの集約も尺度について線形なので結果は
    # 同じだが、06_build_3201.py の「平均してから 100 倍」と丸め方まで揃う。
    if args.plddt_scale != 1.0:
        for j in range(len(aggs)):
            X[:, j * WIDTH] *= args.plddt_scale

    assert not np.isnan(X).any(), "NaN がある"
    assert np.isfinite(X).all(), "inf がある"

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", X)
    (OUT / "spec.json").write_text(json.dumps({
        "aggs": aggs,
        "blocks": [{"name": nm, "dims": d} for nm, d in BLOCKS],
        "width_per_agg": WIDTH,
        "total": int(X.shape[1]),
        "layout": "集約ごとに 3,201 次元。各集約の中は冨田さんの hstack 順",
        "struct_tag": t,
        "mpnn_tag": m,
        "esmc": args.esmc,
        "plddt_scale": args.plddt_scale,
        "term_n": TERM_N,
        "window": WIN,
        "n_residues": int(offs[-1]),
        "length": {"min": int(lens.min()), "median": int(np.median(lens)),
                   "max": int(lens.max())},
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{X.shape} -> {OUT / 'mean.npy'}")
    print(f"  鎖長 最小 {lens.min()} / 中央値 {int(np.median(lens))} / 最大 {lens.max()}")

    for j, agg in enumerate(aggs):
        col = j * WIDTH
        print(f"  [{agg}]")
        for nm, d in BLOCKS:
            blk = X[:, col:col + d]
            print(f"    {nm:12s} ({d:4d}) ノルム中央値 "
                  f"{np.median(np.linalg.norm(blk, axis=1)):10.4f}")
            col += d

    if args.split:
        print()
        for j, agg in enumerate(aggs):
            sub = ROOT / f"data/features/resid_{out_tag}_{agg}"
            sub.mkdir(parents=True, exist_ok=True)
            np.save(sub / "mean.npy", X[:, j * WIDTH:(j + 1) * WIDTH].copy())
            (sub / "spec.json").write_text(json.dumps({
                "aggs": [agg],
                "blocks": [{"name": nm, "dims": d} for nm, d in BLOCKS],
                "total": WIDTH,
                "parent": f"resid_{out_tag}",
                "struct_tag": t, "mpnn_tag": m, "esmc": args.esmc,
                "plddt_scale": args.plddt_scale,
            }, ensure_ascii=False, indent=1), encoding="utf8")
            print(f"  -> {sub.relative_to(ROOT)}/mean.npy  ({WIDTH} 次元)")

    if args.verify and aggs[0] == "mean":
        ref = ROOT / f"data/features/tomita3201{'_' + t if t else ''}/mean.npy"
        if ref.exists():
            R = np.load(ref)
            d = np.abs(X[:, :WIDTH] - R).max()
            print(f"\n  照合: {ref.relative_to(ROOT)} との最大差 {d:.3e}  "
                  f"{'一致' if d == 0 else '不一致'}")
        else:
            print(f"\n  照合先が無い: {ref.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
