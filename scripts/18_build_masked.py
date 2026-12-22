"""信頼度で残基を 2 群に分け、群ごとに ESM C を平均して並べる。

これまでの集約 (12_build_resid.py) は、どれも**チャネルごとに独立**だった。

    np.percentile(A, 10, axis=0)     # A は (L, 2560)

q10 の第 j 列は「チャネル j をチャネル j の中で下位 10% にした値」で、
その値を出している残基はチャネルごとに別の残基である。w5min も同じ。
つまり **「あの 1 本の出来の悪いループ」を 2,560 チャネルそろって指した
特徴量は、まだ一度も作っていない。** 元の仮説 (失敗は局所的な弱点から
来る) が狙っていたのはそちらのはずなので、ここを埋める。

やること: 設計ごとに信頼度の順位で残基を**下半分と上半分**に分け、
それぞれで ESM C を平均して並べる。全体平均 1 本を 2 本に置き換える形。

  出力 (614, 5761) = plddt 1 + esmc_low 2560 + esmc_high 2560
                     + mpnn_enc 128 + mpnn_dec 128 + ef2_single 384

基準の 3,201 次元は「2 本の重みが等しい」という特別な場合なので、
**仮説空間はこれを真に含む。** 下がるとすれば希釈のせいで、情報を
失ったからではない。

分け方は**順位の中央**で、閾値を探さない。設計ごとに決まるので
parameter が一つも無く、段階 C-3 で払った選択バイアスを繰り返さない。
同数に割れるので、タイが多くても群が空にならない。

信頼度の出どころ (--mask)。いずれも **大きいほど自信がある** 向きに揃える。

  plddt  ESMFold2 の pLDDT (CA)。そのまま
  pae    予測整列誤差マップの行平均 (対角を除く) に −1 を掛けたもの
  pde    予測距離誤差マップの行平均 (対角を除く) に −1 を掛けたもの

pae / pde は 04_extract_esmfold2.py --save-pair が保存したものを使う。
論文の AlphaFold2 / AlphaFold3 の pLDDT は**設計ごとのスカラー**なので、
残基を選り分けるマスクには使えない (そちらは --features に 6 列として
足す方で扱う)。

使い方:
  python3 scripts/18_build_masked.py --mask plddt --verify
  python3 scripts/18_build_masked.py --mask pae
  python3 scripts/18_build_masked.py --mask pde
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = 2560                                   # ESM C の次元


def confidence(mask, ef2, pair, i):
    """(L,) の信頼度。大きいほど自信がある向きに揃える。"""
    if mask == "plddt":
        with np.load(ef2 / f"{i:04d}.npz") as z:
            return z["plddt_ca"].astype(np.float64)
    with np.load(pair / f"{i:04d}.npz") as z:
        m = z[mask].astype(np.float64)                 # (L, L) 誤差 (Å)
    L = m.shape[0]
    assert m.shape == (L, L), f"{i:04d}: {m.shape}"
    off = ~np.eye(L, dtype=bool)                       # 対角は 0 なので除く
    row = (m * off).sum(1) / (L - 1)                   # 残基ごとの平均誤差
    return -row                                        # 誤差が小さいほど自信あり


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", required=True, choices=["plddt", "pae", "pde"])
    ap.add_argument("--struct-tag", default="s0det")
    ap.add_argument("--pair-tag", default="pair_s0det")
    ap.add_argument("--esmc", default="esmc_6b")
    ap.add_argument("--base", default="tomita3201_s0det")
    ap.add_argument("--out-tag", default=None, help="既定は maskmean_<mask>_<struct-tag>")
    ap.add_argument("--verify", action="store_true",
                    help="2 群の件数重み付き平均が基準の ESM C 平均に戻るか確かめる")
    args = ap.parse_args()

    EF2 = ROOT / f"data/features/esmfold2_{args.struct_tag}"
    PAIR = ROOT / f"data/features/esmfold2_{args.pair_tag}"
    ESM = ROOT / "data/features" / args.esmc
    BASE = np.load(ROOT / f"data/features/{args.base}/mean.npy")
    n = len(BASE)
    assert BASE.shape == (n, 3201), BASE.shape

    offs = np.load(ESM / "offsets.npy")
    per = np.load(ESM / "per_residue.npy", mmap_mode="r")
    assert len(offs) == n + 1

    lo = np.zeros((n, D), np.float32)
    hi = np.zeros((n, D), np.float32)
    nlo = np.zeros(n, np.int32)
    lens = np.zeros(n, np.int32)

    for i in range(n):
        E = np.asarray(per[offs[i]:offs[i + 1]], np.float64)      # (L, 2560)
        L = len(E)
        lens[i] = L
        c = confidence(args.mask, EF2, PAIR, i)
        assert len(c) == L, f"{i:04d}: 信頼度 {len(c)} 本 vs L={L}"

        # 順位の中央で割る。閾値を探さない。タイがあっても同数に割れる。
        order = np.argsort(c, kind="stable")
        k = L // 2
        lo[i] = E[order[:k]].mean(0)            # 自信の低い側
        hi[i] = E[order[k:]].mean(0)            # 自信の高い側
        nlo[i] = k

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    if args.verify:
        w = (nlo[:, None] * lo.astype(np.float64)
             + (lens - nlo)[:, None] * hi.astype(np.float64)) / lens[:, None]
        d = np.abs(w - BASE[:, 1:1 + D].astype(np.float64)).max()
        print(f"\n照合: 2 群の件数重み付き平均 vs 基準の ESM C 平均  最大差 {d:.3e}")
        assert d < 1e-3, "基準の平均に戻らない。並びか読み込みが違う"

    X = np.hstack([BASE[:, :1], lo, hi, BASE[:, 1 + D:]]).astype(np.float32)
    assert X.shape == (n, 1 + 2 * D + 640), X.shape

    out = args.out_tag or f"maskmean_{args.mask}_{args.struct_tag}"
    OUT = ROOT / "data/features" / out
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", X)
    (OUT / "spec.json").write_text(json.dumps({
        "mask": args.mask,
        "split": "設計ごとに信頼度の順位の中央で 2 群に分ける (閾値は探さない)",
        "order": ["plddt(1)", "esmc6b_low(2560)", "esmc6b_high(2560)",
                  "mpnn_enc(128)", "mpnn_dec(128)", "ef2_single(384)"],
        "total": int(X.shape[1]),
        "base": args.base,
        "struct_tag": args.struct_tag,
        "pair_tag": args.pair_tag if args.mask != "plddt" else None,
        "note": "基準の 3,201 次元は『2 群の重みが等しい』場合として含まれる",
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"\n{X.shape} -> data/features/{out}/mean.npy")

    # 診断: 2 群はどれくらい違うのか
    g = BASE[:, 1:1 + D].astype(np.float64)
    a, b = lo.astype(np.float64), hi.astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(g, axis=1)
    print(f"診断 [{args.mask}]")
    print(f"  2 群の平均どうしの余弦  中央値 {np.median(cos):.4f} "
          f"(最小 {cos.min():.4f} / 最大 {cos.max():.4f})")
    print(f"  ‖低 − 高‖ / ‖全体平均‖  中央値 {np.median(rel):.4f} "
          f"(最小 {rel.min():.4f} / 最大 {rel.max():.4f})")
    print(f"  1 群あたりの残基数  中央値 {int(np.median(nlo))} "
          f"(最小 {nlo.min()} / 最大 {nlo.max()})")


if __name__ == "__main__":
    main()
