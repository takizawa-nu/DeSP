"""pLDDT の分位点で残基を群に分け、群ごとに ESM C を平均する。

18_build_masked.py は信頼度の順位の**中央**で 2 群に割った。結果は
−0.002 で、床 (約 0.04) の内側だった。ただし切る場所はこの 1 点しか
測っていないので、「10 % まで絞れば違ったかもしれない」が残っている。
ここを埋める。

18 との違いは 2 つある。

  1. 切る場所が中央ではなく、上下の裾 (既定 10 %)
  2. **群を 1 本ずつ別のディレクトリに出す。** 16_eval_target.py は
     --features をカンマ区切りで受けるので、評価側で好きに組める。
     群単独 (2,560 次元) で測れるようにするのが狙いで、これなら
     段階 A (ESM C 残基平均単独 = 0.793) と真正面から比べられる。

連結して 1 本にすると、上がらなかったときに「情報が無いのか、
次元が多すぎたのか、XGBoost が落ちただけなのか」を切り分けられない。
群単独なら、その群に信号があるかだけを見られる。

切り方は 2 通り。

  --mode pct    上位 frac / 下位 frac / 残り の 3 群。群の大きさは L に比例する
  --mode count  下位 count 残基 / 残り の 2 群。群の大きさは L によらない

count を用意したのは、配列長の**分散の 81.5 % が研究間**だからである
(Dou_2018 は全部 111〜112 残基、Huang_2016 は全部 192〜193)。pct だと
群の大きさ、つまり平均の雑音の水準そのものが「どの論文か」を弱く
伝えてしまう。count ならそこが揃う。差が出れば、それが長さの筋が
効いていた証拠になる。

出力はどれも ESM C だけの (614, 2560)。構造ブロックは混ぜない。
連結して測りたいときは評価側で struct641_s0det を足す。

使い方:
  python3 scripts/19_build_quantile.py --mode pct --frac 0.10 --verify
  python3 scripts/19_build_quantile.py --mode count --count 10 --verify
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = 2560                                   # ESM C の次元


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pct", "count"])
    ap.add_argument("--frac", type=float, default=0.10,
                    help="--mode pct のときの裾の割合。既定 0.10")
    ap.add_argument("--count", type=int, default=10,
                    help="--mode count のときの下位の残基数。既定 10")
    ap.add_argument("--struct-tag", default="s0det")
    ap.add_argument("--esmc", default="esmc_6b")
    ap.add_argument("--base", default="tomita3201_s0det")
    ap.add_argument("--prefix", default=None,
                    help="既定は esmc_p<frac*100>/esmc_n<count>")
    ap.add_argument("--verify", action="store_true",
                    help="群の件数重み付き平均が基準の ESM C 平均に戻るか確かめる")
    args = ap.parse_args()

    EF2 = ROOT / f"data/features/esmfold2_{args.struct_tag}"
    ESM = ROOT / "data/features" / args.esmc
    BASE = np.load(ROOT / f"data/features/{args.base}/mean.npy")
    n = len(BASE)
    assert BASE.shape == (n, 3201), BASE.shape
    REF = BASE[:, 1:1 + D].astype(np.float64)          # 基準の ESM C 残基平均

    offs = np.load(ESM / "offsets.npy")
    per = np.load(ESM / "per_residue.npy", mmap_mode="r")
    assert len(offs) == n + 1

    if args.mode == "pct":
        names = ["lo", "mid", "hi"]
        prefix = args.prefix or f"esmc_p{int(round(args.frac * 100))}"
        assert 0.0 < args.frac < 0.5, args.frac
    else:
        names = ["lo", "rest"]
        prefix = args.prefix or f"esmc_n{args.count}"
        assert args.count >= 1, args.count

    G = {k: np.zeros((n, D), np.float32) for k in names}
    NK = {k: np.zeros(n, np.int32) for k in names}
    lens = np.zeros(n, np.int32)

    for i in range(n):
        E = np.asarray(per[offs[i]:offs[i + 1]], np.float64)      # (L, 2560)
        L = len(E)
        lens[i] = L
        with np.load(EF2 / f"{i:04d}.npz") as z:
            c = z["plddt_ca"].astype(np.float64)                  # 大きいほど自信あり
        assert len(c) == L, f"{i:04d}: 信頼度 {len(c)} 本 vs L={L}"

        order = np.argsort(c, kind="stable")        # 自信の低い順
        if args.mode == "pct":
            k = max(1, int(round(L * args.frac)))
            assert 2 * k < L, f"{i:04d}: L={L} に対して裾 {k} が大きすぎる"
            idx = {"lo": order[:k], "mid": order[k:L - k], "hi": order[L - k:]}
        else:
            k = min(args.count, L - 1)              # 残りを空にしない
            idx = {"lo": order[:k], "rest": order[k:]}

        for key in names:
            sel = idx[key]
            assert len(sel) >= 1, f"{i:04d}: {key} が空"
            G[key][i] = E[sel].mean(0)
            NK[key][i] = len(sel)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    tot = sum(NK[k] for k in names)
    assert (tot == lens).all(), "群の残基数の合計が L に合わない"

    if args.verify:
        w = sum(NK[k][:, None] * G[k].astype(np.float64) for k in names) / lens[:, None]
        d = np.abs(w - REF).max()
        print(f"\n照合: 群の件数重み付き平均 vs 基準の ESM C 平均  最大差 {d:.3e}")
        assert d < 1e-3, "基準の平均に戻らない。並びか読み込みが違う"

    spec_split = (f"pLDDT の順位で下位 {args.frac:.0%} / 中央 / 上位 {args.frac:.0%} の 3 群"
                  if args.mode == "pct"
                  else f"pLDDT の順位で下位 {args.count} 残基 / 残り の 2 群")
    for key in names:
        out = f"{prefix}{key}_{args.struct_tag}"
        OUT = ROOT / "data/features" / out
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "mean.npy", G[key])
        (OUT / "spec.json").write_text(json.dumps({
            "mask": "plddt",
            "split": spec_split,
            "group": key,
            "order": ["esmc6b_mean(2560)"],
            "total": D,
            "base": args.base,
            "struct_tag": args.struct_tag,
            "note": "ESM C だけ。構造ブロックは含まない (評価側で struct641 を足す)",
        }, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"{G[key].shape} -> data/features/{out}/mean.npy")

    # 診断
    print(f"\n診断 [{args.mode} {args.frac if args.mode == 'pct' else args.count}]")
    print(f"  配列長  中央値 {int(np.median(lens))} "
          f"(最小 {lens.min()} / 最大 {lens.max()})")
    for key in names:
        k = NK[key]
        print(f"  {key:4s} の残基数  中央値 {int(np.median(k))} "
              f"(最小 {k.min()} / 最大 {k.max()})")

    nref = np.linalg.norm(REF, axis=1)
    for key in names:
        a = G[key].astype(np.float64)
        cos = (a * REF).sum(1) / (np.linalg.norm(a, axis=1) * nref)
        rel = np.linalg.norm(a - REF, axis=1) / nref
        print(f"  {key:4s} と全体平均  余弦 中央値 {np.median(cos):.4f} / "
              f"‖差‖/‖全体‖ 中央値 {np.median(rel):.4f}")

    if args.mode == "pct":
        a, b = G["lo"].astype(np.float64), G["hi"].astype(np.float64)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        rel = np.linalg.norm(a - b, axis=1) / nref
        print(f"  低 と 高  余弦 中央値 {np.median(cos):.4f} / "
              f"‖差‖/‖全体‖ 中央値 {np.median(rel):.4f}")


if __name__ == "__main__":
    main()
