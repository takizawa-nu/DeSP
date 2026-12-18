"""種を振って作り直した構造由来の特徴量を突き合わせる。

比べるもの:
  (a) Flow 対 fuwa     機械差。ただし **fuwa の種は不明** (04 に種の制御が無かったため、
      torch の既定の種 = プロセスごとに無作為) なので、8 本の対応は付かない。
      よって **並べ替えてから** (順序に依らない形で) 比べる。
      見るのは pTM の水準・1 位 2 位の差・採用サンプルの一致である。
  (b) Flow 種 0 対 Flow 種 0 (2 回目)   同じ種での再現性の下限
  (c) Flow 種 0 対 Flow 種 1            種差
  (d) Flow fp8 対 bf16                  数値形式の差

641 次元のうち 384 + 1 (ef2_conf_single_mean と pLDDT) は esmfold2_<タグ>/、
残り 256 (mpnn_enc/dec_mean) は mpnn_ef2_<タグ>/ から読む。

使い方:
  python scripts/flow/compare_seeds.py --ref /home/a958995/work/compare/fuwa_ref.json \
      --arms f10_s0a f10_s0b f10_s1 f10_bf16
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def load_arm(tag, n):
    """1 条件ぶんを読む。戻り値は index -> 辞書。"""
    ef2 = ROOT / f"data/features/esmfold2_{tag}"
    mpn = ROOT / f"data/features/mpnn_ef2_{tag}"
    out = {}
    for i in range(n):
        f = ef2 / f"{i:04d}.npz"
        if not f.exists():
            continue
        a = np.load(f)
        d = dict(ptm=a["ptm"].astype(np.float64), best=int(a["best"]),
                 length=int(a["length"]),
                 plddt=float(a["plddt_ca"].astype(np.float64).mean()),
                 single=a["single"].astype(np.float64).mean(axis=0))
        g = mpn / f"{i:04d}.npz"
        if g.exists():
            b = np.load(g)
            d["enc"] = b["enc"].astype(np.float64).mean(axis=0)
            d["dec"] = b["dec"].astype(np.float64).mean(axis=0)
        out[i] = d
    return out


def rel(u, v):
    """相対差 (2 乗平均平方根の比)。"""
    return float(np.linalg.norm(u - v) / np.linalg.norm(u))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=20,
                    help="1 本ずつの表を出す上限。超えたら要約だけ")
    args = ap.parse_args()

    arms = {t: load_arm(t, args.n) for t in args.arms}
    for t, d in arms.items():
        print(f"{t}: {len(d)} 本")
    ref = json.load(open(args.ref)) if args.ref else {}

    base = args.arms[0]
    idx = sorted(arms[base])

    # ---- 条件ごとの要約 ----
    print("\n=== 条件ごとの要約 (本数ぶんの中位数) ===")
    print(f"{'条件':<12}{'本数':>5}{'pTM平均':>10}{'採用pTM':>10}{'1位2位差':>11}"
          f"{'1-2差<0.002':>12}{'pLDDT':>9}")
    for t, d in arms.items():
        g = [float(np.sort(v["ptm"])[-1] - np.sort(v["ptm"])[-2]) for v in d.values()]
        print(f"{t:<12}{len(d):>5}"
              f"{np.median([v['ptm'].mean() for v in d.values()]):>10.6f}"
              f"{np.median([v['ptm'][v['best']] for v in d.values()]):>10.6f}"
              f"{np.median(g):>11.6f}"
              f"{str(sum(x < 0.002 for x in g)) + '/' + str(len(g)):>12}"
              f"{np.median([v['plddt'] for v in d.values()]):>9.4f}")

    # ---- 1 本ずつ ----
    if len(idx) > args.max_rows:
        print(f"\n(1 本ずつの表は {len(idx)} 本なので省略。--max-rows で出せる)")
        idx_show = []
    else:
        idx_show = idx
    if idx_show:
        print(f"\n=== 1 本ずつ (基準 {base}) ===")
    hdr = f"{'i':>3} {'名前':<14}{'L':>5} {'pTM 平均':>9} {'採用pTM':>8} {'1位2位差':>9} {'採用':>4}"
    if ref:
        hdr += f" | {'fuwa pTM平均':>12} {'fuwa採用pTM':>11} {'fuwa 1-2差':>10} {'採用':>4} {'並替最大差':>10}"
    if idx_show:
        print(hdr)
    for i in idx_show:
        a = arms[base][i]
        p = np.sort(a["ptm"])[::-1]
        name = ref.get(f"{i:04d}", {}).get("name", "")
        line = (f"{i:3d} {name:<14}{a['length']:>5} "
                f"{a['ptm'].mean():9.6f} {a['ptm'][a['best']]:8.6f} "
                f"{p[0]-p[1]:9.6f} {a['best']:4d}")
        if f"{i:04d}" in ref:
            r = np.array(ref[f"{i:04d}"]["ptm"])
            rs = np.sort(r)[::-1]
            line += (f" | {r.mean():12.6f} {r.max():11.6f} {rs[0]-rs[1]:10.6f} "
                     f"{ref[f'{i:04d}']['best']:4d} "
                     f"{np.abs(p-rs).max():10.6f}")
        print(line)

    # ---- 条件どうし ----
    print("\n=== 条件どうしの差 (10 本の中位数 / 最大) ===")
    print(f"{'比較':<26}{'pTM平均の差':>12}{'並替最大差':>11}{'採用一致':>9}"
          f"{'pLDDT差':>10}{'single384':>11}{'enc128':>10}{'dec128':>10}")
    pairs = [(args.arms[0], t) for t in args.arms[1:]]
    for x, y in pairs:
        dm, ds, bm, dp, dsg, de, dd = [], [], 0, [], [], [], []
        common = sorted(set(arms[x]) & set(arms[y]))
        for i in common:
            a, b = arms[x][i], arms[y][i]
            dm.append(abs(a["ptm"].mean() - b["ptm"].mean()))
            ds.append(np.abs(np.sort(a["ptm"]) - np.sort(b["ptm"])).max())
            bm += int(a["best"] == b["best"])
            dp.append(abs(a["plddt"] - b["plddt"]))
            dsg.append(rel(a["single"], b["single"]))
            if "enc" in a and "enc" in b:
                de.append(rel(a["enc"], b["enc"]))
                dd.append(rel(a["dec"], b["dec"]))
        f = lambda v: f"{np.median(v):.2e}" if v else "-"
        print(f"{x} 対 {y:<12}{f(dm):>12}{f(ds):>11}{str(bm)+'/'+str(len(common)):>9}"
              f"{f(dp):>10}{f(dsg):>11}{f(de):>10}{f(dd):>10}")

    if ref:
        print(f"\n=== {base} 対 fuwa (種が違うので順序は比べない) ===")
        dm, ds, bm, dp = [], [], 0, []
        for i in idx:
            k = f"{i:04d}"
            if k not in ref:
                continue
            a, r = arms[base][i], np.array(ref[k]["ptm"])
            dm.append(abs(a["ptm"].mean() - r.mean()))
            ds.append(np.abs(np.sort(a["ptm"]) - np.sort(r)).max())
            bm += int(a["best"] == ref[k]["best"])
            dp.append(abs(a["plddt"] - ref[k]["plddt"]))
        print(f"  pTM 平均の差   中位数 {np.median(dm):.2e}  最大 {np.max(dm):.2e}")
        print(f"  並べ替え最大差 中位数 {np.median(ds):.2e}  最大 {np.max(ds):.2e}")
        print(f"  pLDDT 平均の差 中位数 {np.median(dp):.2e}  最大 {np.max(dp):.2e}")
        print(f"  採用サンプルの一致 {bm}/{len(dm)} 本 "
              f"(無作為なら期待値 {len(dm)/8:.2f} 本)")


if __name__ == "__main__":
    main()
