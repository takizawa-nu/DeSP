"""二次構造の種類 (H / E / L) で残基を 3 群に分け、群ごとに ESM-C を平均する。

12-23 の分位点の測定で、AUROC を決めているのは「どの残基を選ぶか」ではなく
「何残基を平均するか」だと分かった (10 残基で約 0.69、79 残基で 0.790)。
そこでこの案では群を小さくしすぎないことを優先し、残基数の中央値が
H 43 / E 26 / L 22 になる 3 分割にした。どれも雑音が効く 10 残基の域より大きい。

19_build_quantile.py と同じく、群は 1 本ずつ別ディレクトリに ESM-C だけ (614, 2560)
で出す。段階 A (全残基平均 = 0.793) と次元数まで同じ土俵で比べられるようにするため。

空の群の扱い: 全ヘリックスの設計には E 群が無く (89 本)、全ストランドの設計には
H 群が無い (51 本)。空の群はその設計の ESM-C 全残基平均で埋める。零ベクトルにすると
その 89 本が同一の無意味な点になり、群単独の比較が成り立たないため。埋めた本数は
spec.json に残す。

おまけで組成 (H / E / L の割合 3 次元) も出す。これ自体が予測に効くかの対照になる。
"""
import argparse, json, sys, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ss_assign import assign_pdb

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = 2560
CLASSES = ("H", "E", "L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--struct-tag", default="s0det")
    ap.add_argument("--esmc", default="esmc_6b")
    ap.add_argument("--base", default="tomita3201_s0det")
    ap.add_argument("--verify", action="store_true",
                    help="3 群とも空でない設計で、件数重み付き平均が基準の ESM-C 平均に戻るか確かめる")
    args = ap.parse_args()

    ESM = ROOT / "data/features" / args.esmc
    BASE = np.load(ROOT / f"data/features/{args.base}/mean.npy")
    n = len(BASE)
    assert BASE.shape == (n, 3201), BASE.shape
    REF = BASE[:, 1:1 + D].astype(np.float64)          # 基準の ESM-C 残基平均

    offs = np.load(ESM / "offsets.npy")
    per = np.load(ESM / "per_residue.npy", mmap_mode="r")
    assert len(offs) == n + 1

    PDB = sorted((ROOT / f"data/structures/esmfold2_{args.struct_tag}").glob("*.pdb"))
    assert len(PDB) == n, f"PDB {len(PDB)} 本 vs 設計 {n} 本"

    G = {k: np.zeros((n, D), np.float32) for k in CLASSES}
    NK = {k: np.zeros(n, np.int32) for k in CLASSES}
    filled = {k: [] for k in CLASSES}
    lens = np.zeros(n, np.int32)
    ss_all = []

    for i, pdb in enumerate(PDB):
        E = np.asarray(per[offs[i]:offs[i + 1]], np.float64)      # (L, 2560)
        L = len(E)
        lens[i] = L
        ss = assign_pdb(pdb)
        assert len(ss) == L, f"{i:04d}: 二次構造 {len(ss)} 残基 vs ESM-C L={L}"
        ss_all.append("".join(ss))
        whole = E.mean(0)

        for key in CLASSES:
            sel = np.flatnonzero(ss == key)
            NK[key][i] = len(sel)
            if len(sel) == 0:
                G[key][i] = whole                                 # 空は全残基平均で埋める
                filled[key].append(i)
            else:
                G[key][i] = E[sel].mean(0)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    tot = sum(NK[k] for k in CLASSES)
    assert (tot == lens).all(), "群の残基数の合計が L に合わない"

    if args.verify:
        full = np.ones(n, bool)
        for k in CLASSES:
            full[filled[k]] = False
        w = sum(NK[k][full][:, None] * G[k][full].astype(np.float64) for k in CLASSES)
        w /= lens[full][:, None]
        d = np.abs(w - REF[full]).max()
        print(f"\n照合 ({full.sum()} 本、3 群とも空でないもの): "
              f"件数重み付き平均 vs 基準の ESM-C 平均  最大差 {d:.3e}")
        assert d < 1e-3, "基準の平均に戻らない。並びか読み込みが違う"

    name = {"H": "らせん", "E": "ストランド", "L": "それ以外"}
    for key in CLASSES:
        out = f"esmc_ss{key}_{args.struct_tag}"
        OUT = ROOT / "data/features" / out
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "mean.npy", G[key])
        (OUT / "spec.json").write_text(json.dumps({
            "split": "二次構造の種類 (自前の簡約 DSSP) で H / E / L の 3 群",
            "group": key,
            "group_ja": name[key],
            "n_residue_median": int(np.median(NK[key])),
            "n_empty_filled_with_whole_mean": len(filled[key]),
            "order": ["esmc6b_mean(2560)"],
            "total": D,
            "base": args.base,
            "struct_tag": args.struct_tag,
            "note": "ESM-C だけ。構造ブロックは含まない (評価側で struct641 を足す)",
        }, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"{G[key].shape} -> data/features/{out}/mean.npy")

    # 組成 (3 次元)
    FR = (np.stack([NK[k] for k in CLASSES], 1) / lens[:, None]).astype(np.float32)
    OUT = ROOT / "data/features" / f"ssfrac_{args.struct_tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", FR)
    (OUT / "spec.json").write_text(json.dumps({
        "split": "二次構造の組成だけ (ESM-C を含まない対照)",
        "order": ["frac_H", "frac_E", "frac_L"],
        "total": 3,
        "struct_tag": args.struct_tag,
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{FR.shape} -> data/features/ssfrac_{args.struct_tag}/mean.npy")

    (ROOT / f"data/features/esmc_ssH_{args.struct_tag}/ss_strings.txt").write_text(
        "\n".join(ss_all), encoding="utf8")

    # 診断
    print("\n診断")
    print(f"  配列長  中央値 {int(np.median(lens))} (最小 {lens.min()} 最大 {lens.max()})")
    for key in CLASSES:
        k_ = NK[key]
        print(f"  {key} ({name[key]:6s})  残基数 中央値 {int(np.median(k_)):3d} "
              f"(最小 {k_.min():3d} 最大 {k_.max():3d})  割合 {FR[:, CLASSES.index(key)].mean():.3f}  "
              f"空 {len(filled[key]):3d} 本")
    whole_mean = REF / np.linalg.norm(REF, axis=1, keepdims=True)
    for key in CLASSES:
        g = G[key].astype(np.float64)
        gn = g / np.linalg.norm(g, axis=1, keepdims=True)
        cos = (gn * whole_mean).sum(1)
        rel = np.linalg.norm(g - REF, axis=1) / np.linalg.norm(REF, axis=1)
        print(f"  {key} vs 全体平均  余弦 中央値 {np.median(cos):.4f}  "
              f"|差|/|全体| 中央値 {np.median(rel):.4f}")
    for a, b in (("H", "E"), ("H", "L"), ("E", "L")):
        ga, gb = G[a].astype(np.float64), G[b].astype(np.float64)
        both = np.ones(len(ga), bool)
        both[filled[a]] = False; both[filled[b]] = False
        ga, gb = ga[both], gb[both]
        cos = ((ga / np.linalg.norm(ga, axis=1, keepdims=True)) *
               (gb / np.linalg.norm(gb, axis=1, keepdims=True))).sum(1)
        rel = np.linalg.norm(ga - gb, axis=1) / np.linalg.norm(REF[both], axis=1)
        print(f"  {a} と {b} ({both.sum()} 本)  余弦 中央値 {np.median(cos):.4f}  "
              f"|差|/|全体| 中央値 {np.median(rel):.4f}")


if __name__ == "__main__":
    main()
