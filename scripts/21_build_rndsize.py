"""二次構造の群と「同じ残基数」を無作為に選んで平均する対照を作る。

12-24 の測定で、群の成績 (ループ 0.774 > らせん 0.718 > ストランド 0.727) が
群の大きさ (らせん 43 > ストランド 26 > ループ 22) と逆の順になった。
大きさで説明が付くなら、らせん群がいちばん良いはずで、そうなっていない。

ただし「残基数が同じでも種類で違う」と言うには、同じ残基数を無作為に選んだ
ときの成績が要る。そこで設計ごとに、その設計の群の残基数とちょうど同じ本数を
無作為に選んで平均する。per-design で本数が完全に一致するので、
残基数の効果を丸ごと打ち消せる。

  python3 scripts/21_build_rndsize.py --match L --seed 0
  -> data/features/esmc_rndL0_s0det/
"""
import argparse, json, sys, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ss_assign import assign_pdb

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = 2560


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", choices=["H", "E", "L"], required=True,
                    help="この群と同じ残基数を無作為に選ぶ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--struct-tag", default="s0det")
    ap.add_argument("--esmc", default="esmc_6b")
    ap.add_argument("--base", default="tomita3201_s0det")
    args = ap.parse_args()

    ESM = ROOT / "data/features" / args.esmc
    BASE = np.load(ROOT / f"data/features/{args.base}/mean.npy")
    n = len(BASE)
    REF = BASE[:, 1:1 + D].astype(np.float64)
    offs = np.load(ESM / "offsets.npy")
    per = np.load(ESM / "per_residue.npy", mmap_mode="r")
    PDB = sorted((ROOT / f"data/structures/esmfold2_{args.struct_tag}").glob("*.pdb"))
    assert len(PDB) == n

    rng = np.random.default_rng(args.seed)
    G = np.zeros((n, D), np.float32)
    NK = np.zeros(n, np.int32)
    filled = []

    for i, pdb in enumerate(PDB):
        E = np.asarray(per[offs[i]:offs[i + 1]], np.float64)
        L = len(E)
        ss = assign_pdb(pdb)
        assert len(ss) == L
        k = int((ss == args.match).sum())
        NK[i] = k
        if k == 0:
            G[i] = E.mean(0)            # 本家と同じく、空は全残基平均で埋める
            filled.append(i)
        else:
            G[i] = E[rng.choice(L, k, replace=False)].mean(0)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    out = f"esmc_rnd{args.match}{args.seed}_{args.struct_tag}"
    OUT = ROOT / "data/features" / out
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", G)
    (OUT / "spec.json").write_text(json.dumps({
        "split": f"二次構造の {args.match} 群と同じ残基数を無作為に選んで平均 (対照)",
        "match": args.match, "seed": args.seed,
        "n_residue_median": int(np.median(NK)),
        "n_empty_filled_with_whole_mean": len(filled),
        "order": ["esmc6b_mean(2560)"], "total": D,
        "base": args.base, "struct_tag": args.struct_tag,
    }, ensure_ascii=False, indent=1), encoding="utf8")

    g = G.astype(np.float64)
    cos = ((g / np.linalg.norm(g, axis=1, keepdims=True)) *
           (REF / np.linalg.norm(REF, axis=1, keepdims=True))).sum(1)
    print(f"{G.shape} -> data/features/{out}/mean.npy")
    print(f"  残基数 中央値 {int(np.median(NK))} (最小 {NK.min()} 最大 {NK.max()})  空 {len(filled)} 本")
    print(f"  全体平均との余弦 中央値 {np.median(cos):.4f}")


if __name__ == "__main__":
    main()
