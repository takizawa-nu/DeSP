"""組み立て済みの 3,201 次元から、ブロックを選んで切り出す。

ブロック単独の性能を測るための道具。再導出ではなく**既存の行列をそのまま切る**ので、
切り出した列は照合済みの `tomita3201_<tag>/mean.npy` とビット単位で同じである。

3,201 次元の並び (冨田さんの hstack 順)

  plddt         [   0:   1]    1
  esmc6b        [   1:2561] 2560
  mpnn_enc      [2561:2689]  128
  mpnn_dec      [2689:2817]  128
  ef2_single    [2817:3201]  384

別名

  struct641 = plddt + mpnn_enc + mpnn_dec + ef2_single   (構造由来。ESM C 以外)
  seq2560   = esmc6b                                     (配列由来)

使い方
------
  ./.venv/bin/python -I scripts/14_slice_blocks.py \
      --src tomita3201_s0det --blocks struct641 --out struct641_s0det
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent

BLOCKS = [("plddt", 1), ("esmc6b", 2560), ("mpnn_enc", 128),
          ("mpnn_dec", 128), ("ef2_single", 384)]
ALIAS = {
    "struct641": ["plddt", "mpnn_enc", "mpnn_dec", "ef2_single"],
    "seq2560": ["esmc6b"],
}


def spans():
    out, i = {}, 0
    for nm, d in BLOCKS:
        out[nm] = (i, i + d)
        i += d
    assert i == 3201, i
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="tomita3201_s0det",
                    help="data/features/<ここ>/mean.npy を読む")
    ap.add_argument("--blocks", required=True,
                    help="カンマ区切り。ブロック名か別名 "
                         f"({'/'.join(n for n, _ in BLOCKS)} / {'/'.join(ALIAS)})")
    ap.add_argument("--out", required=True, help="data/features/<ここ> に書く")
    args = ap.parse_args()

    want = []
    for p in args.blocks.split(","):
        p = p.strip()
        want.extend(ALIAS.get(p, [p]))
    sp = spans()
    bad = [b for b in want if b not in sp]
    assert not bad, f"知らないブロック: {bad}"
    assert len(set(want)) == len(want), f"ブロックが重複している: {want}"
    # 元の並び順を保つ
    want = [nm for nm, _ in BLOCKS if nm in want]

    SRC = ROOT / "data/features" / args.src / "mean.npy"
    X = np.load(SRC)
    assert X.shape[1] == 3201, f"{SRC} が {X.shape}。3,201 次元のはず"

    cols = np.concatenate([np.arange(*sp[nm]) for nm in want])
    Y = X[:, cols].copy()
    print(f"{args.src} {X.shape} -> {want} {Y.shape}")

    # 切っただけであることの確認
    assert np.array_equal(Y, X[:, cols]), "切り出しが一致しない"

    OUT = ROOT / "data/features" / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", Y)
    (OUT / "spec.json").write_text(json.dumps({
        "source": f"data/features/{args.src}/mean.npy",
        "blocks": [{"name": nm, "dims": sp[nm][1] - sp[nm][0],
                    "src_span": list(sp[nm])} for nm in want],
        "total": int(Y.shape[1]),
        "note": "再導出ではなく既存の行列を列で切っただけ。元とビット単位で同じ。",
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"-> {OUT / 'mean.npy'}")
    for nm in want:
        a, b = sp[nm]
        print(f"  {nm:12s} ({b - a:4d}) ノルム中央値 "
              f"{np.median(np.linalg.norm(X[:, a:b], axis=1)):10.4f}")


if __name__ == "__main__":
    main()
