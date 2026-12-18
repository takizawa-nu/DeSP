"""構造由来の 641 次元を 1 つの配列にまとめて書き出す。

列の並びは 06_build_3201.py の 3,201 次元から esmc6b_mean (2,560) を抜いたもの:

  esmfold2_plddt_ca      1
  mpnn_enc_mean        128
  mpnn_dec_mean        128
  ef2_conf_single_mean 384
                     -----
                       641

fuwa 側では esmc6b_mean (614, 2560) の後ろに enc/dec/single を差し込む形で
  X = np.hstack([plddt, esmc, enc, dec, single])
と組み直せば 3,201 次元になる (06_build_3201.py と同じ並び)。

使い方:
  python scripts/flow/export641.py --tags s0det s1det s2det --out results/<日付>_<名前>
"""
import argparse
import gzip
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def build(tag, n):
    ef2 = ROOT / f"data/features/esmfold2_{tag}"
    mpn = ROOT / f"data/features/mpnn_ef2_{tag}"
    plddt = np.zeros((n, 1), np.float32)
    enc = np.zeros((n, 128), np.float32)
    dec = np.zeros((n, 128), np.float32)
    single = np.zeros((n, 384), np.float32)
    missing = []
    for i in range(n):
        f, g = ef2 / f"{i:04d}.npz", mpn / f"{i:04d}.npz"
        if not (f.exists() and g.exists()):
            missing.append(i)
            continue
        a = np.load(f)
        plddt[i, 0] = a["plddt_ca"].astype(np.float32).mean()
        single[i] = a["single"].astype(np.float32).mean(axis=0)
        b = np.load(g)
        enc[i] = b["enc"].astype(np.float32).mean(axis=0)
        dec[i] = b["dec"].astype(np.float32).mean(axis=0)
    if missing:
        raise SystemExit(f"{tag}: {len(missing)} 本ぶんが無い。先頭 {missing[:5]}")
    X = np.hstack([plddt, enc, dec, single])
    assert X.shape == (n, 641), X.shape
    assert not np.isnan(X).any()
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=614)
    ap.add_argument("--csv-gz", action="store_true",
                    help="git で運ぶために gzip した CSV も書く")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    spec = {"order": ["esmfold2_plddt_ca(1)", "mpnn_enc_mean(128)",
                      "mpnn_dec_mean(128)", "ef2_conf_single_mean(384)"],
            "total": 641, "n": args.n, "tags": {}}
    for tag in args.tags:
        X = build(tag, args.n)
        np.save(out / f"features641_{tag}.npy", X)
        s = json.loads((ROOT / f"data/features/esmfold2_{tag}/spec.json").read_text())
        spec["tags"][tag] = {k: s.get(k) for k in
                            ["seed", "deterministic", "esmc_precision",
                             "offload_esmc", "sample_selection"]}
        if args.csv_gz:
            with gzip.open(out / f"features641_{tag}.csv.gz", "wt") as fh:
                for row in X:
                    fh.write(",".join(f"{v:.7g}" for v in row) + "\n")
        print(f"{tag}: {X.shape}  ノルム中央値 "
              f"{np.median(np.linalg.norm(X, axis=1)):.3f}")
    (out / "features641_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
