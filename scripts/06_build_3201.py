"""冨田さんの 3,201 次元を組み立てる。

Notion「特徴量集めと、そこから得られた最良ベース手法の詳細」に書かれた順序:

  esmfold2_plddt_ca      1      ESMFold2 の pLDDT (CA 平均)
  esmc6b_mean        2,560      チューニング前 ESM C 6B 最終層平均
  mpnn_enc_mean        128      ProteinMPNN エンコーダー最終層ノード平均
  mpnn_dec_mean        128      ProteinMPNN デコーダー最終層隠れ状態平均
  ef2_conf_single_mean 384      ESMFold2 信頼度ヘッド single_states 平均
                     -----
                     3,201      np.hstack でこの順に連結

出力: data/features/tomita3201/mean.npy (614, 3201)
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--struct-tag", default="",
                    help="esmfold2<_tag> と mpnn_ef2<_tag> を読む。既定は無印。"
                         "カンマ区切りで複数渡すと、構造由来の 641 次元をその平均にする")
    ap.add_argument("--mpnn-tag", default=None,
                    help="mpnn_ef2<_tag> を別のタグから読む。既定は --struct-tag と同じ")
    ap.add_argument("--esmc", default="esmc_6b",
                    help="data/features/<ここ>/mean.npy を読む")
    ap.add_argument("--out-tag", default="",
                    help="data/features/tomita3201<_tag> に書く。既定は無印")
    ap.add_argument("--plddt-scale", type=float, default=1.0,
                    help="pLDDT に掛ける。冨田さんの仕様は 100 (0〜100)。"
                         "標準化と木の分岐はどちらも尺度に依らないので AUROC は変わらない")
    args = ap.parse_args()

    tags = [t.strip() for t in args.struct_tag.split(",")]
    mtags = tags if args.mpnn_tag is None else [t.strip() for t in args.mpnn_tag.split(",")]
    assert len(mtags) == len(tags), "--struct-tag と --mpnn-tag の数が合わない"
    dirs = [(ROOT / f"data/features/esmfold2{'_' + t if t else ''}",
             ROOT / f"data/features/mpnn_ef2{'_' + m if m else ''}")
            for t, m in zip(tags, mtags)]
    EF2, MPN = dirs[0]
    ESM = ROOT / "data/features" / args.esmc
    # 接尾辞だけを受ける。間違えて tomita3201_ ごと渡しても二重にしない。
    out_tag = args.out_tag.removeprefix("tomita3201_")
    OUT = ROOT / f"data/features/tomita3201{'_' + out_tag if out_tag else ''}"

    df = pd.read_csv(args.csv)
    n = len(df)

    esmc = np.load(ESM / "mean.npy")
    assert esmc.shape == (n, 2560), f"esmc6b_mean {esmc.shape}"

    plddt = np.zeros((n, 1), np.float32)
    single = np.zeros((n, 384), np.float32)
    enc = np.zeros((n, 128), np.float32)
    dec = np.zeros((n, 128), np.float32)

    missing = []
    for i in range(n):
        got = 0
        for d_ef2, d_mpn in dirs:
            f1, f2 = d_ef2 / f"{i:04d}.npz", d_mpn / f"{i:04d}.npz"
            if not (f1.exists() and f2.exists()):
                continue
            a = np.load(f1)
            plddt[i, 0] += a["plddt_ca"].astype(np.float32).mean() * args.plddt_scale
            single[i] += a["single"].astype(np.float32).mean(axis=0)
            b = np.load(f2)
            enc[i] += b["enc"].astype(np.float32).mean(axis=0)
            dec[i] += b["dec"].astype(np.float32).mean(axis=0)
            got += 1
        if got != len(dirs):
            missing.append(i)
            continue
        # 種をまたいだ平均 (1 本なら何も変わらない)
        plddt[i, 0] /= got
        single[i] /= got
        enc[i] /= got
        dec[i] /= got

    if missing:
        raise SystemExit(f"{len(missing)} 本ぶんの特徴量が無い。先頭: {missing[:5]}")

    # 冨田さんの順序で連結する
    X = np.hstack([plddt, esmc, enc, dec, single])
    assert X.shape == (n, 3201), X.shape
    assert not np.isnan(X).any(), "NaN がある"

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "mean.npy", X)
    (OUT / "spec.json").write_text(json.dumps({
        "order": ["esmfold2_plddt_ca(1)", "esmc6b_mean(2560)",
                  "mpnn_enc_mean(128)", "mpnn_dec_mean(128)",
                  "ef2_conf_single_mean(384)"],
        "total": 3201,
        "source": "冨田さんの Notion に書かれた np.hstack の順序",
        "struct_tag": args.struct_tag,
        "n_struct_runs": len(dirs),
        "esmc": args.esmc,
        "plddt_scale": args.plddt_scale,
        "esmfold2_dirs": [str(a.relative_to(ROOT)) for a, _ in dirs],
        "mpnn_dirs": [str(b.relative_to(ROOT)) for _, b in dirs],
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{X.shape} -> {OUT/'mean.npy'}")
    for nm, blk in [("plddt", plddt), ("esmc6b", esmc), ("mpnn_enc", enc),
                    ("mpnn_dec", dec), ("ef2_single", single)]:
        print(f"  {nm:12s} {str(blk.shape):14s} ノルム中央値 "
              f"{np.median(np.linalg.norm(blk, axis=1)):.3f}")


if __name__ == "__main__":
    main()
