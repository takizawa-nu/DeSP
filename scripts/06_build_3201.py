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
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"
EF2 = ROOT / "data/features/esmfold2"
MPN = ROOT / "data/features/mpnn_ef2"
ESM = ROOT / "data/features/esmc_6b"
OUT = ROOT / "data/features/tomita3201"


def main():
    df = pd.read_csv(CSV)
    n = len(df)

    esmc = np.load(ESM / "mean.npy")
    assert esmc.shape == (n, 2560), f"esmc6b_mean {esmc.shape}"

    plddt = np.zeros((n, 1), np.float32)
    single = np.zeros((n, 384), np.float32)
    enc = np.zeros((n, 128), np.float32)
    dec = np.zeros((n, 128), np.float32)

    missing = []
    for i in range(n):
        f1, f2 = EF2 / f"{i:04d}.npz", MPN / f"{i:04d}.npz"
        if not (f1.exists() and f2.exists()):
            missing.append(i)
            continue
        a = np.load(f1)
        plddt[i, 0] = a["plddt_ca"].astype(np.float32).mean()
        single[i] = a["single"].astype(np.float32).mean(axis=0)
        b = np.load(f2)
        enc[i] = b["enc"].astype(np.float32).mean(axis=0)
        dec[i] = b["dec"].astype(np.float32).mean(axis=0)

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
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{X.shape} -> {OUT/'mean.npy'}")
    for nm, blk in [("plddt", plddt), ("esmc6b", esmc), ("mpnn_enc", enc),
                    ("mpnn_dec", dec), ("ef2_single", single)]:
        print(f"  {nm:12s} {str(blk.shape):14s} ノルム中央値 "
              f"{np.median(np.linalg.norm(blk, axis=1)):.3f}")


if __name__ == "__main__":
    main()
