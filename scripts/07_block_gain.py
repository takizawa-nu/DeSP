"""ブロックごとの寄与を、冨田さんの表と同じ形で出す。

614 件すべてで学習したモデルの
  - LogReg (標準化あり) の係数の L2 ノルムと絶対値平均
  - XGBoost の gain 合計と、分岐に使われた次元数
を 5 ブロックに分けて並べる。

**AUROC と違って、これは特徴量そのものの性質である。** 学習は 1 回で乱数も入らない
(XGBoost は random_state=0、行・列の抽出なし) ので、照合に向く。

  python scripts/07_block_gain.py --features tomita3201_s0det
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parent.parent

BLOCKS = [("esmfold2_plddt_ca", 0, 1), ("esmc6b_mean", 1, 2561),
          ("mpnn_enc_mean", 2561, 2689), ("mpnn_dec_mean", 2689, 2817),
          ("ef2_conf_single_mean", 2817, 3201)]
# 冨田さんの報告 (Notion「特徴量集めと…」§2 ブロックごとの寄与)
REF = {  # 名前: (L2 ノルム, 絶対値平均, gain, 使った次元数)
    "esmfold2_plddt_ca": (0.025, 0.025, 0.0, "0 / 1"),
    "esmc6b_mean": (4.210, 0.066, 809.0, "388"),
    "mpnn_enc_mean": (1.131, 0.078, 19.4, "15"),
    "mpnn_dec_mean": (1.244, 0.087, 6.8, "16"),
    "ef2_conf_single_mean": (1.044, 0.039, 209.8, "53"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="tomita3201")
    ap.add_argument("--csv", default=str(ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"))
    args = ap.parse_args()

    X = np.load(ROOT / "data/features" / args.features / "mean.npy")
    assert X.shape[1] == 3201, X.shape
    y = pd.read_csv(args.csv)["Experimental Success"].astype(int).to_numpy()

    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=5000).fit(sc.transform(X), y)
    coef = lr.coef_.reshape(-1)

    m = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                          eval_metric="logloss").fit(X, y)
    g = m.get_booster().get_score(importance_type="gain")
    imp = np.zeros(3201)
    for k, v in g.items():
        imp[int(k[1:])] = v
    tot = imp.sum()

    print(f"特徴量: {args.features}")
    print(f"使われた次元 {int((imp > 0).sum())} / 3201   (冨田さん: 472)")
    print(f"切片 {lr.intercept_[0]:+.3f}   (冨田さん: -1.813)\n")
    print(f"{'ブロック':<22}{'L2':>7}{'|係数|':>8}{'gain':>9}{'割合':>7}{'次元':>6}"
          f"   {'冨田さん (L2 / |係数| / gain / 次元)'}")
    for nm, a, b in BLOCKS:
        c = coef[a:b]
        s, used = imp[a:b].sum(), int((imp[a:b] > 0).sum())
        r = REF[nm]
        print(f"{nm:<22}{np.linalg.norm(c):7.3f}{np.abs(c).mean():8.3f}"
              f"{s:9.1f}{100*s/tot:6.1f}%{used:6d}"
              f"   {r[0]:.3f} / {r[1]:.3f} / {r[2]:.1f} / {r[3]}")


if __name__ == "__main__":
    main()
