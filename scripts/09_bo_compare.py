"""段階 C の結果を、冨田さんの報告値と照合する。

AUROC そのものは乱数と入力の差で動くので、**乱数に揺れない 8 つの所見**を
主な照合先にする。段階 B で XGBoost の gain を使ったのと同じ考え方。
冨田さんの報告値は Notion「予測に用いる特徴量の削減 > レポート1 2026/10/17」。
仕様と数値は docs/DSP_RESEARCH_PLAN.md §5.7 にも写してある。

使い方:
  ./.venv/bin/python -I scripts/09_bo_compare.py
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUN = ROOT / "results/2026-12-17_stage-c-bo250"
BASE = ROOT / "results/2026-12-16_eval_tomita3201_all614/per_article.csv"

PARAMS = ["w_auc", "w_t", "w_lr", "w_xgb", "off_pLDDT", "off_esmc6b",
          "off_mpnn_enc", "off_mpnn_dec", "off_single_states", "rho_max"]

# 冨田さんの報告値 (レポート1 §3.1)
T_BEST = dict(w_auc=0.000, w_t=0.000, w_lr=1.000, w_xgb=0.464, off_pLDDT=-0.369,
              off_esmc6b=1.000, off_mpnn_enc=1.000, off_mpnn_dec=1.000,
              off_single_states=1.000, rho_max=0.754)
T_RHO = dict(w_auc=-0.608, w_t=-0.559, w_lr=0.380, w_xgb=0.051, off_pLDDT=-0.180,
             off_esmc6b=0.044, off_mpnn_enc=-0.203, off_mpnn_dec=0.375,
             off_single_states=0.154, rho_max=-0.362)
T_TOP10 = dict(w_auc=0.000, w_t=0.000, w_lr=1.000, w_xgb=0.621, off_pLDDT=-0.709,
               off_esmc6b=-0.037, off_mpnn_enc=-0.315, off_mpnn_dec=1.000,
               off_single_states=0.876, rho_max=0.500)
T_BLOCK = dict(pLDDT=0, esmc6b=207, mpnn_enc=14, mpnn_dec=21, single_states=10)
T_PER = dict(Koepnick_2019=0.825, Koga_2021=0.673, Minami_2021=0.787,
             Marcos_2017=0.971, Lin_2015=0.659, Dou_2018=0.951, Koga_2012=0.977,
             Sakuma_2021=0.630, Jacobs_2016=0.848, Huang_2016=1.000,
             Marcos_2018=1.000)
BLOCKS = [("pLDDT", 0, 1), ("esmc6b", 1, 2561), ("mpnn_enc", 2561, 2689),
          ("mpnn_dec", 2689, 2817), ("single_states", 2817, 3201)]


def line(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="", help="段階 C の書き出し先 (リポジトリ相対)")
    ap.add_argument("--base", default="", help="ベース 3,201 次元の per_article.csv")
    a = ap.parse_args()
    global RUN, BASE
    if a.run:
        RUN = ROOT / a.run
    if a.base:
        BASE = ROOT / a.base

    tr = pd.read_csv(RUN / "bo250_trials.csv")
    per = pd.read_csv(RUN / "bo250_result.csv")
    base = pd.read_csv(BASE)
    best = json.loads((RUN / "best_params.json").read_text(encoding="utf8"))
    picks = np.load(RUN / "bo250_selected_idx.npz")

    v = tr["value"].to_numpy()
    cols = {p: tr[f"params_{p}"].to_numpy() for p in PARAMS}

    line("所見 1-2: 選ばれたパラメータと、目的関数との関係")
    print(f"{'パラメータ':20s} {'再現':>8s} {'冨田':>8s} | "
          f"{'再現ρ':>8s} {'冨田ρ':>8s} | {'再現上位10中位':>12s} {'冨田':>8s}")
    top10 = tr.nlargest(10, "value")
    for p in PARAMS:
        rho = spearmanr(cols[p], v).statistic
        t10 = float(top10[f"params_{p}"].median())
        print(f"{p:20s} {best['params'][p]:8.3f} {T_BEST[p]:8.3f} | "
              f"{rho:8.3f} {T_RHO[p]:8.3f} | {t10:12.3f} {T_TOP10[p]:8.3f}")
    print("\n冨田さんの所見: w_auc と w_t が 0 に落ち、ρ も最も強い負。"
          "\n              選抜は w_lr が支配する (上位 10 試行でも 0.867 以上)。")

    line("所見 3-4: 選ばれた 250 次元のブロック構成")
    arts = list(picks.keys())
    comp = {}
    for a in arts:
        idx = picks[a]
        comp[a] = {n: int(((idx >= s) & (idx < e)).sum()) for n, s, e in BLOCKS}
    cdf = pd.DataFrame(comp).T
    print(cdf.to_string())
    print(f"\n{'ブロック':16s} {'全次元':>7s} {'再現中位':>9s} {'冨田中位':>9s} "
          f"{'再現比':>8s} {'冨田比':>8s}")
    for n, s, e in BLOCKS:
        m = int(cdf[n].median())
        print(f"{n:16s} {e - s:7d} {m:9d} {T_BLOCK[n]:9d} "
              f"{m / 250:8.1%} {T_BLOCK[n] / 250:8.1%}")
    common = set(picks[arts[0]].tolist())
    for a in arts[1:]:
        common &= set(picks[a].tolist())
    print(f"\npLDDT が選ばれた fold 数: {int((cdf['pLDDT'] > 0).sum())} / 11"
          f"   (冨田さん 0 / 11)")
    print(f"11 fold 全部に共通する次元: {len(common)} 個   (冨田さん 32 個)")

    line("所見 5: 冗長性除去 (rho_max) が効くか")
    hi = v[cols["rho_max"] >= 0.999]
    lo = v[cols["rho_max"] < 0.999]
    print(f"rho_max >= 0.999 (除去なし): {len(hi):3d} 試行  平均 "
          f"{hi.mean() if len(hi) else float('nan'):.3f}   (冨田さん 25 試行 0.777)")
    print(f"rho_max <  0.999            : {len(lo):3d} 試行  平均 "
          f"{lo.mean() if len(lo) else float('nan'):.3f}   (冨田さん 175 試行 0.809)")

    line("所見 6-7: 研究ごとの改善と、件数で重み付けた改善")
    b = base.set_index("article")["auroc_logit_avg"]
    p = per.set_index("article")
    print(f"{'研究':16s} {'件数':>5s} {'ベース3201':>10s} {'BO250':>8s} {'差':>8s} "
          f"| {'冨田BO250':>10s} {'冨田差':>8s}")
    for a in p.index:
        d = p.loc[a, "auroc_logit_avg"] - b[a]
        print(f"{a:16s} {int(p.loc[a, 'n']):5d} {b[a]:10.3f} "
              f"{p.loc[a, 'auroc_logit_avg']:8.3f} {d:+8.3f} | "
              f"{T_PER[a]:10.3f} {T_PER[a] - 0.817:+8.3f}")
    print(f"\n{'学習器':12s} {'ベース':>8s} {'BO250':>8s} {'差':>8s} "
          f"{'SD':>7s} {'重み付け':>9s} | {'冨田BO250':>10s} {'冨田SD':>8s} {'冨田重み':>9s}")
    tv = {"logreg": (0.837, 0.142, 0.803), "xgboost": (0.779, 0.129, 0.780),
          "logit_avg": (0.847, 0.137, 0.819)}
    for nm in ["logreg", "xgboost", "logit_avg"]:
        c = per[f"auroc_{nm}"]
        bm = base[f"auroc_{nm}"].mean()
        w = np.average(c, weights=per["n"])
        bw = np.average(base[f"auroc_{nm}"], weights=base["n"])
        print(f"{nm:12s} {bm:8.3f} {c.mean():8.3f} {c.mean() - bm:+8.3f} "
              f"{c.std(ddof=1):7.3f} {w:9.3f} | {tv[nm][0]:10.3f} "
              f"{tv[nm][1]:8.3f} {tv[nm][2]:9.3f}")
        if nm == "logit_avg":
            print(f"{'':12s} 件数で重み付けた改善 {w - bw:+.3f}   (冨田さん +0.016)")

    line("所見 8: 試行のばらつきと、代理モデルが効いているか")
    rnd, gp = v[:20], v[20:]
    print(f"{'区間':24s} {'試行数':>6s} {'平均':>8s} {'SD':>8s} {'最良':>8s}")
    for nm, a, t in [("無作為初期化", rnd, (20, 0.7571, 0.0260, 0.8035)),
                     ("ガウス過程(21試行目〜)", gp, (180, 0.8098, 0.0222, 0.8475)),
                     ("全体", v, (200, 0.7874, 0.0354, 0.8475))]:
        print(f"{nm:24s} {len(a):6d} {a.mean():8.4f} {a.std(ddof=1):8.4f} "
              f"{a.max():8.4f}   (冨田さん {t[1]:.4f} / {t[2]:.4f} / {t[3]:.4f})")
    print(f"\n全 {len(v)} 試行の範囲: {v.min():.4f} 〜 {v.max():.4f}  "
          f"(幅 {v.max() - v.min():.3f}、冨田さん 0.6978〜0.8475 幅 0.150)")
    print("下位 5 試行:", " / ".join(f"{x:.3f}" for x in np.sort(v)[:5]),
          "  (冨田さん 0.698 / 0.698 / 0.702 / 0.708 / 0.715)")

    line("最良値の推移")
    run = np.maximum.accumulate(v)
    t_traj = {1: 0.7724, 5: 0.7724, 10: 0.8035, 20: 0.8035, 40: 0.8388,
              60: 0.8426, 80: 0.8430, 100: 0.8448, 150: 0.8448, 200: 0.8475}
    print(f"{'試行':>6s} {'再現':>8s} {'冨田':>8s}")
    for k in sorted(t_traj):
        if k <= len(run):
            print(f"{k:6d} {run[k - 1]:8.4f} {t_traj[k]:8.4f}")


if __name__ == "__main__":
    main()
