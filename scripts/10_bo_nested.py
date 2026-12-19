"""段階 C-3: 入れ子 leave-one-out で、ベイズ最適化の選択バイアスを取り除く。

なぜ必要か
----------
段階 C-2 では、11 研究すべてのホールドアウト AUROC の平均そのものを
ベイズ最適化の目的関数にした。つまり 200 試行のうち「テスト成績が最も良かった
試行」を選んで 0.8125 と報告している。テスト成績を見ながら選んだ値なので、
これは新しい論文に対する実力より高く出る。冨田さんも 0.847 について
同じ注意をレポート §6 に書き残している (未実施)。

入れ子 LOO の構造
-----------------
外側 11 fold: 1 研究をテストに取り置き、残り 10 研究だけを使う。
内側 10 fold: その 10 研究の中でさらに 1 研究ずつを検証に回し、
              10 fold の平均 AUROC を目的関数にしてベイズ最適化を回す。
内側で決まった 10 個のパラメータを使って、外側の訓練 10 研究から 250 次元を選び、
10 研究で学習して、取り置いたテスト研究を予測する。

テスト研究は、重要度の計算にも、相関行列にも、パラメータ探索にも一切入らない。
外側 11 fold の AUROC を平均した値が、選択バイアスを除いた推定値になる。

cache について
--------------
内側 fold の訓練側は 9 研究なので、08_bo_select.py が作る cache
(訓練側 10 研究) は使えない。外側 fold ごとに内側 10 通りの重要度と
相関行列を計算し直し、data/bo250_nested_cache/<研究名>.npz に固定する。
XGBoost の gain importance はスレッド並列のため実行ごとに揺れるので、
固定しないと目的関数が決定的にならない (段階 C-1 で確認済み)。
1 ファイル約 450 MB、11 ファイルで約 5 GB。

外側 fold の最終予測には、08_bo_select.py が作った
data/bo250_cache.npz (訓練側 10 研究) をそのまま使う。

使い方
------
  ./.venv/bin/python -I scripts/10_bo_nested.py run --trials 200
  ./.venv/bin/python -I scripts/10_bo_nested.py run --trials 200 --articles Koga_2012
  ./.venv/bin/python -I scripts/10_bo_nested.py report

run は外側 fold ごとに結果を JSON に保存するので、途中で止めても
もう一度同じコマンドを打てば終わった fold を飛ばして続きから進む。
"""
import argparse
import importlib.util
import json
import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent

# 08_bo_select.py は数字で始まるので import 文では読めない。ファイル指定で読む。
_spec = importlib.util.spec_from_file_location("bo", ROOT / "scripts/08_bo_select.py")
bo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bo)

NCACHE = ROOT / "data/bo250_nested_cache"
OUT = ROOT / "results/2026-12-18_stage-c3-nested"


# --------------------------------------------------------------------------
# 内側 fold 用の cache
# --------------------------------------------------------------------------
def inner_cache(df, X, y, outer_art, inner_arts):
    """外側 fold の中の内側 10 fold ぶんの重要度と相関行列。

    内側 fold の訓練側は、テスト研究 (outer_art) と検証研究 (inner_art) の
    両方を除いた 9 研究。
    """
    path = NCACHE / f"{outer_art}.npz"
    if path.exists():
        z = np.load(path)
        return ({a: z[f"imp_{a}"] for a in inner_arts},
                {a: z[f"corr_{a}"] for a in inner_arts})

    imps, corrs = {}, {}
    for a in inner_arts:
        t0 = time.time()
        tr = (~df["article"].isin([outer_art, a])).to_numpy()
        imps[a] = bo.importances(X[tr], y[tr])
        corrs[a] = bo.abs_corr(X[tr])
        print(f"    内側 cache {a:16s} 訓練 {tr.sum():4d} 件  "
              f"{time.time() - t0:5.1f}s", flush=True)
    NCACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"imp_{a}": imps[a] for a in inner_arts},
             **{f"corr_{a}": corrs[a] for a in inner_arts})
    print(f"    -> {path.name}  {path.stat().st_size / 1e6:.0f} MB", flush=True)
    return imps, corrs


# --------------------------------------------------------------------------
# 1 fold ぶんの学習と評価
# --------------------------------------------------------------------------
def fit_predict(X, y, tr, te, idx):
    """選んだ 250 次元で LogReg と XGBoost を学習し、テスト側の確率を返す。"""
    import xgboost as xgb

    Xtr, Xte = X[tr][:, idx], X[te][:, idx]
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=5000).fit(sc.transform(Xtr), y[tr])
    bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                           eval_metric="logloss").fit(Xtr, y[tr])
    p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
    p_bx = bx.predict_proba(Xte)[:, 1]
    p_av = 1 / (1 + np.exp(-(bo.logit(p_lr) + bo.logit(p_bx)) / 2))
    return p_lr, p_bx, p_av


def params_to_arrays(p):
    w = np.array([p["w_auc"], p["w_t"], p["w_lr"], p["w_xgb"]])
    off = np.array([p[n] for n in bo.OFF_NAMES])
    return w, off, p["rho_max"]


def inner_objective(p, df, X, y, outer_art, inner_arts, imps, corrs, binx):
    """内側 10 fold の AUROC (ロジット平均) の単純平均。"""
    w, off, rho = params_to_arrays(p)
    vals = []
    for a in inner_arts:
        te = (df["article"] == a).to_numpy()
        tr = (~df["article"].isin([outer_art, a])).to_numpy()
        idx = bo.select(imps[a], corrs[a], binx, w, off, rho)
        _, _, p_av = fit_predict(X, y, tr, te, idx)
        vals.append(roc_auc_score(y[te], p_av))
    return float(np.mean(vals))


def run_outer_fold(outer_art, data, outer_cache, n_trials, rho_min):
    """外側 1 fold。内側でパラメータを決め、取り置いたテスト研究を予測する。"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df, X, y, arts = data
    binx = bo.block_index(X.shape[1])
    inner_arts = [a for a in arts if a != outer_art]

    t0 = time.time()
    imps, corrs = inner_cache(df, X, y, outer_art, inner_arts)

    def obj(trial):
        p = {k: trial.suggest_float(k, 0.0, 1.0)
             for k in ["w_auc", "w_t", "w_lr", "w_xgb"]}
        for n in bo.OFF_NAMES:
            p[n] = trial.suggest_float(n, -1.0, 1.0)
        p["rho_max"] = trial.suggest_float("rho_max", rho_min, 1.0)
        return inner_objective(p, df, X, y, outer_art, inner_arts,
                               imps, corrs, binx)

    sampler = optuna.samplers.GPSampler(seed=0, n_startup_trials=20)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(bo.INIT)

    done = [0]

    def cb(st, tr):
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"    内側 試行 {done[0]:3d}  最良 {st.best_value:.4f}  "
                  f"経過 {time.time() - t0:5.0f}s", flush=True)

    study.optimize(obj, n_trials=n_trials, callbacks=[cb])

    # 内側で決まったパラメータを、外側の訓練 10 研究にそのまま当てる。
    w, off, rho = params_to_arrays(study.best_params)
    te = (df["article"] == outer_art).to_numpy()
    tr = ~te
    o_imp, o_corr = outer_cache
    idx = bo.select(o_imp[outer_art], o_corr[outer_art], binx, w, off, rho)
    p_lr, p_bx, p_av = fit_predict(X, y, tr, te, idx)

    res = {
        "article": outer_art,
        "n": int(te.sum()),
        "n_pos": int(y[te].sum()),
        "auroc_logreg": float(roc_auc_score(y[te], p_lr)),
        "auroc_xgboost": float(roc_auc_score(y[te], p_bx)),
        "auroc_logit_avg": float(roc_auc_score(y[te], p_av)),
        "inner_best_value": float(study.best_value),
        "inner_best_trial": int(study.best_trial.number),
        "inner_trial0_value": float(study.trials[0].value),
        "best_params": study.best_params,
        "selected_idx": [int(v) for v in idx],
        "n_trials": n_trials,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"fold_{outer_art}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    st = study.trials_dataframe()
    st.to_csv(OUT / f"trials_{outer_art}.csv", index=False)
    print(f"  {outer_art:16s} 内側最良 {study.best_value:.4f} -> "
          f"外側 {res['auroc_logit_avg']:.4f}  ({res['seconds']:.0f}s)", flush=True)
    return res


# --------------------------------------------------------------------------
# 集計
# --------------------------------------------------------------------------
def report():
    rows = []
    for f in sorted(OUT.glob("fold_*.json")):
        d = json.loads(f.read_text(encoding="utf8"))
        rows.append({k: d[k] for k in
                     ["article", "n", "n_pos", "auroc_logreg", "auroc_xgboost",
                      "auroc_logit_avg", "inner_best_value", "inner_trial0_value",
                      "inner_best_trial", "seconds"]})
    if not rows:
        print("結果がまだありません。run を先に実行してください。")
        return
    per = pd.DataFrame(rows).sort_values("article")
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "per_article.csv", index=False)
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(f"外側 {len(per)} fold")
    for nm in ["logreg", "xgboost", "logit_avg"]:
        c = per[f"auroc_{nm}"]
        print(f"  {nm:10s} 平均 {c.mean():.3f}  SD {c.std(ddof=1):.3f}  "
              f"重み付け {np.average(c, weights=per['n']):.3f}")
    print(f"  内側の最良値の平均 {per['inner_best_value'].mean():.3f} "
          f"(初期点 {per['inner_trial0_value'].mean():.3f})")

    # fold ごとに選ばれたパラメータと、250 次元のブロック構成
    pr, bl = [], []
    for f in sorted(OUT.glob("fold_*.json")):
        d = json.loads(f.read_text(encoding="utf8"))
        pr.append({"article": d["article"], **d["best_params"]})
        idx = np.array(d["selected_idx"])
        binx = bo.block_index()
        cnt = {n: int((binx[idx] == i).sum())
               for i, (n, _, _) in enumerate(bo.BLOCKS)}
        bl.append({"article": d["article"], **cnt})
    pdf = pd.DataFrame(pr).sort_values("article")
    bdf = pd.DataFrame(bl).sort_values("article")
    pdf.to_csv(OUT / "best_params.csv", index=False)
    bdf.to_csv(OUT / "block_counts.csv", index=False)
    print("\nfold ごとに選ばれたパラメータ")
    print(pdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n250 次元のブロック構成")
    print(bdf.to_string(index=False))
    print(f"\n-> {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--rho-min", type=float, default=0.5)
    ap.add_argument("--articles", default="", help="カンマ区切りで外側 fold を限定")
    ap.add_argument("--force", action="store_true", help="済んだ fold もやり直す")
    ap.add_argument("--features", default="tomita3201",
                    help="data/features/<ここ>/mean.npy を読む")
    ap.add_argument("--out", default="", help="書き出し先 (リポジトリ相対)")
    args = ap.parse_args()

    global NCACHE, OUT
    sfx = "" if args.features == "tomita3201" else f"_{args.features}"
    bo.FEAT = ROOT / f"data/features/{args.features}/mean.npy"
    bo.CACHE = ROOT / f"data/bo250_cache{sfx}.npz"
    NCACHE = ROOT / f"data/bo250_nested_cache{sfx}"
    if args.out:
        OUT = ROOT / args.out

    if args.cmd == "report":
        report()
        return

    data = bo.load_data()
    arts = data[3]
    outer_cache = bo.load_cache(arts)
    targets = args.articles.split(",") if args.articles else list(arts)

    t0 = time.time()
    for i, art in enumerate(targets, 1):
        done = OUT / f"fold_{art}.json"
        if done.exists() and not args.force:
            print(f"[{i}/{len(targets)}] {art}: 済み、飛ばす", flush=True)
            continue
        print(f"[{i}/{len(targets)}] 外側 fold {art}", flush=True)
        run_outer_fold(art, data, outer_cache, args.trials, args.rho_min)
    print(f"\n全体 {time.time() - t0:.0f} 秒", flush=True)
    report()


if __name__ == "__main__":
    main()
