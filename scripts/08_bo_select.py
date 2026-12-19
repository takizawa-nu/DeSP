"""3,201 次元から 250 次元を選ぶ規則を、ベイズ最適化で決める (段階 C)。

冨田さんの `scripts/174_bo_feature_select_250.py` を仕様書から再実装したもの。
仕様の出典は Notion「予測に用いる特徴量の削減 > レポート1 2026/10/17」。
仕様そのものは docs/DSP_RESEARCH_PLAN.md §5.7 に全文を写してある。

考え方
------
250 次元の部分集合をそのまま探索すると 3,201 次元の 2 値空間になり、
ベイズ最適化が成立しない。そこで「特徴量に順位をつける規則」を
10 個の連続パラメータで表し、そのパラメータを探索する。

  S[j] = w_auc*r_auc[j] + w_t*r_t[j] + w_lr*r_lr[j] + w_xgb*r_xgb[j] + off[block(j)]

S の降順に見て、既に選んだ次元との |ピアソン相関| が rho_max を超えるものは
飛ばし、250 個になるまで選ぶ。250 に届かなければ残りを S の降順で埋める。

重要度 r_* と相関行列は fold の訓練側 10 研究だけで計算する。
テスト研究のラベルが特徴量選択に入る経路はない。

決定性
------
r_lr と r_xgb は 3,201 次元の学習から作るが、XGBoost の gain importance は
スレッド並列のため実行ごとに完全一致しない (冨田さんの報告で初期点の目的関数が
0.7648 と 0.7724 に割れた)。そこで重要度と相関行列を一度だけ計算して
data/bo250_cache.npz に固定する。固定後は目的関数が決定的になる。

使い方
------
  ./.venv/bin/python -I scripts/08_bo_select.py build-cache
  ./.venv/bin/python -I scripts/08_bo_select.py trial0 --repeat 2
  ./.venv/bin/python -I scripts/08_bo_select.py run --trials 200
"""
import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"
FEAT = ROOT / "data/features/tomita3201/mean.npy"
CACHE = ROOT / "data/bo250_cache.npz"

N_SELECT = 250

# 06_build_3201.py の連結順。ここを間違えるとブロックの下駄が別のブロックにかかる。
BLOCKS = [
    ("pLDDT", 0, 1),
    ("esmc6b", 1, 2561),
    ("mpnn_enc", 2561, 2689),
    ("mpnn_dec", 2689, 2817),
    ("single_states", 2817, 3201),
]
OFF_NAMES = [f"off_{n}" for n, _, _ in BLOCKS]


def block_index(n_dims=3201):
    """各次元がどのブロックに属するかの添字 (0〜4)。"""
    b = np.empty(n_dims, np.int64)
    for i, (_, s, e) in enumerate(BLOCKS):
        b[s:e] = i
    return b


def pct_rank(v):
    """fold 内の百分位順位 [0, 1]。同順位は平均順位にする。"""
    r = rankdata(v, method="average")
    return (r - 1.0) / (len(r) - 1.0)


def load_data():
    df = pd.read_csv(CSV)
    X = np.load(FEAT).astype(np.float64)
    assert X.shape == (len(df), 3201), X.shape
    y = df["Experimental Success"].astype(int).to_numpy()
    arts = sorted(df["article"].unique())
    return df, X, y, arts


# --------------------------------------------------------------------------
# cache の構築
# --------------------------------------------------------------------------
def importances(Xtr, ytr):
    """訓練側だけで 4 つの重要度を計算し、それぞれ百分位順位 [0,1] に直す。"""
    import xgboost as xgb

    pos = ytr == 1
    neg = ~pos
    n1, n2 = int(pos.sum()), int(neg.sum())

    # r_auc: 順位ベースの AUROC の |AUROC - 0.5| (Mann-Whitney)
    rk = rankdata(Xtr, method="average", axis=0)
    auc = (rk[pos].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n2)
    r_auc = np.abs(auc - 0.5)

    # r_t: |t 統計量| = |平均差| / プールした標準偏差
    m1, m2 = Xtr[pos].mean(axis=0), Xtr[neg].mean(axis=0)
    v1, v2 = Xtr[pos].var(axis=0, ddof=1), Xtr[neg].var(axis=0, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_t = np.abs(m1 - m2) / (sp * np.sqrt(1.0 / n1 + 1.0 / n2))
    r_t = np.nan_to_num(r_t, nan=0.0, posinf=0.0)

    # r_lr: 3,201 次元で学習した LogReg の |標準化係数|
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=5000).fit(sc.transform(Xtr), ytr)
    r_lr = np.abs(lr.coef_.ravel())

    # r_xgb: 3,201 次元で学習した XGBoost の gain (使われない次元は 0)
    bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                           eval_metric="logloss").fit(Xtr, ytr)
    g = bx.get_booster().get_score(importance_type="gain")
    r_xgb = np.zeros(Xtr.shape[1])
    for k, v in g.items():
        r_xgb[int(k[1:])] = v

    return np.stack([pct_rank(r_auc), pct_rank(r_t), pct_rank(r_lr), pct_rank(r_xgb)])


def abs_corr(Xtr):
    """訓練側で計算した絶対ピアソン相関行列 (float32)。定数列は 0 にする。"""
    sd = Xtr.std(axis=0)
    Z = (Xtr - Xtr.mean(axis=0)) / np.where(sd == 0, 1.0, sd)
    C = np.abs(Z.T @ Z / (len(Xtr) - 1)).astype(np.float32)
    C[sd == 0, :] = 0.0
    C[:, sd == 0] = 0.0
    np.fill_diagonal(C, 1.0)
    return np.clip(C, 0.0, 1.0)


def build_cache():
    df, X, y, arts = load_data()
    imps, corrs = {}, {}
    for art in arts:
        t0 = time.time()
        tr = (df["article"] != art).to_numpy()
        imps[art] = importances(X[tr], y[tr])
        corrs[art] = abs_corr(X[tr])
        print(f"  {art:16s} 訓練 {tr.sum():4d} 件  {time.time() - t0:5.1f}s")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **{f"imp_{a}": imps[a] for a in arts},
             **{f"corr_{a}": corrs[a] for a in arts}, articles=np.array(arts))
    print(f"-> {CACHE}  {CACHE.stat().st_size / 1e6:.0f} MB")


def load_cache(arts):
    z = np.load(CACHE)
    return ({a: z[f"imp_{a}"] for a in arts}, {a: z[f"corr_{a}"] for a in arts})


# --------------------------------------------------------------------------
# 選抜と目的関数
# --------------------------------------------------------------------------
def select(imp, corr, binx, w, off, rho_max, k=N_SELECT):
    """S の降順に、相関が rho_max を超えないものを k 個選ぶ。"""
    S = w @ imp + off[binx]
    order = np.argsort(-S, kind="stable")
    maxc = np.zeros(len(S), np.float32)
    sel = []
    for j in order:
        if maxc[j] <= rho_max:
            sel.append(j)
            if len(sel) == k:
                break
            np.maximum(maxc, corr[j], out=maxc)
    if len(sel) < k:                       # 届かなければ S の降順で埋める
        taken = np.zeros(len(S), bool)
        taken[sel] = True
        for j in order:
            if not taken[j]:
                sel.append(j)
                if len(sel) == k:
                    break
    return np.array(sel, np.int64)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def objective(params, data, cache, per_article=False):
    """11 fold のホールドアウト AUROC の単純平均 (ロジット平均の値)。"""
    import xgboost as xgb

    df, X, y, arts = data
    imps, corrs = cache
    binx = block_index(X.shape[1])
    w = np.array([params["w_auc"], params["w_t"], params["w_lr"], params["w_xgb"]])
    off = np.array([params[n] for n in OFF_NAMES])
    rho = params["rho_max"]

    rows, picks = [], {}
    for art in arts:
        te = (df["article"] == art).to_numpy()
        tr = ~te
        idx = select(imps[art], corrs[art], binx, w, off, rho)
        picks[art] = idx
        Xtr, Xte = X[tr][:, idx], X[te][:, idx]
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=5000).fit(sc.transform(Xtr), y[tr])
        bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                               eval_metric="logloss").fit(Xtr, y[tr])
        p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
        p_bx = bx.predict_proba(Xte)[:, 1]
        p_av = 1 / (1 + np.exp(-(logit(p_lr) + logit(p_bx)) / 2))
        rows.append({"article": art, "n": int(te.sum()),
                     "auroc_logreg": roc_auc_score(y[te], p_lr),
                     "auroc_xgboost": roc_auc_score(y[te], p_bx),
                     "auroc_logit_avg": roc_auc_score(y[te], p_av)})
    per = pd.DataFrame(rows)
    val = float(per["auroc_logit_avg"].mean())
    return (val, per, picks) if per_article else val


INIT = dict(w_auc=1.0, w_t=1.0, w_lr=1.0, w_xgb=1.0,
            off_pLDDT=0.0, off_esmc6b=0.0, off_mpnn_enc=0.0,
            off_mpnn_dec=0.0, off_single_states=0.0, rho_max=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-cache", "trial0", "run"])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--rho-min", type=float, default=0.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--features", default="tomita3201",
                    help="data/features/<ここ>/mean.npy を読む")
    args = ap.parse_args()

    # 特徴量を切り替えたら cache も別にする (fold ごとの重要度と相関行列は中身依存)
    global FEAT, CACHE
    FEAT = ROOT / f"data/features/{args.features}/mean.npy"
    sfx = "" if args.features == "tomita3201" else f"_{args.features}"
    CACHE = ROOT / f"data/bo250_cache{sfx}.npz"

    if args.cmd == "build-cache":
        build_cache()
        return

    data = load_data()
    cache = load_cache(data[3])

    if args.cmd == "trial0":
        print("初期点 (重み一律 1.0・下駄なし・rho_max = 1.0) を繰り返す")
        print("冨田さんの報告値: 0.7724")
        vals = []
        for i in range(args.repeat):
            t0 = time.time()
            v = objective(INIT, data, cache)
            vals.append(v)
            print(f"  {i + 1} 回目: {v:.6f}   {time.time() - t0:5.1f}s")
        print(f"\n一致: {len(set(f'{v:.9f}' for v in vals)) == 1}")
        return

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def opt_obj(trial):
        p = {k: trial.suggest_float(k, 0.0, 1.0)
             for k in ["w_auc", "w_t", "w_lr", "w_xgb"]}
        for n in OFF_NAMES:
            p[n] = trial.suggest_float(n, -1.0, 1.0)
        p["rho_max"] = trial.suggest_float("rho_max", args.rho_min, 1.0)
        return objective(p, data, cache)

    sampler = optuna.samplers.GPSampler(seed=0, n_startup_trials=20)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(INIT)                      # 第 0 試行に初期点を投入

    t0 = time.time()
    done = [0]

    def cb(st, tr):
        done[0] += 1
        if done[0] % 10 == 0 or done[0] <= 5:
            print(f"  試行 {done[0]:3d}  値 {tr.value:.4f}  "
                  f"最良 {st.best_value:.4f}  経過 {time.time() - t0:5.0f}s", flush=True)

    study.optimize(opt_obj, n_trials=args.trials, callbacks=[cb])
    print(f"\n所要 {time.time() - t0:.0f} 秒、最良 {study.best_value:.4f} "
          f"(第 {study.best_trial.number} 試行)")

    val, per, picks = objective(study.best_params, data, cache, per_article=True)
    # --out はリポジトリ相対でも results/ 相対でも受ける
    out = (ROOT / args.out if "/" in args.out
           else ROOT / "results" / (args.out or "2026-12-17_stage-c-bo250"))
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / "bo250_trials.csv", index=False)
    per.to_csv(out / "bo250_result.csv", index=False)
    np.savez(out / "bo250_selected_idx.npz", **picks)
    (out / "best_params.json").write_text(
        json.dumps({"best_value": val, "params": study.best_params,
                    "n_trials": args.trials, "rho_min": args.rho_min},
                   ensure_ascii=False, indent=2), encoding="utf8")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for nm in ["logreg", "xgboost", "logit_avg"]:
        c = per[f"auroc_{nm}"]
        print(f"{nm:10s} 平均 {c.mean():.3f}  SD {c.std(ddof=1):.3f}  "
              f"重み付け {np.average(c, weights=per['n']):.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
