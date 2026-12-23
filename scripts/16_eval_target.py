"""目標を差し替えて、研究単位 leave-one-out で評価する。

03_eval_features.py は目標が `Experimental Success` 固定である。これはこの計画で
30 件近い測定の基準になっているので触らない。こちらは目標を振るための別口で、
**--target success --train-on success なら 03 と同じ数字が出る**ことを
--verify で確かめられるようにしてある (学習器も結合も 03 と同一)。

目標の選び方は 2 つある。

  --target      評価に使うラベル。行の取捨もこれで決まる (欠測は落とす)。
                評価する研究も「そのラベルが両クラス出てくる研究」に限る。
  --train-on    学習に使う教師。既定は --target と同じ。
                ここだけ richer にすれば、**評価は従来どおりのまま**
                「教師を richer にすると上がるか」を単独で測れる。

使える列

  success     Experimental Success (二値、614 件)
  expressed / soluble / monomeric / cd / nmr   条件ごとの二値 (欠測あり)
  stage       4 段階の順序尺度 (0 発現せず / 1 不溶 / 2 可溶だが単量体か CD で落ちる
              / 3 成功)。欠測の段階構造は scripts/15_target_audit.py で確認済み

学習器

  二値の教師 : StandardScaler + LogisticRegression / XGBClassifier のロジット平均
               (03_eval_features.py と完全に同じ)
  順序の教師 : StandardScaler + Ridge / XGBRegressor。2 本の予測を
               **訓練側の予測の平均と分散で z 化してから**平均する (漏洩なし)。
               AUROC は順位だけで決まるので、尺度を揃えれば十分である。

使い方
------
  # 健全性確認: 03 と同じ 0.802 が出るはず
  ./.venv/bin/python -I scripts/16_eval_target.py --features tomita3201_s0det --verify

  # 設計 A: 教師だけ順序尺度にして、評価は二値のまま
  ./.venv/bin/python -I scripts/16_eval_target.py --features tomita3201_s0det \
      --target success --train-on stage

  # 設計 B: 単量体性そのものを的にする
  ./.venv/bin/python -I scripts/16_eval_target.py --features tomita3201_s0det \
      --target monomeric
"""
import argparse
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

# 15_target_audit.py は数字で始まるので import 文では読めない。ファイル指定で読む。
_spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts/15_target_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

# 順序尺度を回帰で解くと学習器が基準 (分類) と変わってしまい、教師のぶんと
# 学習器のぶんが混ざる。入れ子の二値に分解すれば学習器を基準と同一に保てる。
NESTED = {"stage_nested": [1, 2, 3]}

COLS = {"expressed": "Expressed", "soluble": "Soluble",
        "monomeric": "Monomeric", "cd": "CD", "nmr": "NMR"}
PAPER6 = ["AlphaFold2 pLDDT 3 recycles", "AlphaFold2 pLDDT 25 recycles",
          "ESMFold pLDDT", "MPNN Score", "AlphaFold2 PAE", "AlphaFold3 pLDDT"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def get_target(df, name):
    """(値の配列 float, 欠測でない印, 順序尺度か) を返す。"""
    if name == "success":
        return df["Experimental Success"].astype(str).str.upper().eq("TRUE") \
                 .to_numpy().astype(float), np.ones(len(df), bool), False
    if name == "stage":
        V = [{c: audit.tri(r[c]) for c in audit.CRIT} for _, r in df.iterrows()]
        s = np.array([audit.stage(v) if audit.stage(v) is not None else np.nan
                      for v in V], float)
        return s, ~np.isnan(s), True
    if name in COLS:
        raw = df[COLS[name]].astype(str).str.upper()
        have = raw.isin(["TRUE", "FALSE"]).to_numpy()
        return raw.eq("TRUE").to_numpy().astype(float), have, False
    raise ValueError(f"知らない目標: {name}")


def build_X(df, spec):
    blocks, names = [], []
    for part in spec.split(","):
        part = part.strip()
        if part == "paper6":
            blocks.append(df[PAPER6].to_numpy(float))
            names.append(("paper6", 6))
        else:
            m = np.load(ROOT / "data/features" / part / "mean.npy")
            assert len(m) == 614, f"{part}: {m.shape}"
            blocks.append(m.astype(np.float64))
            names.append((part, m.shape[1]))
    return np.hstack(blocks), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target", default="success")
    ap.add_argument("--train-on", default=None, help="既定は --target と同じ")
    ap.add_argument("--force-regression", action="store_true",
                    help="二値の教師でも回帰 (Ridge / XGBRegressor) で学習する。"
                         "順序尺度で下がったのが教師のせいか学習器のせいかの切り分け用")
    ap.add_argument("--restrict-to", default="",
                    help="この目標にデータがある設計だけを評価集団にする。"
                         "条件別の目標は「前の関門を通った設計」しか測れないので、"
                         "水準の差が目標のせいか集団の絞り込みのせいかを切り分ける")
    ap.add_argument("--drop-names", default="",
                    help="このファイルに 1 行 1 つ書いた Name の設計を、評価からも"
                         "学習からも外す。外部の道具を特徴量にしたとき、その道具の"
                         "学習データに入っていた設計を抜いて測り直すために使う")
    ap.add_argument("--save-scores", action="store_true",
                    help="研究単位 LOO で、各設計が「自分の研究を外して学習した」"
                         "ときに受け取った点数を scores.csv に残す。"
                         "別の点数と混ぜて比べるために使う")
    ap.add_argument("--out", default="", help="書き出し先 (リポジトリ相対)")
    ap.add_argument("--verify", action="store_true",
                    help="success/success のとき 0.802 (tomita3201_s0det) と照合")
    args = ap.parse_args()
    train_on = args.train_on or args.target

    import xgboost as xgb

    df = pd.read_csv(CSV)
    X_all, blocks = build_X(df, args.features)
    arts_all = df["article"].to_numpy()

    y_ev, have_ev, _ = get_target(df, args.target)
    nested = train_on in NESTED
    if nested:
        s, have_tr, _ = get_target(df, "stage")
        # 段階 >= k を 1 とする二値を、閾値ごとに作る
        y_list = [(k, (s >= k).astype(float)) for k in NESTED[train_on]]
        y_tr, ordinal = None, False
    else:
        y_tr, have_tr, ordinal = get_target(df, train_on)
    if args.force_regression:
        ordinal = True          # 教師は二値のまま、学習器だけ回帰にする

    if args.restrict_to:
        _, have_r, _ = get_target(df, args.restrict_to)
        have_ev = have_ev & have_r
        print(f"評価集団を {args.restrict_to} にデータがある設計に絞る")

    n_dropped = 0
    if args.drop_names:
        names = {ln.strip() for ln in open(ROOT / args.drop_names, encoding="utf8")
                 if ln.strip()}
        keep = ~df["Name"].astype(str).str.strip().isin(names).to_numpy()
        n_dropped = int((~keep).sum())
        have_ev = have_ev & keep
        if have_tr is not None:
            have_tr = have_tr & keep
        print(f"{args.drop_names} の {len(names)} 件のうち {n_dropped} 件を"
              f"評価からも学習からも外す")

    if nested:
        how = f"入れ子の二値 {NESTED[train_on]} に分解して分類で学習"
    elif ordinal:
        how = "回帰で学習" + (" (--force-regression)" if args.force_regression else "")
    else:
        how = "分類で学習"

    print(f"特徴量: {blocks} -> {X_all.shape[1]} 次元")
    print(f"評価する目標: {args.target}  データのある件数 {have_ev.sum()}/614")
    print(f"学習の教師  : {train_on}  データのある件数 {have_tr.sum()}/614"
          f"  ({how})")

    # 評価する研究は「そのラベルが両クラス出てくる研究」だけ
    arts = []
    for a in sorted(set(arts_all)):
        m = (arts_all == a) & have_ev
        if m.sum() >= 2 and len(set(y_ev[m])) == 2:
            arts.append(a)
        else:
            print(f"  ({a} は {args.target} が片側しか無いので評価から外す)")
    print(f"評価する研究: {len(arts)}/11\n")

    rows = []

    score_rows = {}
    for a in arts:
        te = (arts_all == a) & have_ev
        tr = (arts_all != a) & have_tr          # テスト研究は教師にも入れない
        Xtr, Xte = X_all[tr], X_all[te]
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)

        if nested:
            # 閾値ごとに基準とまったく同じ学習器を当て、ロジットを全部平均する。
            # 閾値 3 の一本だけなら基準とほぼ同じ目標になるので、
            # 差が出たらそれは閾値 1・2 が足した情報のぶんである。
            ls, bs = [], []
            for k, yk in y_list:
                lr = LogisticRegression(max_iter=5000).fit(Ztr, yk[tr])
                bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                                       eval_metric="logloss").fit(Xtr, yk[tr])
                ls.append(logit(lr.predict_proba(Zte)[:, 1]))
                bs.append(logit(bx.predict_proba(Xte)[:, 1]))
            s_lr = np.mean(ls, axis=0)
            s_bx = np.mean(bs, axis=0)
            s_av = (s_lr + s_bx) / 2
        elif ordinal:
            r = Ridge().fit(Ztr, y_tr[tr])
            g = xgb.XGBRegressor(tree_method="hist", n_jobs=16, random_state=0).fit(
                Xtr, y_tr[tr])
            # 訓練側の予測で z 化してから平均する (テスト側は使わない)
            def z(model, A, B):
                p_tr = model.predict(A)
                sd = p_tr.std()
                return (model.predict(B) - p_tr.mean()) / (sd if sd else 1.0)
            s_lr = z(r, Ztr, Zte)
            s_bx = z(g, Xtr, Xte)
            s_av = (s_lr + s_bx) / 2
        else:
            lr = LogisticRegression(max_iter=5000).fit(Ztr, y_tr[tr])
            bx = xgb.XGBClassifier(tree_method="hist", n_jobs=16, random_state=0,
                                   eval_metric="logloss").fit(Xtr, y_tr[tr])
            s_lr = logit(lr.predict_proba(Zte)[:, 1])
            s_bx = logit(bx.predict_proba(Xte)[:, 1])
            s_av = (s_lr + s_bx) / 2

        if args.save_scores:
            for nm_, arr in [("logreg", s_lr), ("xgboost", s_bx), ("logit_avg", s_av)]:
                score_rows.setdefault(nm_, {}).update(
                    zip(np.flatnonzero(te).tolist(), arr.tolist()))

        r_ = {"article": a, "n": int(te.sum()), "n_pos": int(y_ev[te].sum()),
              "n_train": int(tr.sum())}
        for nm, s in [("logreg", s_lr), ("xgboost", s_bx), ("logit_avg", s_av)]:
            r_[f"auroc_{nm}"] = roc_auc_score(y_ev[te], s)
        rows.append(r_)

    per = pd.DataFrame(rows)
    print("--- 研究ごとの AUROC ---")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    summ = {}
    print(f"\n--- まとめ (研究単位 LOO、目標 {args.target}) ---")
    print(f"{'学習器':14s} {'単純平均':>8s} {'SD':>7s} {'件数重み付け':>12s}")
    for nm in ["logreg", "xgboost", "logit_avg"]:
        c = per[f"auroc_{nm}"]
        m, s = c.mean(), c.std(ddof=1)
        w = np.average(c, weights=per["n"])
        summ[nm] = {"mean": float(m), "sd": float(s), "weighted": float(w)}
        print(f"{nm:14s} {m:8.3f} {s:7.3f} {w:12.3f}")

    if args.verify and args.target == "success" and train_on == "success":
        ref = ROOT / "flow/results/2026-12-18_flow-baseline/03_tomita3201_s0det/metrics.json"
        if ref.exists():
            r = json.loads(ref.read_text(encoding="utf8"))["summary"]["logit_avg"]
            d = abs(summ["logit_avg"]["mean"] - r["mean"])
            print(f"\n  照合: 基準線 {r['mean']:.3f} / こちら "
                  f"{summ['logit_avg']['mean']:.3f}  差 {d:.3e}  "
                  f"{'一致' if d < 1e-9 else '不一致'}")

    if args.out:
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        per.to_csv(out / "per_article.csv", index=False)
        if args.save_scores:
            idx = sorted(score_rows["logit_avg"])
            scdf = pd.DataFrame({
                "Name": df["Name"].to_numpy()[idx],
                "article": arts_all[idx],
                "y": y_ev[idx].astype(int),
                **{nm_: [score_rows[nm_][i] for i in idx]
                   for nm_ in ("logreg", "xgboost", "logit_avg")}})
            scdf.to_csv(out / "scores.csv", index=False)
            print(f"  設計ごとの点数を scores.csv に残した ({len(scdf)} 件)")
        (out / "metrics.json").write_text(json.dumps({
            "features": args.features, "target": args.target, "train_on": train_on,
            "ordinal": ordinal, "forced_regression": args.force_regression,
            "restrict_to": args.restrict_to,
            "drop_names": args.drop_names, "n_dropped": n_dropped,
            "n_eval": int(have_ev.sum()),
            "n_train_available": int(have_tr.sum()), "articles": arts,
            "n_dims": int(X_all.shape[1]), "blocks": blocks, "summary": summ,
        }, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\n-> {out}")


if __name__ == "__main__":
    main()
