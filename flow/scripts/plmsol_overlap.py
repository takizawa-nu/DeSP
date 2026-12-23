#!/usr/bin/env python3
"""614 設計が PLM_Sol の学習データ (UESolDS) に入っていないかを調べる。

なぜ要るのか:
  PLM_Sol の UESolDS は「PDB (2023 年 3 月版) で大腸菌を発現宿主とする配列」を
  まとめて Sol (可溶) として取り込んでいる。手元の CSV には pdb 列が TRUE の設計が
  44 本あり、44 本とも成功、43/44 が可溶、不溶側は 0 本。
  この 44 本か近縁が学習データに Sol として入っていると、PLM_Sol の予測は
  成功側だけを言い当てることになり、AUROC を実力以上に押し上げる。

やり方:
  1. 配列そのものの一致を見る (完全一致)
  2. 6 残基の連なり (6-mer) をどれだけ共有するかで候補を絞る
     -- 無関係な配列が 6-mer を共有することはめったにない。
        逆に、ほぼ同一の配列なら 6-mer の大半を共有する。
  3. 共有率が閾値を超えた組だけ Smith-Waterman で並べ、同一率と被覆率を出す

使い方:
  python3 flow/scripts/plmsol_overlap.py \
      --fasta-dir /home/a958995/ext/plmsol_src/Violet969-PLM_Sol-3589a95/embedding_dataset \
      --out flow/results/2026-12-23_plmsol/overlap.json
"""
import argparse
import collections
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

K = 6                 # 連なりの長さ
CAND_FRAC = 0.05      # 問い合わせ側の 6-mer のこの割合を共有したら並べてみる
AA = "ARNDCQEGHILKMFPSTWYVBZX*"

# BLOSUM62 (AA の並びに対応する 24x24。空白区切り)
_B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
-4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
"""


def blosum62():
    """BLOSUM62 を 128x128 の表にして返す (文字コードで引けるようにする)。"""
    vals = [[int(x) for x in r.split()]
            for r in _B62.strip().split("\n")]
    m = np.array(vals, dtype=np.int32)
    assert m.shape == (len(AA), len(AA)), m.shape
    tab = np.full((128, 128), -4, dtype=np.int32)
    for i, a in enumerate(AA):
        for j, b in enumerate(AA):
            tab[ord(a), ord(b)] = m[i, j]
    return tab


B62 = blosum62()
GAP_OPEN, GAP_EXT = -11, -1


def smith_waterman(q, t):
    """局所整列を取り、(同一残基数, 整列長, スコア) を返す。アフィンギャップ。"""
    qa = np.frombuffer(q.encode(), dtype=np.uint8).astype(np.int32)
    ta = np.frombuffer(t.encode(), dtype=np.uint8).astype(np.int32)
    n, m = len(qa), len(ta)
    sub = B62[qa[:, None], ta[None, :]]          # (n, m) の置換スコア

    H = np.zeros((n + 1, m + 1), dtype=np.int32)  # 最良
    E = np.full((n + 1, m + 1), -10 ** 6, np.int32)  # t 側にギャップ
    F = np.full((n + 1, m + 1), -10 ** 6, np.int32)  # q 側にギャップ
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)    # 0 終端 1 斜め 2 上 3 左

    best, bi, bj = 0, 0, 0
    for i in range(1, n + 1):
        Hp, Ep = H[i - 1], E[i - 1]
        # 上から来るギャップ (列ごとに独立なので一括で出せる)
        E[i] = np.maximum(Hp + GAP_OPEN, Ep + GAP_EXT)
        Hi, Fi, Pi = H[i], F[i], ptr[i]
        diag = Hp[:-1] + sub[i - 1]
        Ei = E[i]
        f = -10 ** 6
        for j in range(1, m + 1):
            f = max(Hi[j - 1] + GAP_OPEN, f + GAP_EXT)   # 左から来るギャップ
            Fi[j] = f
            d = diag[j - 1]
            v = d
            p = 1
            if Ei[j] > v:
                v, p = Ei[j], 2
            if f > v:
                v, p = f, 3
            if v <= 0:
                v, p = 0, 0
            Hi[j] = v
            Pi[j] = p
            if v > best:
                best, bi, bj = v, i, j

    # 逆にたどって同一残基数を数える
    ident = alen = 0
    i, j = bi, bj
    while i > 0 and j > 0 and ptr[i, j] != 0:
        p = ptr[i, j]
        if p == 1:
            ident += int(q[i - 1] == t[j - 1])
            alen += 1
            i, j = i - 1, j - 1
        elif p == 2:
            alen += 1
            i -= 1
        else:
            alen += 1
            j -= 1
    return ident, alen, int(best)


def read_fasta(path):
    name, buf = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(buf)
                name, buf = line[1:], []
            elif line:
                buf.append(line)
    if name is not None:
        yield name, "".join(buf)


def kmers(s, k=K):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta-dir", required=True,
                    help="PLM_Sol の embedding_dataset ディレクトリ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand-frac", type=float, default=CAND_FRAC)
    ap.add_argument("--max-align", type=int, default=40,
                    help="1 設計あたり並べる候補の上限")
    args = ap.parse_args()

    # --- 問い合わせ側: 614 設計 ---
    rows = list(csv.DictReader(open(CSV)))
    qs = [r["sequence"].strip().upper() for r in rows]
    qname = [r["Name"].strip() for r in rows]
    tf = lambda v: {"TRUE": 1, "FALSE": 0}.get((v or "").strip().upper())
    q_succ = [tf(r["Experimental Success"]) for r in rows]
    q_sol = [tf(r["Soluble"]) for r in rows]
    q_pdb = [tf(r["pdb"]) for r in rows]
    print(f"問い合わせ: {len(qs)} 設計 (pdb=TRUE が {sum(1 for v in q_pdb if v == 1)} 本)",
          file=sys.stderr)

    # 6-mer -> その連なりを持つ設計の番号
    index = collections.defaultdict(list)
    q_nk = []
    for i, s in enumerate(qs):
        ks = kmers(s)
        q_nk.append(len(ks))
        for km in ks:
            index[km].append(i)
    print(f"問い合わせ側の相異なる 6-mer: {len(index)}", file=sys.stderr)

    exact = {s: i for i, s in enumerate(qs)}

    # --- 照合先: UESolDS の 3 分割を 1 回ずつ流す ---
    fdir = pathlib.Path(args.fasta_dir)
    files = [("train", fdir / "Train_dataset.fasta"),
             ("validation", fdir / "validation_dataset.fasta"),
             ("test", fdir / "test_dataset.fasta")]

    shared = collections.defaultdict(int)       # (設計番号, 相手の鍵) -> 共有数
    tseq = {}
    exact_hits = []
    n_target = 0
    for split, path in files:
        if not path.exists():
            sys.exit(f"見つからない: {path}")
        for head, seq in read_fasta(path):
            n_target += 1
            seq = seq.upper()
            label = head.split()[-1]            # A-1 が可溶 / A-0 が不溶
            key = (split, head.split()[0], label)
            if seq in exact:
                exact_hits.append({"design": qname[exact[seq]], "split": split,
                                   "target": head.split()[0], "label": label})
            hit = collections.Counter()
            for i in range(len(seq) - K + 1):
                for qi in index.get(seq[i:i + K], ()):
                    hit[qi] += 1
            for qi, c in hit.items():
                if c >= args.cand_frac * q_nk[qi]:
                    shared[(qi, key)] = c
                    tseq[key] = seq
        print(f"  {split}: 流し終えた (累計 {n_target})", file=sys.stderr)

    # --- 候補を並べる ---
    by_q = collections.defaultdict(list)
    for (qi, key), c in shared.items():
        by_q[qi].append((c, key))

    results = []
    for qi, lst in sorted(by_q.items()):
        lst.sort(reverse=True, key=lambda x: x[0])
        best = None
        for c, key in lst[:args.max_align]:
            t = tseq[key]
            ident, alen, score = smith_waterman(qs[qi], t)
            pid = ident / alen if alen else 0.0
            cov = alen / len(qs[qi])
            cand = {"split": key[0], "target": key[1], "label": key[2],
                    "shared_kmer": c, "identity": round(pid, 4),
                    "coverage": round(cov, 4), "score": score,
                    "target_len": len(t)}
            if best is None or (pid * cov) > (best["identity"] * best["coverage"]):
                best = cand
        results.append({"idx": qi, "design": qname[qi], "len": len(qs[qi]),
                        "success": q_succ[qi], "soluble": q_sol[qi],
                        "pdb": q_pdb[qi], "n_candidates": len(lst), "best": best})

    # --- まとめ ---
    def flagged(th_id, th_cov):
        return [r for r in results
                if r["best"] and r["best"]["identity"] >= th_id
                and r["best"]["coverage"] >= th_cov]

    summary = {
        "n_designs": len(qs),
        "n_targets": n_target,
        "k": K,
        "cand_frac": args.cand_frac,
        "n_exact": len(exact_hits),
        "exact_hits": exact_hits[:50],
        "n_with_candidate": len(results),
        "n_id25_cov70": len(flagged(0.25, 0.70)),
        "n_id75_cov70": len(flagged(0.75, 0.70)),
        "n_id90_cov70": len(flagged(0.90, 0.70)),
        "flagged_id75": [
            {"design": r["design"], "pdb": r["pdb"], "success": r["success"],
             "soluble": r["soluble"], **r["best"]}
            for r in flagged(0.75, 0.70)],
        "per_design": results,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    print(f"\n照合先 {n_target} 本")
    print(f"完全一致                       {len(exact_hits)}")
    print(f"候補が 1 つでもあった設計       {len(results)} / {len(qs)}")
    print(f"同一率 25% 以上 かつ 被覆 70% 以上  {summary['n_id25_cov70']}")
    print(f"同一率 75% 以上 かつ 被覆 70% 以上  {summary['n_id75_cov70']}")
    print(f"同一率 90% 以上 かつ 被覆 70% 以上  {summary['n_id90_cov70']}")
    if summary["flagged_id75"]:
        print("\n同一率 75% 以上の設計:")
        for f in summary["flagged_id75"][:40]:
            print(f"  {f['design']:22s} pdb={f['pdb']} 成功={f['success']} "
                  f"可溶={f['soluble']} -> {f['split']}/{f['target']} {f['label']} "
                  f"同一率 {f['identity']:.2f} 被覆 {f['coverage']:.2f}")
    print(f"\n書き出し: {out}")


if __name__ == "__main__":
    main()
