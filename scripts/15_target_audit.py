"""目標として使える列の棚卸し。

Garcia らの CSV には、4 条件の内訳 (Expressed / Soluble / CD / Monomeric) が
そのまま入っている。`Experimental Success` はその AND である。
内訳を目標に使えるかどうかを決めるために、次の 3 つを確かめる。

  1. 欠測が「段階構造」になっているか
     発現で落ちた設計は可溶性を測らない、可溶性で落ちた設計は SEC も CD も
     測らない、という順番なら、欠測は「測っていない」ではなく「そこで落ちた」
     と読める。そうなら 4 段階の順序尺度が作れる。

  2. 欠測が研究ごとに偏っていないか
     SEC をやった論文が 2 本だけ、というような偏りがあると、
     研究単位 leave-one-out が壊れる。ここが成立しないと条件別の目標は使えない。

  3. Experimental Success が本当に 4 条件の AND か

使い方
------
  python3 scripts/15_target_audit.py
"""
import collections
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

CRIT = ["Expressed", "Soluble", "Monomeric", "CD"]   # 段階の順
EXTRA = ["NMR"]


def tri(v):
    """TRUE -> True, FALSE -> False, 空 -> None

    csv.DictReader は文字列を返すが、pandas.read_csv は TRUE/FALSE を bool に、
    空欄を NaN にして返す。16_eval_target.py は pandas 側から呼ぶので両方受ける。
    """
    if isinstance(v, bool):
        return v
    if v is None or (isinstance(v, float) and v != v):     # None / NaN
        return None
    v = str(v).strip().upper()
    return True if v == "TRUE" else False if v == "FALSE" else None


def stage(v):
    """4 段階の順序尺度。決められないときは None。

    0 発現せず / 1 発現したが不溶 / 2 可溶だが単量体か CD で落ちる / 3 成功
    欠測が段階構造になっていること (前の段階で落ちた設計は次を測らない) は
    main() の出力で確認できる。
    """
    if v["Expressed"] is False:
        return 0
    if v["Soluble"] is False:
        return 1
    if v["Expressed"] is None or v["Soluble"] is None:
        return None                       # 前段が不明なので決められない
    if v["Monomeric"] is False or v["CD"] is False:
        return 2
    if v["Monomeric"] is True and v["CD"] is True:
        return 3
    return None                           # 可溶までは確実、その先が不明


def bar(n, total, width=28):
    k = 0 if total == 0 else round(width * n / total)
    return "#" * k + "." * (width - k)


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf8")))
    n = len(rows)
    print(f"{CSV.relative_to(ROOT)}  {n} 件\n")

    V = [{c: tri(r[c]) for c in CRIT + EXTRA + ["Experimental Success"]} for r in rows]
    arts = [r["article"] for r in rows]

    # ---- 3. AND になっているか ----------------------------------------
    print("=" * 74)
    print("3. Experimental Success は 4 条件の AND か")
    print("=" * 74)
    mism, and_true = [], 0
    for i, v in enumerate(V):
        allv = [v[c] for c in CRIT]
        pred = all(x is True for x in allv)       # 欠測は失敗扱い
        if pred:
            and_true += 1
        if pred != v["Experimental Success"]:
            mism.append(i)
    print(f"  4 条件すべて TRUE: {and_true} 件 / Experimental Success TRUE: "
          f"{sum(1 for v in V if v['Experimental Success'])} 件")
    print(f"  食い違い: {len(mism)} 件" + (f"  先頭: {mism[:5]}" if mism else "  → 完全に一致"))
    if mism:
        print("  食い違いの中身 (先頭 10 件)")
        for i in mism[:10]:
            print(f"    {rows[i]['Name'][:26]:28s} "
                  + "  ".join(f"{c}={str(V[i][c]):5s}" for c in CRIT)
                  + f"  success={V[i]['Experimental Success']}")

    # ---- 1. 欠測は段階構造か -------------------------------------------
    print()
    print("=" * 74)
    print("1. 欠測は段階構造か (前の段階で落ちた設計は、次を測らないはず)")
    print("=" * 74)
    for prev, nxt in [("Expressed", "Soluble"), ("Soluble", "Monomeric"),
                      ("Soluble", "CD")]:
        print(f"\n  {prev} の値ごとに見た {nxt} の内訳")
        tab = collections.Counter(
            (str(v[prev]), "欠測" if v[nxt] is None else str(v[nxt])) for v in V)
        for pv in ["True", "False", "None"]:
            sub = {k[1]: c for k, c in tab.items() if k[0] == pv}
            if not sub:
                continue
            tot = sum(sub.values())
            label = {"True": "TRUE ", "False": "FALSE", "None": "欠測 "}[pv]
            parts = "  ".join(f"{k}={v}" for k, v in sorted(sub.items()))
            print(f"    {prev}={label} ({tot:3d} 件)  ->  {parts}")
            miss = sub.get("欠測", 0)
            print(f"        {nxt} が欠測: {miss:3d}/{tot:3d} "
                  f"({100 * miss / tot:5.1f}%)  {bar(miss, tot)}")

    # ---- 段階の分布 -----------------------------------------------------
    print()
    print("=" * 74)
    print("段階 (0=発現せず / 1=発現したが不溶 / 2=可溶だが単量体か CD で落ちる / 3=成功)")
    print("=" * 74)

    st = [stage(v) for v in V]
    cnt = collections.Counter(st)
    for s in [0, 1, 2, 3, None]:
        c = cnt.get(s, 0)
        nm = "決められない" if s is None else f"段階 {s}"
        print(f"  {nm:14s} {c:4d} 件 ({100 * c / n:5.1f}%)  {bar(c, n)}")
    ok = n - cnt.get(None, 0)
    print(f"\n  段階が決まる設計: {ok}/{n} ({100 * ok / n:.1f}%)")
    s3 = cnt.get(3, 0)
    print(f"  段階 3 = {s3} 件 / Experimental Success TRUE = "
          f"{sum(1 for v in V if v['Experimental Success'])} 件")

    # ---- 2. 研究ごとの被覆 ---------------------------------------------
    print()
    print("=" * 74)
    print("2. 研究 × 条件の被覆 (データのある件数 / その研究の件数、括弧内は TRUE 数)")
    print("=" * 74)
    order = sorted(set(arts))
    hdr = "".join(f"{c[:9]:>14s}" for c in CRIT + EXTRA)
    print(f"  {'研究':14s}{'件数':>5s}{hdr}{'段階可':>8s}")
    for a in order:
        idx = [i for i in range(n) if arts[i] == a]
        line = f"  {a:14s}{len(idx):5d}"
        for c in CRIT + EXTRA:
            have = sum(1 for i in idx if V[i][c] is not None)
            tr = sum(1 for i in idx if V[i][c] is True)
            line += f"{have:7d}({tr:3d}){'':1s}"
        line += f"{sum(1 for i in idx if st[i] is not None):8d}"
        print(line)

    print()
    print("  条件ごとの、データのある研究数 (その研究の 5 割以上に値がある研究)")
    for c in CRIT + EXTRA:
        good = []
        for a in order:
            idx = [i for i in range(n) if arts[i] == a]
            have = sum(1 for i in idx if V[i][c] is not None)
            if have >= 0.5 * len(idx):
                good.append(a)
        # 両方のクラスが出てくる研究の数 (AUROC が計算できる条件)
        usable = []
        for a in order:
            idx = [i for i in range(n) if arts[i] == a and V[i][c] is not None]
            vals = {V[i][c] for i in idx}
            if len(vals) == 2:
                usable.append(a)
        print(f"    {c:12s} 5 割以上 {len(good):2d}/11 研究、"
              f"<b>AUROC が計算できる (両クラスある) {len(usable):2d}/11 研究</b>"
              .replace("<b>", "").replace("</b>", ""))
        print(f"      {', '.join(usable) if usable else '(無し)'}")


if __name__ == "__main__":
    main()
