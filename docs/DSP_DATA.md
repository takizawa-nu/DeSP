# Garcia SI データ本体の取得記録

- 取得日: 2026-12-16
- 取得者: daina @ `fuwa`
- この文書は実測値のみを記載する。確認できなかったことは「不明」と書く。

---

## 1. 出典

| 項目 | 値 |
|---|---|
| 論文 | Garcia et al. "Evaluating zero-shot prediction of monomeric protein design success by AlphaFold, ESMFold, and ProteinMPNN" |
| 誌名 | Protein Science 35, e70453 (2026) |
| DOI | `10.1002/pro.70453` |
| PMID / PMCID | 41556605 / PMC12817478 |
| プレプリント | bioRxiv `10.1101/2025.07.29.667290` |
| ライセンス | **CC BY** (Europe PMC API の `license: cc by`, `isOpenAccess: Y` で確認) |

CC BY なので再配布・改変とも可能。出典表示が要る。

## 2. 取得したファイル

`/mnt/hdd/daina/dsp/data/raw/garcia_si/`

| ファイル | サイズ | sha256 | 中身 |
|---|---|---|---|
| `PRO-35-e70453-s002.csv` | 150,634 B | `68a6bf76dd0ea6387e597bbd4de234d4b9fc7bc2162c569e12187f2158df5d48` | **614 件のデータ本体** |
| `PRO-35-e70453-s001.docx` | 2,178,811 B | `fcdbb4ebf383cd5b4c4d562373c61703b219bb1eb1438b15f7de38d225aabfdf` | 補足図 S1〜 (図 9 点を含む) |

注: `data/` は `.gitignore` で丸ごと除外しているので、この 2 ファイルは git の
管理下に無い。再取得できるよう上に sha256 を残している。

### 取得経路について (再取得する人への注意)

ファイル名は PMC の記事ページから判明する (`/articles/instance/12817478/bin/...`)
が、**スクリプトからの直接ダウンロードは通らなかった**:

| 経路 | 結果 |
|---|---|
| PMC `/articles/instance/12817478/bin/*` | HTTP 200 だが中身は "Preparing to download ..." の proof-of-work 中継ページ (1,816 B の HTML) |
| Wiley `action/downloadSupplement` | HTTP 403 (Cloudflare challenge) |
| Europe PMC `rest/PMC12817478/supplementaryFiles` | HTTP 503 → 500 |
| NCBI OA API `pmc/utils/oa/oa.fcgi` | HTTP 404 (旧エンドポイント) |

結局、**ブラウザで手動ダウンロードしたものを使った**。自動化したい場合は
Europe PMC の `supplementaryFiles` エンドポイントが本来の筋だが、取得時は
サーバ側が 500 を返していた。時間を空ければ通るかもしれない (未確認)。

## 3. CSV のスキーマ (実測)

**shape: (614, 20)** — 1 ヘッダ + 614 行。`Name` と `sequence` に重複なし。

| 列 | dtype | 欠損 | 内容 |
|---|---|---|---|
| `Name` | str | 0 | 設計名 (例 `Fd_5S_1`) |
| `sequence` | str | 0 | アミノ酸配列。`Sequence Length` と完全一致 (不一致 0 件) |
| `Sequence Length` | int64 | 0 | 58〜193、中央値 99、平均 100.2 |
| `Expressed` | bool/NA | 17 | 発現したか |
| `Soluble` | bool/NA | 73 | 可溶か |
| `CD` | bool/NA | 209 | CD で二次構造が確認できたか |
| `Monomeric` | bool/NA | 188 | 単量体か |
| `NMR` | bool/NA | 472 | NMR 測定の結果 (True 87 / False 55) |
| `Fold` | str | 0 | トポロジ名。**53 種** |
| `article` | str | 0 | 出典論文 (11 本) |
| `pdb` | bool | 0 | 構造が解かれているか。**True 44 件** |
| **`Experimental Success`** | bool | 0 | **目的変数。True 269 / False 345 = 43.8%** |
| `Predicted Success` | bool/NA | 44 | 論文側の予測 (二値) |
| `Predicted Probability` | float64 | 44 | 論文側の予測確率 |
| `AlphaFold2 pLDDT 3 recycles` | float64 | 0 | |
| `AlphaFold2 pLDDT 25 recycles` | float64 | 0 | |
| `ESMFold pLDDT` | float64 | 0 | |
| `MPNN Score` | float64 | 0 | |
| `AlphaFold2 PAE` | float64 | 0 | |
| `AlphaFold3 pLDDT` | float64 | 0 | |

### 気づいた点

- 成功率 269/614 = **43.8%**。論文本文の「約 43%」と一致する。
- `pdb == True` の 44 件と、`Predicted Success` / `Predicted Probability` の
  欠損 44 件が**件数として一致する**。論文が「AlphaFold の評価を歪めないため
  構造が解かれている 44 件を除いた」と述べているのと符合する。
  ただし両者が同一の 44 件かどうかは行単位で突き合わせていない (**未確認**)。
- 真偽値の列は CSV 上 `TRUE`/`FALSE`/空欄で、pandas では空欄がある列は
  `object` になる。bool として使うなら明示的に変換が要る。
- 欠損は「測定していない」の意味と思われる (例: 発現しなかった設計は CD を
  測りようがない)。**欠損を False と読み替えてよいかは論文本文で要確認。**

### 出典論文の内訳 (実測)

| article | n | 成功 | 成功率 |
|---|---|---|---|
| Koepnick_2019 | 172 | 56 | 0.326 |
| Koga_2021 | 89 | 44 | 0.494 |
| Minami_2021 | 60 | 34 | 0.567 |
| Marcos_2017 | 52 | 46 | 0.885 |
| Lin_2015 | 48 | 23 | 0.479 |
| Dou_2018 | 47 | 10 | 0.213 |
| Koga_2012 | 47 | 15 | 0.319 |
| Sakuma_2021 | 40 | 27 | 0.675 |
| Jacobs_2016 | 22 | 8 | 0.364 |
| Huang_2016 | 20 | 4 | 0.200 |
| Marcos_2018 | 17 | 2 | 0.118 |
| **計** | **614** | **269** | **0.438** |

論文ごとに成功率が 0.118〜0.885 と大きく違う。**交差検証を無作為分割でやると
article がリークする恐れがある**。論文が article 単位の ROC も出していること
(補足図 S3) からも、leave-one-article-out を検討する価値がある。

## 4. これで何ができるようになったか

- 614 件の**配列と目的変数が手元に揃った**。冨田さんの特徴量が無くても、
  配列だけを入力とするモデル (ESM C 300M/600M の埋め込み等) は今すぐ動かせる。
- 構造ベースの特徴量 (残基ごと pLDDT, ProteinMPNN `h_V`, ESMFold2 `single_states`)
  は、依然として構造 (PDB) か ESMFold2 の実行が要る。SI には構造は入っていない。
- ベースラインとして使える既成の数値が 6 列ある
  (AlphaFold2 pLDDT ×2, ESMFold pLDDT, MPNN Score, AF2 PAE, AF3 pLDDT)。
  **自分の実装の AUROC は、まずこの 6 列の単独 AUROC と比べるべき。**

## 5. 再現コマンド

```bash
cd /mnt/hdd/daina/dsp
sha256sum data/raw/garcia_si/PRO-35-e70453-s002.csv
./.venv/bin/python -I -c "
import pandas as pd
df = pd.read_csv('data/raw/garcia_si/PRO-35-e70453-s002.csv')
print(df.shape, (df['Experimental Success']==True).sum())"
```
