# 引き継ぎ元の棚卸し

- 調査日: 2026-12-16
- 調査者: daina (uid=1003) @ `fuwa`
- 調査対象 (指示された場所): `/mnt/hdd/tomita/seq_struct_consistent_IF_model`
- 方針: **読み取りのみ。書き込みもコピーも一切していない。**

---

## 結論 (先に書く)

**`/mnt/hdd/tomita` はこの計算機 (fuwa) に存在しない。**
パーミッションで弾かれたのではなく、パスそのものが無い。

```
$ ls -la /mnt/hdd/tomita/
ls: cannot access '/mnt/hdd/tomita/': No such file or directory

$ ls -la /mnt/hdd/tomita/seq_struct_consistent_IF_model/
ls: cannot access '/mnt/hdd/tomita/seq_struct_consistent_IF_model/': No such file or directory
```

さらに **`tomita` というユーザ自体がこのホストに存在しない。**

```
$ getent passwd tomita
(出力なし)

$ getent passwd | awk -F: '$3>=1000 && $3<65534 {print $1" uid="$3" home="$6}'
fuwa uid=1000 home=/home/fuwa
chikenji uid=1001 home=/home/chikenji
morishita uid=1002 home=/home/morishita
daina uid=1003 home=/mnt/hdd/daina
claude_morishita uid=1004 home=/mnt/hdd/claude_morishita
```

したがって、以下の項目 2〜7 (data/ のファイル一覧、.npy の shape、
`success_pdbs_esmfold2/`、残基レベル表現、`models_base/`、`scripts/`) は
**調査対象が存在しないため、何も確認できていない。「無い」のではなく「このホストでは
確かめようがない」**。どれも推測で埋めていない。

---

## 1. そもそも読めるか

| 確認 | 結果 |
|---|---|
| `/mnt/hdd/tomita` | 存在しない (No such file or directory) |
| `/home/tomita` | 存在しない |
| ユーザ `tomita` | `/etc/passwd` に無い |
| ネットワークマウント (NFS/CIFS/sshfs) | **無い**。`mount` にも `/etc/fstab` にもローカルディスクのみ |

### `/mnt/hdd` 直下の実際の中身

```
drwxr-xr-x  8 fuwa             fuwa             AF2rank
drwxrwxrwx  3 root             root             RFdiffusion_All_Atom
drwxrwxrwx  4 root             root             alphafold3
drwxr-x--- 31 claude_morishita claude_morishita claude_morishita
drwxr-xr-x 27 daina            daina            daina
-rw-r--r--  1 fuwa             fuwa             environment.yml
drwxr-xr-x  8 root             root             fuwa
drwxrwxrwx  9 root             root             gromacs
drwxr-xr-x  2 root             root             koyama
drwxrwxr-x  6 fuwa             fuwa             localcolabfold
drwx------  2 root             root             lost+found
drwxr-xr-x  5 morishita        morishita        morishita
drwxr-xr-x  9 fuwa             fuwa             nozoe
drwxr-xr-x  2 root             root             terada
```

`tomita` に相当するディレクトリは無い。`koyama` と `terada` は空の
プレースホルダ (root 所有、中身なし)。

### 他ユーザのディレクトリの読み取り可否 (念のため)

| パス | daina から |
|---|---|
| `/mnt/hdd/morishita` | 読める |
| `/mnt/hdd/nozoe` | 読める |
| `/mnt/hdd/fuwa`, `/home/fuwa` | 読める |
| `/mnt/hdd/koyama`, `/mnt/hdd/terada` | 読める (空) |
| `/mnt/hdd2/claude` | 読める |
| `/home/chikenji` | 読める |
| `/mnt/hdd/claude_morishita` | **読めない** (Permission denied) |
| `/home/morishita` | **読めない** (Permission denied) |

読めない 2 つは morishita さん関連であり、冨田さんのものではない。

---

## 2〜3. 5 つのデータファイルと .npy の shape

ファイル名でファイルシステム全体 (読める範囲) を検索した。**1 つも見つからない。**

```
$ find /mnt /home -name "success_esmfold2_plddt.csv"      → 0 件
$ find /mnt /home -name "success_esmc6b_mean.npy"         → 0 件
$ find /mnt /home -name "success_mpnn_enc_mean_ef2.npy"   → 0 件
$ find /mnt /home -name "success_mpnn_dec_mean_ef2.npy"   → 0 件
$ find /mnt /home -name "success_ef2_conf_single_mean.npy"→ 0 件
$ find /mnt /home -name "feature_manifest.json"           → 0 件
$ find /mnt/hdd /mnt/hdd2 /home -maxdepth 7 -name "success_*" → 0 件
```

**よって shape も dtype も 614 行かどうかも不明。** ヘッダだけ読む方法
(`numpy.lib.format.read_magic` + `read_array_header_1_0`) は用意できているが、
読む対象のファイルが無い。

---

## 4. `data/success_pdbs_esmfold2/` と PDB の B-factor

```
$ find /mnt/hdd /mnt/hdd2 /home -maxdepth 6 -iname '*success_pdbs*'  → 0 件
```

**存在しない。PDB が何個あるかも、B-factor 列に残基ごとの pLDDT が
入っているかも、確認できていない。**

ただし、もし PDB が手に入れば読み出し側の準備はできている:
この環境には `biotite` 1.8.0 と `biopython` 1.88 があるので、
追加インストール無しで B-factor 列を残基ごとに取り出せる (§DSP_ENV.md 参照)。

---

## 5. 残基レベル (per-residue) の表現 — 本研究の生命線

`*_per_residue*` / `*_tokens*` / `*_reps*` / `success_*` といった名前で
読める範囲を探したが **該当なし**。ESM C 6B の `n_res × 2560`、
ESMFold2 `single_states` の `n_res × 384`、ProteinMPNN `h_V` の `n_res × 128`
のいずれについても、**この計算機上に保存されているかどうかは確認できていない。**

重要なのは次の点である: **「保存されていない」と断定したのではなく、
「冨田さんのディレクトリに到達できていないので、残基平均 (614, d) すら
現物を見ていない」** ということ。引き継ぎ元のデータは 1 バイトもこの
ホスト上で確認できていない。

### 残基レベル表現が手に入らなかった場合に、この環境で自前で作れるか

(いずれも未検証の見通しであり、実測ではない)

| 表現 | 自前計算の可否の見通し |
|---|---|
| 残基ごとの pLDDT | PDB の B-factor 列があれば即座に取れる。PDB が無くても ESMFold2 を回せば出るが、ESMFold2 の重みはキャッシュに無い (要ダウンロード) |
| ESMFold2 `single_states` (n_res × 384) | ESMFold2 を自前で回す必要。重み未取得。VRAM 10 GiB で短鎖なら回る見込みだが未検証 |
| ProteinMPNN `h_V` (n_res × 128) | **コードと重みはローカルにある** (`/mnt/hdd/daina/ProteinMPNN`, 180 MB, `vanilla_model_weights` / `soluble_model_weights` / `ca_model_weights` に `v_48_002/010/020.pt`)。構造 (PDB) さえあればエンコーダ出力は取れる見込み |
| ESM C 6B 残基ごと (n_res × 2560) | 重みがキャッシュに無く、かつ VRAM 10 GiB には fp16 でも載らない (約 12 GB)。**最も難しい** |

ただしどれも「614 件の配列」そのものが無ければ始まらない (次項)。

---

## 6. `models_base/` と `feature_manifest.json`

`models_base/` に到達できないため **中身一覧は不明**。
`feature_manifest.json` もファイルシステム全体の検索で 0 件であり、**全文を記録できていない。**

---

## 7. `scripts/` のファイル名一覧

到達できないため **不明**。指定された 6 本を名前で全体検索したが 0 件:

```
87_fold_success_esmfold2.py   → 無し
91_esmc6b_mean_embed.py       → 無し
161_mpnn_on_ef2.py            → 無し
142_esmfold2_trunk_reps.py    → 無し
163_base_ef2_full.py          → 無し
151_save_base_models.py       → 無し
```

---

## 8. Garcia 論文 Supporting Information の CSV (614 行のデータ本体)

`/mnt/hdd/tomita` 以下を探す指示だったが対象が無いため、**読める範囲の
ファイルシステム全体**に広げて探した。

### 方法

読める領域 (`/mnt/hdd/daina`, `/mnt/hdd/morishita`, `/mnt/hdd/koyama`,
`/mnt/hdd/terada`, `/mnt/hdd/nozoe`, `/mnt/hdd/fuwa`, `/mnt/hdd2/claude`,
`/home/fuwa`, `/home/chikenji`, `/home/daina`) から 2 KB〜50 MB の `.csv` を
全部列挙し (7,300 件)、行数 600〜630 のものだけ抜き出した。

### 結果: 4 件ヒットしたが、**どれも Garcia のデータではない**

| 行数 | パス | 正体 |
|---|---|---|
| 602 | `/mnt/hdd/daina/swat/.venv/.../statsmodels/datasets/fair/fair_pt.csv` | statsmodels 同梱のサンプルデータ |
| 601 | `/mnt/hdd/daina/swat/.venv/.../statsmodels/multivariate/tests/results/mvreg.csv` | statsmodels のテストデータ |
| 613 | `/mnt/hdd/morishita/pepmlm_pplm/result/20260514_6XI7/20260514_6XI7.csv` | 列は `iteration,sample_idx,peptide,affinity,kept,gibbs_steps,temperature,epoch,mlm_loss`。ペプチド設計の別研究 |
| 628 | `/mnt/hdd/nozoe/boltz2/.../msa/N..21_295_sample1_1.csv` | Boltz の MSA 中間ファイル |

`*garcia*` / `*de_novo*` / `*denovo*` / `*protein_science*` の名前でも
関係するものは出てこなかった (出たのは boltzgen のサンプル名など無関係なもののみ)。
`.xlsx` / `.tsv` でも該当なし。

**結論: 614 件のデータ本体はこの計算機のどこにも落ちていない。**
論文の Supporting Information から自分で取得するところから始まる。

> **追記 (2026-12-16): 取得済み。** Protein Science の SI から 614 行の CSV を
> 入手し `data/raw/garcia_si/PRO-35-e70453-s002.csv` に置いた。出典・sha256・
> 列ごとのスキーマは `DSP_DATA.md` を参照。この項の「無い」はもう当てはまらない。

---

## 9. モデルキャッシュ

| 確認対象 | 結果 |
|---|---|
| `/mnt/hdd/esmfold/models_cache` | **存在しない** (`/mnt/hdd/esmfold` 自体が無い) |
| `biohub/ESMFold2-Fast` の重み | **キャッシュに無い** |
| ESM C 6B の重み | **キャッシュに無い** |
| `/home/tomita/miniconda3/envs/proteinttt` | **存在しない** (`/home/tomita` が無い)。`*proteinttt*` で全体検索しても 0 件 |

daina の HF キャッシュ (`/mnt/hdd/daina/.cache/huggingface/hub`) にあるのは:

```
374M  datasets--boltzgen--inference-data
1.2G  models--facebook--esm2_t30_150M_UR50D
1.3G  models--biohub--ESMC-300M
2.2G  models--biohub--ESMC-600M
4.9G  models--facebook--esm2_t33_650M_UR50D
5.2G  models--biohub--esm3-sm-open-v1
5.6G  models--boltzgen--boltzgen-1
```

ESM C は 300M と 600M はあるが **6B は無い**。

`*esmfold*` で読める範囲を全検索して出たのは
`/mnt/hdd/fuwa/Proteina-Complexa/script_utils/download/download_esmfold_model.py`
(ダウンロード用スクリプト) 1 本のみで、重みファイルは無い。

ローカルにある関連資産で使えそうなもの:
- **ProteinMPNN**: `/mnt/hdd/daina/ProteinMPNN` (180 MB、コード + 3 種の重み)。読める。
- ESM-IF1: `/mnt/hdd/daina/.cache/torch/hub/checkpoints/esm_if1_gvp4_t16_142M_UR50.pt`
- ESM2 650M / 150M, ESMC 300M/600M, ESM3-open

---

## 10. この棚卸しから言えること

1. 引き継ぎの前提 (冨田さんの 3,201 次元の特徴量、AUROC 0.817 の実装) は、
   **この計算機からは一切参照できない**。別の計算機にあるか、冨田さんの手元にある。
2. したがって次にすべきは、計算ではなく **確認と依頼**:
   - 冨田さんのデータが実際にどの計算機のどのパスにあるのかを聞く
   - このホスト (fuwa) に置いてもらう / 転送してもらう許可と経路を決める
   - 特に **残基レベルの表現が保存されているか** を本人に直接確認する
     (本研究の 1 つ目の柱がそこに乗るため。保存されていなければ、
     PDB からの再計算か、ESMFold2 の再実行が必要になる)
3. 仮に全部自前で作り直す場合、**ESM C 6B がこの GPU (10 GiB) に載らない**ことが
   最大の制約になる。代替案は DSP_ENV.md § 2 に列挙した。
4. 614 件のデータ本体 (Garcia SI) もこのホストには無いので、論文から取得する作業が要る。

いずれも実験ではなく準備の作業であり、このセッションでは着手していない。
