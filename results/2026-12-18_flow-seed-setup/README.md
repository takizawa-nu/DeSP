# 拡散サンプリングの種を変えて構造由来の 641 次元を作り直す (Flow)

- 実施日: 2026-12-18
- 実施場所: 名大スパコン「不老」Flow II (`flow2-login09` / 計算ノード `t2037` ほか)
- 目的: 段階 B の差 **0.800 対 0.817 (0.017)** が乱数で説明できる大きさかを決める
- 対象: 構造由来の 641 次元 (pLDDT 1 + mpnn_enc 128 + mpnn_dec 128 + ef2_conf_single 384)
- スクリプト: `scripts/04_extract_esmfold2.py` (種と決定性を制御できるようにした) ->
  `scripts/05_extract_mpnn.py` -> `scripts/flow/extract_seed.sh` ->
  `scripts/flow/compare_seeds.py` -> `scripts/flow/export641.py`
- 環境の実測は `docs/DSP_ENV_FLOW.md` に分けて書いた

---

## 0. 要点

1. **種を変えると採用サンプルが入れ替わる。** 10 本で測って一致は 2/10 本 (偶然なら 1.25 本)。
2. **同じ種で回し直してもビット単位では再現しない。** GPU の非決定的カーネルのせいで、
   それだけで **10 本中 2 本の採用サンプルが入れ替わった。**
   614 件の 1 位 2 位の pTM 差が中位数 0.0016 なのだから、当然そうなる。
3. **Flow 対 fuwa のずれは、種差と区別が付かない。** pTM 平均の差は
   機械間で中位数 4.5e-3、Flow 内の種 0 対種 1 で 4.8e-3 と同じ大きさだった。
4. `torch.use_deterministic_algorithms(True)` を入れると**同じ種で完全に再現する。**
   1.4〜1.7 倍遅くなるだけなので、本番はこれで回す。
5. 論文の配列 CSV は **Europe PMC から取得できた** (sha256 一致)。転送は要らなかった。

---

## 1. 何ができるようになったか

### `04_extract_esmfold2.py` に種と決定性の制御を足した

これまで**このスクリプトには種を決める行が 1 行も無かった**。
`05_extract_mpnn.py` と同じ書き方 (配列 1 本ごとに `torch.manual_seed(seed)`) で
`--seed` を足した。配列ごとに種を入れ直すので、**途中で止めて再開しても
各配列の結果は実行順に依らない。**

`--deterministic` も足した (後述の測定で必要になった)。
出力先は既定で種ごとに分かれ (`data/features/esmfold2_seed0/` など)、
**既存の `data/features/esmfold2/` は上書きされない。**
これまでと同じ場所に書きたいときだけ `--tag ""` を明示する。

`05_extract_mpnn.py` には `--struct-tag` / `--tag` / `--mpnn-dir`、
両方に `--csv` を足した。**既定値は変えていないので、
fuwa 側のこれまでの呼び出し方はそのまま通る。**

### Flow で動くようにした

計算ノードは **aarch64 (ARM)**、GPU は **NVIDIA GB200**。
センターの torch は **NGC コンテナ**なので、その中の python で venv を作り、
`esm 3.4.2` と `transformers 4.57.6` を **fuwa と同じ版に揃えて**入れた。
注意点 (特に `esm` を `--no-deps` で入れる理由) は `docs/DSP_ENV_FLOW.md`。

### モデルの重みが 3 者で同一であることを確認した

段階 B で冨田さんの実行時点と照合した 5 つの識別子が、Flow 側でもそのまま一致した
(`model-00001`/`00006` の sha256、index.json・config.json・
`modeling_esmfold2_remote.py` の blob、revision `dbe38976`)。
**冨田さん / fuwa / Flow の 3 者で重みは同一である。**

### 配列 CSV は Europe PMC から取れた

出版社 (Wiley) のページは自動取得を 403 で拒否するが、
この論文は **PMC12817478** として公開されており、Europe PMC の
`supplementaryFiles` から zip で取得できた。
中の `PRO-35-e70453-s002.csv` は **150,634 B**、sha256
`68a6bf76dd0ea6387e597bbd4de234d4b9fc7bc2162c569e12187f2158df5d48` で
`DSP_DATA.md` の記載と一致。614 行 20 列。
先頭 10 行の Name と sequence は、fuwa 側のセッションから送られた値とも
1 文字違わず一致した。

---

## 2. 同じ種でも再現しない — 先に見つかった落とし穴

ダミー配列 2 本 (本物ではない。機構の確認用) を、種 0 を 3 回・種 1・種 2 で折りたたんだ。
見たのは `ptm (8,)` と採用サンプル、そして **`ef2_conf_single` の残基平均 (384 次元)**
である (641 次元のうち 384 次元がこれなので、ここが本題に直結する)。

### (a) 既定のまま

| 比較 | pTM 最大差 | 採用 | single384 の相対差 |
|---|---|---|---|
| 種 0 の 1 回目 対 2 回目 (L=78) | 3.41e-03 | 1 -> 1 | 2.46e-03 |
| 種 0 の 1 回目 対 3 回目 (L=78) | 5.50e-03 | 1 -> 1 | 1.28e-03 |
| **種 0 対 種 1** (L=78) | **4.76e-02** | **1 -> 5** | **1.18e-02** |
| **種 0 対 種 2** (L=78) | **4.83e-02** | **1 -> 7** | **1.38e-02** |
| 種 0 の 1 回目 対 2 回目 (L=51) | 1.09e-03 | 5 -> 5 | 1.50e-03 |
| **種 0 対 種 1** (L=51) | **2.87e-02** | **5 -> 1** | **2.27e-02** |
| **種 0 対 種 2** (L=51) | **1.99e-02** | **5 -> 3** | **6.42e-02** |

**同じ種で回し直しても一致しない。** `torch.manual_seed` で拡散の乱数は固定できている
(だから種を変えたときの差とは桁が違う) が、**GPU の計算そのものに実行ごとのゆらぎがある。**

### (b) 決定的アルゴリズムを要求すると完全に再現する

`torch.use_deterministic_algorithms(True, warn_only=True)` と
`CUBLAS_WORKSPACE_CONFIG=:4096:8` を入れると、
**種 0 の 3 回が `ptm` までビット単位で一致**し、
single384 の相対差も pLDDT の差も厳密に 0 になった。
種を変えたときの差は変わらない (pTM 最大差 2.09e-02〜4.82e-02、採用も同じように移る)。

代償は速度だけで、1 本あたり 1.0 s -> 1.7 s (L=78)、0.9 s -> 1.3 s (L=51)。
**1.4〜1.7 倍で済むので、本番はこの設定で回す。**

---

## 3. 本物の 10 本で突き合わせた

論文の先頭 10 本 (L=58〜193) で、次の 4 条件を回した。

| 条件 | 中身 |
|---|---|
| `f10_s0a` | 種 0 (既定、非決定的) |
| `f10_s0b` | 種 0 をもう 1 回 |
| `f10_s1` | 種 1 |
| `f10_bf16` | 種 0、ESM-C を bf16 で |

fuwa 側の比較対象は `data/features/esmfold2/0000〜0009.npz` の
`ptm (8,)` と `best` と `plddt_ca` の平均 (fuwa セッションから受領)。

### Flow 対 fuwa

**fuwa の種は不明である。** 04 に種の制御が無かったので、torch の既定の種
(プロセスごとに無作為) が使われている。したがって 8 本のサンプルに対応は付かない。
**並べ替えてから**比べ、見るのは pTM の水準と採用サンプルの一致である。

| 指標 | 中位数 | 最大 |
|---|---|---|
| pTM 平均の差 | **4.50e-03** | 2.16e-02 |
| 並べ替えた 8 本の最大差 | 1.34e-02 | 4.32e-02 |
| pLDDT 平均の差 | 2.37e-03 | 7.58e-03 |
| 採用サンプルの一致 | **0/10 本** (偶然なら 1.25 本) | |

### 条件どうし (10 本の中位数)

| 比較 | pTM 平均の差 | 並替最大差 | 採用一致 | pLDDT 差 | single384 | enc128 | dec128 |
|---|---|---|---|---|---|---|---|
| 種 0 対 種 0 (2 回目) | 3.32e-04 | 1.61e-03 | **8/10** | 5.25e-04 | 2.30e-03 | 9.35e-04 | 5.54e-03 |
| **種 0 対 種 1** | **4.77e-03** | 1.53e-02 | **2/10** | 2.68e-03 | 9.85e-03 | 2.52e-02 | **1.58e-01** |
| fp8 対 bf16 | 1.39e-03 | 2.71e-03 | 8/10 | 9.38e-04 | 3.61e-03 | 2.00e-03 | 1.05e-02 |

### 読み取り

1. **機械差は種差と区別が付かない。** Flow 対 fuwa の pTM 平均の差 (中位数 4.5e-3) は、
   Flow 内で種 0 と種 1 を比べた差 (4.8e-3) と同じ大きさである。
   **Flow と fuwa のずれは「別の種を引いた」で説明が付く範囲にある。**
2. **回し直すだけで 2/10 本の採用サンプルが入れ替わった。**
   種を変えれば 8/10 本が入れ替わる。段階 B で測った「1 位 2 位の差は中位数 0.0016」
   という値から予想されるとおりで、**選択は種を変えなくても不安定である。**
3. **数値形式 (fp8 / bf16) の差は、回し直しのゆらぎと同程度**で、種差の 4 分の 1 以下。
   Flow は計算能力 10.0 で fp8 がそのまま使われ、fuwa (8.6) では upcast されるが、
   **その機械差は種差より小さい。**
4. `mpnn_dec_mean` が種に最も強く反応する (相対差 0.158)。
   `mpnn_enc_mean` は 0.025 で、デコード順の種には完全非依存 (段階 B) なのだから、
   **この 0.025 はまるごと入力構造の違いから来ている。**

---

## 4. 計算資源の実測

| 項目 | fuwa (RTX 3080) | Flow (GB200 MIG 1g.23gb) |
|---|---|---|
| VRAM | 9.56 GiB | **20.5 GiB** |
| Compute capability | 8.6 | **10.0** |
| fp16 行列積 | 7.8 TFLOP/s | **245.4 TFLOP/s** |
| ESMFold2 のピーク VRAM (fp8) | 7.14 GiB (ESM-C を CPU 退避) | **7.20 GiB (退避なし)** |
| 同 (bf16) | 未測定 | 13.18 GiB |
| 折りたたみ 1 本 | 3.8 s (L=115) / 2.8 s (L=58) | 1.1 s (L=78、非決定的) / 1.7 s (決定的) |
| モデルのロード | 約 2 時間 (重みの取得) | 15〜37 s (取得は 1 分未満) |

VRAM に余裕があるので ESM-C の CPU 退避は要らない
(退避の有無で pTM が変わらないことは fuwa 側で確認済み)。

待ち行列は **`t2-mig` が即時**、`t2-share` は投入時点で**約 10 時間待ち**だった。
ピークが 7.2 GiB なので `t2-mig` で足りる。

---

## 5. 再現コマンド

```bash
cd /home/a958995/DeSP

# 配列 CSV (Europe PMC から)
curl -sL "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12817478/supplementaryFiles" -o suppl.zip
unzip -j suppl.zip "PRO-35-e70453-s002.csv" -d data/raw/garcia_si/
sha256sum data/raw/garcia_si/PRO-35-e70453-s002.csv   # 68a6bf76…

# 同じ種での再現性 (ダミー 2 本、既定と決定的の両方)
qsub /home/a958995/work/probe/seedcheck3.sh

# 本物の 10 本で 4 条件
for a in "SEED=0,TAG=f10_s0a" "SEED=0,TAG=f10_s0b" "SEED=1,TAG=f10_s1" "SEED=0,TAG=f10_bf16,PREC=bf16"; do
  qsub -v "${a},CSV=/home/a958995/work/compare/first10.csv" scripts/flow/extract_seed.sh
done
python scripts/flow/compare_seeds.py --ref /home/a958995/work/compare/fuwa_ref.json \
    --arms f10_s0a f10_s0b f10_s1 f10_bf16

# 本番 614 本 × 種 0/1/2 (決定的)
for s in 0 1 2; do qsub -v "SEED=$s,TAG=s${s}det,DET=1" scripts/flow/extract_seed.sh; done
python scripts/flow/compare_seeds.py --arms s0det s1det s2det -n 614
python scripts/flow/export641.py --tags s0det s1det s2det --out results/2026-12-18_flow-seed-setup
```
