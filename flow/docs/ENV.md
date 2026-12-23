# Flow (不老 II) 側の作業環境の記録

- 記録日: 2026-12-18
- 記録者: a958995 (名大スパコン「不老」Flow II)
- 作業ディレクトリ: `/home/a958995/DeSP`
- 目的: 拡散サンプリングの種を変えて構造由来の 641 次元を作り直し、
  AUROC の振れ幅を測る (段階 B の差 0.017 が乱数で説明できるかの判定)
- この文書は実測値のみを記載する。確認できなかったことは「不明」と書く。
- fuwa 側の環境は `DSP_ENV.md`。**両者は CPU の命令セットから違う。**

---

## 1. いちばん大事な違い: 計算ノードは ARM である

| 項目 | ログインノード | 計算ノード (t2) |
|---|---|---|
| ホスト名 | `flow2-login09` | `t2037` など |
| アーキテクチャ | **x86_64** (AMD EPYC 9645) | **aarch64 (ARM)** |
| GPU | 無し | **NVIDIA GB200** |

**ログインノードで作った Python 環境は計算ノードで動かない。**
最初に x86_64 側で conda 環境を作ったが、使えるのはダウンロードなどの雑用だけである。
計算に使う環境は、計算ノード (ARM) の上で作る必要がある。

ジョブ管理は **PBS Professional** (`qsub` / `qstat` / `qdel`)。`pjsub` ではない。
`pbsnodes` は権限が無く実行できない (`Permission denied`)。
ノードの素性はジョブを投げて `nvidia-smi` を見るしか手が無い。

---

## 2. GPU

t2-mig キューで割り当てられた実測値:

| 項目 | 値 |
|---|---|
| GPU | **NVIDIA GB200** (Grace-Blackwell) |
| 割り当て単位 | MIG `1g.23gb` 1 スライス |
| VRAM | **20,992 MiB (20.5 GiB)** |
| Compute capability | **10.0** |
| SM 数 | 18 (MIG スライスぶん) |
| ドライバ | KMD 610.57.04 / CUDA UMD 13.3 |
| fp16 行列積 (4096^3 x 10 回) | **245.4 TFLOP/s** |

fuwa の RTX 3080 は 9.56 GiB / cc 8.6 / 7.8 TFLOP/s だった。
**VRAM は 2 倍、fp16 の行列積は約 31 倍である。**

### ここが比較可能性に効く: fp8 の扱い

`04_extract_esmfold2.py` は ESM-C を **fp8** で動かす (冨田さんの既定)。
fp8 がハードウェアで扱えるのは計算能力 **8.9 以上**である。

- fuwa (cc 8.6): fp8 は上位精度に upcast される。**数値は fp8 の刻みを受けない。**
- Flow (cc 10.0): **fp8 がそのまま使われる。**

つまり同じ `--esmc-precision fp8` でも、2 台で計算が違う可能性がある。
これは「種の差」でも「GPU アーキテクチャの丸めの差」でもなく、
**数値形式そのものの差**なので、10 本の突き合わせでは fp8 と bf16 の両方を測る。

VRAM は 20.5 GiB あるので、fuwa で必要だった `_offload_esmc` (ESM-C の CPU 退避) は
要らない。退避の有無で pTM が一致することは fuwa 側で確認済み。

---

## 3. キューと待ち時間 (2026-12-18 の実測)

| キュー | GPU | 上限 walltime | 既定の chunk | 実測の待ち |
|---|---|---|---|---|
| `t2-share` | 1 (全体) | 168:00:00 | 36 CPU / 216 GB | **約 10 時間** (投入 13:56 -> 開始見込み 23:48) |
| `t2-mig` | MIG 1 スライス | 48:00:00 | 4 CPU / 31 GB | **即時** (数十秒で実行) |
| `t2-debug` | **4 枚固定** (`resources_min.ngpus=4`) | 1:00:00 | 144 CPU / 864 GB | 未測定 |
| `t2-single` | 4 | 168:00:00 | 144 CPU / 864 GB | 未測定 |

**t2-mig は即時に走る。** VRAM 20.5 GiB は ESMFold2 のピーク 7.14 GiB に対して十分なので、
本研究の抽出はすべて t2-mig で回す。t2-share は 10 時間待ちで、
投げて待つ意味が無いため投入した探りのジョブは `qdel` した。

グループ `ag62289` のポイントは上限 110,000 / 使用済み 68,444 (62%)。
a958995 個人の使用は 0 から始まった。

ディスク quota: `/home` 1,024 GB、`/data` 51,200 GB。
**`/data` は singularity コンテナの中から見えない** (`/home` は見える)。
モデルも作業物も `/home` 側に置く。

---

## 4. 外向き通信

| 経路 | 可否 |
|---|---|
| ログインノード -> GitHub / Hugging Face / PyPI | **直接出る** (プロキシ設定なし、証明書は正規の Sectigo) |
| 計算ノード -> 同上 | **プロキシ経由で出る** (`http_proxy=http://flow2-login09-ib0:3128`) |

計算ノードからも `pip install` と Hugging Face の取得ができる。
`http_proxy` / `https_proxy` はノード側で最初から設定されている。

---

## 5. Python 環境 (計算ノード用)

**センターが用意している `pytorch-gpu/2.12.0` は NGC のコンテナである** (ネイティブ導入ではない)。

```
PYTORCH_GPU_IMG=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
singularity-ce 4.5.0-1.el9
```

コンテナの中身 (実測):

| 項目 | 値 |
|---|---|
| Python | 3.12.3 |
| torch | **2.12.0a0+5aff3928d8.nv26.05** (CUDA 13.2) |
| `torch.cuda.get_arch_list()` | sm_80, sm_86, sm_90, **sm_100**, sm_110, sm_120, compute_120 |
| numpy / pandas / scipy | 2.1.0 / 3.0.2 / 1.17.1 |
| huggingface_hub / safetensors / einops / tqdm | 1.14.0 / 0.7.0 / 0.8.2 / 4.67.3 |
| 入っていないもの | scikit-learn, transformers, esm, biotite, biopython, xgboost |

### 足りないものの入れ方 (venv を使う理由)

最初は `pip install --user` (`PYTHONUSERBASE`) で入れたが、
**リポジトリのスクリプトは `python -I` で起動する約束になっており、
`-I` は user site を無効にする** ため import できなかった。

そこで**コンテナの python で venv を作り**、そこに入れた。
venv の site-packages は `-I` でも読まれるので、fuwa 側と同じ起動のしかたを保てる。

```bash
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
singularity exec --nv "$SIF" python -m venv --system-site-packages /home/a958995/envs/dsp-sif
singularity exec --nv "$SIF" /home/a958995/envs/dsp-sif/bin/pip install \
  -c constraints.txt "transformers==4.57.6" "biotite<2,>=1.0.0" msgpack-numpy \
  biopython scikit-learn brotli cloudpathlib httpx tenacity zstd pygtrie \
  dna_features_viewer py3dmol ipython
singularity exec --nv "$SIF" /home/a958995/envs/dsp-sif/bin/pip install --no-deps \
  "esm==3.4.2" accelerate pydssp
```

**`esm` は必ず `--no-deps` で入れる。** `esm 3.4.2` の依存は `torch<2.12.0,>=2.11.0` で、
コンテナの `2.12.0a0` は**先行リリース扱いなのでこの範囲に合致しない**と判定される。
素直に入れると PyPI の torch を上書きで持ってきてしまい、
**Blackwell (sm_100) に対応しない torch** に差し替わる。
`accelerate` と `pydssp` も torch に依存するので同じ扱いにする。
`numpy` はコンテナの 2.1.0 に固定した (`constraints.txt`)。

### fuwa との版の差

| パッケージ | fuwa | Flow (コンテナ + venv) |
|---|---|---|
| Python | 3.12.16 | 3.12.3 |
| torch | 2.11.0+cu126 (sm_50〜80) | 2.12.0a0+nv26.05 / CUDA 13.2 (sm_80〜120) |
| numpy | 2.5.4 | 2.1.0 |
| pandas | 3.1.0 | 3.0.2 |
| scikit-learn | 1.9.1 | 1.10.0 |
| transformers | **4.57.6** | **4.57.6** (揃えた) |
| esm | **3.4.2** | **3.4.2** (揃えた) |
| biotite | **1.8.0** | **1.8.0** (揃えた) |

特徴量の抽出に効くのは `esm` と `transformers` と torch である。
**`esm` と `transformers` は fuwa と同じ版に揃えた。** torch と GPU は揃えられない。

---

## 6. モデルと重み

### ESMFold2-Fast — fuwa と同一であることを確認した

`HF_HOME=/home/a958995/hf` に取得 (25 GB、所要 1 分未満)。
revision は `dbe38976bef0e7299afe368520bf9a5552aca01a` で、fuwa と同じ。

| ファイル | 照合 |
|---|---|
| `model-00001-of-00006.safetensors` | sha256 `2bbc3d3b6d48dd39…` **一致** |
| `model-00006-of-00006.safetensors` | sha256 `34fc8868f3af8a0b…` **一致** |
| `model.safetensors.index.json` | blob `32c1bf4d8d2e` **一致** |
| `config.json` | blob `640e648b7aca` **一致** |
| `modeling_esmfold2_remote.py` | blob `58211088c0e4` **一致** |

段階 B で冨田さんの実行時点と照合した 5 点が、Flow 側でもそのまま一致した。
**3 者 (冨田さん / fuwa / Flow) で重みは同一である。**

### ProteinMPNN

`git clone https://github.com/dauparas/ProteinMPNN` を `/home/a958995/ProteinMPNN` に。
`vanilla_model_weights/v_48_020.pt` の sha256 は
`c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd`。
(fuwa 側の同ファイルのハッシュは未確認。**照合は未実施。**)

### ESM C 6B — 「持ち込まない」と決めたが、撤回した

**当初の判断 (2026-12-18)**: `esmc6b_mean` の 2,560 次元は配列だけから決まる決定的な値で、
種にも構造にも依らない。fuwa に既にある。23.7 GiB を二重に置く理由が無い。

**撤回した (2026-12-18 中)**: 計算機をまたいだ数字はそのままでは比べられないと分かった
(`PLAN.md` §0) 以上、基準線も Flow で取り直す必要がある。さらに fuwa は VRAM に載らず
CPU / fp32 で回していたのに対し、Flow の GB200 MIG なら **GPU / bf16 で 20.5 GiB に載る**。
精度が変われば 2,560 次元の値も変わるので、**Flow で回し直さないと段階 A が測れない。**

いま `HF_HOME` に `models--biohub--ESMC-6B` があり、派生の特徴量が
`data/features/esmc_*` に 30 以上ある。
**精度の効き目は後で切り分け済み**: 614 本を CPU fp32 で回し直すと段階 B は
0.802 → 0.797、埋め込みの相対差は中位数 5.5e-03、次元ごとの相関 0.9997。

---

## 7. 再現コマンド

```bash
# 計算ノードでの環境確認
qsub /home/a958995/work/probe/probe_env.sh     # arch, GPU, プロキシ, モジュール
qsub /home/a958995/work/probe/probe_sif2.sh    # コンテナの torch と同梱パッケージ

# 環境そのもの
SIF=/home/center/opt/aarch64/cores/pytorch-gpu/2.12.0/pytorch_26.05-py3.sif
singularity exec --nv --env HF_HOME=/home/a958995/hf "$SIF" \
  /home/a958995/envs/dsp-sif/bin/python -I -c \
  "import torch, esm; print(torch.__version__, torch.cuda.get_device_name(0))"
```

---

## 8. 外部から持ち込んだ道具 (リポジトリの外に置いてある)

**`data/` と同じく git では追跡していない。**再現するには下記を取り直す。
置き場所は `/home/a958995/ext/` に分けてあり、リポジトリ内には入れていない。

### ProtT5-XL (PLM_Sol の埋め込み器)

`HF_HOME=/home/a958995/hf` に `Rostlab/prot_t5_xl_uniref50`。
`pytorch_model.bin` が 11,275,562,724 B ほか 4 ファイルで計 11 GB。

**ダウンロードは `nohup ... &` では完走しない。**背景タスクが終わるときに殺されて
`.incomplete` のまま止まる (2.0 GB で止まった実例あり)。`huggingface_hub` の
`snapshot_download` を前面で回すか、ジョブに投げる。

### PLM_Sol の重みと試験データ

| もの | 置き場所 | 大きさ |
|---|---|---|
| 配布物 (Zenodo record 12881509) | `ext/plmsol_dl/v11/PLM_Sol-V1.1.zip` | 41.5 MB |
| 展開先 | `ext/plmsol_src/Violet969-PLM_Sol-3589a95/` | 53 MB |
| 分類ヘッドの重み | 同上 `model_param/model_param.t7` | 29.4 MB |
| UESolDS 全 78,031 本 | 同上 `embedding_dataset/*.fasta` | 70,031 / 4,000 / 4,000 |

FASTA のヘッダ末尾が `A-1` = 可溶 / `A-0` = 不溶。
**`bio_embeddings` は aarch64 に入らない**ので、公式の実装はそのままでは動かない。
ProtT5 を `transformers` から直接呼び、分類ヘッド (biLSTM_TextCNN) だけを
`model_param.t7` から `strict=True` で読む形に組み直した (`scripts/22_plmsol_predict.py`)。
**形が合っていれば読み込みの時点で落ちるので、再実装の照合になっている。**

### sentencepiece (ProtT5 のトークナイザに要る)

`envs/dsp-sif` に無かった。外向き通信が無いので wheel を手で置いた。

```
ext/wheels/sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
→ envs/dsp-sif/lib/python3.12/site-packages/ に展開
```

### 無いと分かっているもの

`gh` / `mmseqs` / `blastp` / `diamond` / `cd-hit` / `h5py` / `pdftotext` / `pdftoppm`。
**配列の重なりを調べるのに mmseqs が使えない**ので、Smith-Waterman
(BLOSUM62、アフィンギャップ `-11 / -1`) を自前で書いた
(`flow/scripts/plmsol_overlap.py`)。614 本 × 78,031 本を k-mer で絞ってから当てる。
行列は検算済み (AA=4, WW=11, AW=−3, CC=9, DE=2, IV=3, KR=2, PP=7, YF=3, GG=6、対称性、
自己整列 20/20、無関係 1/1)。

### ホームの容量

Lustre、quota 1 TB。2026-12-23 時点で **82.5 GB 使用** (`HF_HOME` 59 GB +
`data/features` 5.1 GB + `data/structures` 164 MB + その他)。まだ余裕がある。
