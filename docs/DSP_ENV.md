# DSP 作業環境の記録

- 記録日: 2026-12-16
- 記録者: daina (uid=1003)
- プロジェクト: デノボ設計タンパク質の実験成功予測 (dsp)
- 作業ディレクトリ: `/mnt/hdd/daina/dsp`
- この文書は実測値のみを記載する。確認できなかったことは「不明」と書く。

---

## 1. ホストと OS

| 項目 | 値 |
|---|---|
| hostname | `fuwa` |
| hostname -f | `fuwa` |
| OS | Ubuntu 22.10 (Kinetic Kudu) |
| カーネル | `Linux fuwa 5.19.0-46-generic #47-Ubuntu SMP PREEMPT_DYNAMIC Fri Jun 16 13:30:11 UTC 2023 x86_64 x86_64 x86_64 GNU/Linux` |
| uptime (記録時) | up 29 days, 22:23 / load average 0.30, 0.09, 0.03 |
| ログイン中のユーザ (記録時) | `daina` のみ (pts/0) |

注: Ubuntu 22.10 は既に EOL のリリースである。apt での新規パッケージ取得は
リポジトリが old-releases に移っている可能性があり、システムパッケージの追加は
あてにしない方がよい。Python パッケージは conda/pip 側で揃える前提で考える。

---

## 2. GPU

**結論: GPU は NVIDIA GeForce RTX 3080 が 1 枚のみ。VRAM は 10,240 MiB (10 GiB、torch 実測 9.56 GiB)。**

| 項目 | 値 |
|---|---|
| 枚数 | 1 |
| 型番 | NVIDIA GeForce RTX 3080 |
| VRAM | 10,240 MiB (= 10.0 GiB)、torch からは 9.56 GiB として見える |
| Compute capability | 8.6 |
| SM 数 | 68 |
| ドライバ | 550.127.08 |
| CUDA (ドライバ側) | 12.4 |
| 記録時の使用量 | 31 MiB / 10,240 MiB (空き 9,760 MiB)、GPU-Util 0% |
| 記録時の占有プロセス | `Xorg` 9 MiB と `gnome-shell` 6 MiB のみ (いずれも表示用)。**他の人の計算ジョブは動いていない。** |
| 温度 / 電力 | 47℃ / 24 W (上限 320 W)、Perf state P8 (アイドル) |

### nvidia-smi 全出力

```
Wed Dec 16 14:21:50 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.127.08             Driver Version: 550.127.08     CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3080        Off |   00000000:2B:00.0 Off |                  N/A |
|  0%   47C    P8             34W /  320W |      31MiB /  10240MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A      1563      G   /usr/lib/xorg/Xorg                              9MiB |
|    0   N/A  N/A      1861      G   /usr/bin/gnome-shell                            6MiB |
+-----------------------------------------------------------------------------------------+

index, name, memory.total [MiB], memory.used [MiB], memory.free [MiB], utilization.gpu [%], driver_version
0, NVIDIA GeForce RTX 3080, 10240 MiB, 31 MiB, 9760 MiB, 0 %, 550.127.08

compute apps:
pid, process_name, used_gpu_memory [MiB]
```

### VRAM についての含意 (本研究に直結)

ESM C 6B は fp16 の重みだけで約 12 GB である。**この GPU の VRAM は 10 GiB なので、
ESM C 6B を素直に fp16 で GPU に載せることはできない。** 活性化やアテンションの
作業領域を考えれば、なおさら足りない。考えうる選択肢は次のとおり (いずれも未検証):

- CPU オフロード (`accelerate` の `device_map="auto"` 等)。システム RAM は 62 GiB
  あるので重み自体は載るが、速度は大きく落ちる。
- 量子化 (8-bit / 4-bit)。表現ベクトルを特徴量に使う研究なので、量子化が埋め込みの
  質に与える影響は検証が要る。
- そもそも ESM C 6B を自前で回さず、冨田さんが計算済みの埋め込みを受け取る。
  → これが本来の引き継ぎの筋だが、§ DSP_INVENTORY.md のとおり現時点でデータは
  この計算機上に見当たらない。
- より小さい ESM C (300M / 600M は既にキャッシュ済み、後述) で代替する。

ESMFold2 の方は、この VRAM でも短いデノボ設計タンパク質 (多くは 100 残基未満) なら
回る見込みはあるが、**実測していないので確かなことは言えない。**

---

## 3. ディスク

### `/mnt/hdd` (作業ディレクトリのある場所)

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/sdc        7.3T  2.5T  4.4T  36% /mnt/hdd
```

**空き 4.4 TB。** 当面の特徴量計算では枯渇の心配はない。

### 全マウント

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda2       916G  751G  119G  87% /
/dev/sda1       511M  6.1M  505M   2% /boot/efi
/dev/sdb        916G  627G  243G  73% /mnt/ssd
/dev/sdc        7.3T  2.5T  4.4T  36% /mnt/hdd
/dev/sdd1       7.3T   88G  6.8T   2% /mnt/hdd2
```

注:
- `/` (916G) は 87% 使用で残り 119 GB しかない。**キャッシュや中間ファイルを
  `/home` や `/tmp` に置かない。** daina のホームは `/mnt/hdd/daina` なので、
  通常の作業は `/mnt/hdd` 上に載る。
- `/mnt/hdd2` は 6.8 TB 空いているが、daina の書き込み先は用意されていない
  (`/mnt/hdd2` 直下は root 所有で、`claude` と `morishita` のディレクトリのみ)。
- ネットワークマウント (NFS / CIFS / sshfs) は **無い**。`/etc/fstab` にあるのは
  ローカルディスクのみ。他計算機のディスクをこのホストから直接読む経路は存在しない。

---

## 4. CPU とメモリ

| 項目 | 値 |
|---|---|
| CPU | AMD Ryzen 5 5600 6-Core Processor |
| 物理コア | 6 |
| 論理コア (nproc) | 12 (2 threads/core) |
| ソケット | 1 |
| クロック | 2.20 - 4.47 GHz |
| メモリ | 62 GiB (記録時: used 1.3 GiB / free 26 GiB / available 60 GiB) |
| Swap | 2.0 GiB (78 MiB 使用) |

記録時に他ユーザの重いプロセスは動いていない (最大でも daina 自身の 2.2% CPU)。

---

## 5. Python 環境

`./.venv` は `/mnt/hdd/daina/wsp` と `/mnt/hdd/daina/swat` と同じ作り方 (同じ conda
環境 `esmc` を親にした `--system-site-packages` の venv) に揃えた。

`/mnt/hdd/daina/dsp/.venv/pyvenv.cfg`:

```
home = /mnt/hdd/daina/miniforge3/envs/esmc/bin
include-system-site-packages = true
version = 3.12.16
executable = /mnt/hdd/daina/miniforge3/envs/esmc/bin/python3.12
command = /mnt/hdd/daina/miniforge3/envs/esmc/bin/python -m venv --system-site-packages /mnt/hdd/daina/dsp/.venv
```

(参考: wsp / swat の `pyvenv.cfg` も `home` と `command` の行以外は同一。)

### Python

```
$ ./.venv/bin/python --version
Python 3.12.16
```

ビルドは `3.12.16 (main, Oct 26 2026, 11:37:43) [GCC 15.3.0]`。

### 必須パッケージの import 可否

`./.venv/bin/python -I -c "import ..."` で実測。

| パッケージ | 可否 | バージョン |
|---|---|---|
| numpy | OK | 2.5.4 |
| scipy | OK | 1.18.1 |
| pandas | OK | 3.1.0 |
| scikit-learn (`sklearn`) | OK | 1.9.1 |
| torch | OK | 2.11.0+cu126 |
| **xgboost** | **FAIL (`ModuleNotFoundError`)** | — |

**xgboost が無い。** `/mnt/hdd/daina/miniforge3/envs/*` のどの環境の
`site-packages` にも `xgboost` ディレクトリは存在しない。引き継ぎ元の
LogReg + XGBoost のロジット平均を再現するには xgboost が要るので、
いずれ入れる必要がある。今回は指示どおりインストールしていない。

実体はすべて親 conda 環境 `/mnt/hdd/daina/miniforge3/envs/esmc/lib/python3.12/site-packages/`
から見えている (venv 自身には何も入れていない)。

### torch と CUDA

```
torch 2.11.0+cu126
cuda available: True
torch.version.cuda: 12.6
cudnn: 91002
device count: 1
  [0] NVIDIA GeForce RTX 3080  9.56 GiB  cc8.6  SMs=68
```

torch は CUDA 12.6 ビルド、ドライバ側は CUDA 12.4 を報告している。
ドライバの方が古い組み合わせだが `torch.cuda.is_available()` は True を返す
(minor version compatibility)。

> **追記 (2026-12-16): 実際に動くことを確認した。**
> fp16 の 4096×4096 行列積が通り、7.8 TFLOP/s 出た。
> ESM C 600M の推論も GPU で動作 (25 ms/配列、ピーク VRAM 1.23 GiB)。

### その他、本研究で使いそうなパッケージ (ついでに確認)

| パッケージ | 可否 | バージョン |
|---|---|---|
| transformers | OK | 4.57.6 |
| esm | OK | 3.4.2 |
| biotite | OK | 1.8.0 |
| biopython (`Bio`) | OK | 1.88 |
| matplotlib | OK | 3.11.2 |
| joblib | OK | 1.6.0 |
| tqdm | OK | 4.70.1 |
| huggingface_hub | OK | 0.36.2 |
| safetensors | OK | 0.8.0 |
| lightgbm | FAIL | — |

`biotite` と `biopython` があるので、PDB の B-factor 列 (残基ごとの pLDDT) の
読み出しは追加インストール無しでできる。

### 利用可能な conda 環境

`/mnt/hdd/daina/miniforge3/envs/`: `bg`, `esm2`, `esmc`, `esmif`, `mol1`, `swat`

---

## 6. モデルキャッシュ

`HF_HOME` 相当は `/mnt/hdd/daina/.cache/huggingface`。

```
374M  datasets--boltzgen--inference-data
1.2G  models--facebook--esm2_t30_150M_UR50D
1.3G  models--biohub--ESMC-300M
2.2G  models--biohub--ESMC-600M
4.9G  models--facebook--esm2_t33_650M_UR50D
5.2G  models--biohub--esm3-sm-open-v1
5.6G  models--boltzgen--boltzgen-1
```

torch hub:

```
/mnt/hdd/daina/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt
/mnt/hdd/daina/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D-contact-regression.pt
/mnt/hdd/daina/.cache/torch/hub/checkpoints/esm_if1_gvp4_t16_142M_UR50.pt
```

(`/home/daina/.cache/huggingface/hub` にもキャッシュがあるが boltzgen のみ。)

**本研究に必要な重みの状況:**

| モデル | キャッシュ |
|---|---|
| `biohub/ESMFold2-Fast` | **無い** |
| ESM C 6B (`biohub/ESMC-6B`) | **無い** (ただし HF から公開配布されている。上記の追記を参照) |
| ESMC-300M | ある (1.3 GB) |
| ESMC-600M | ある (2.2 GB) |
| esm3-sm-open-v1 | ある (5.2 GB) |
| ESM2 650M / 150M | ある |
| ESM-IF1 | ある |

`/mnt/hdd/esmfold/models_cache` は **存在しない** (`/mnt/hdd/esmfold` 自体が無い)。
読める範囲のファイルシステム全体を `*esmfold*` で探して出てきたのは
`/mnt/hdd/fuwa/Proteina-Complexa/script_utils/download/download_esmfold_model.py`
というダウンロード用スクリプト 1 本だけで、重みは無い。

`ESMC*6B` / `esmc_6b` 等の名前でも何も見つからない。

ただし ESM C 6B については注意が要る: Forge/API 経由でのみ提供されている可能性があり、
ローカルに重みが落とせるかどうかをこのセッションでは確認していない。**不明。**

> **追記 (2026-12-16): 確認した。ローカルで落とせる。**
> - `esm` 3.4.2 の `LOCAL_MODEL_REGISTRY` に `esmc_6b` が登録されている
>   (`ESMC_6B_HF_REPO = biohub/ESMC-6B`)。Forge 専用ではない。
> - HF の `biohub/ESMC-6B` は公開 (gated でも private でもない)。
>   safetensors 6 分割、合計 **23.66 GiB** (fp32 保存)。
> - config: hidden_size **2560**、80 層、max_position_embeddings 2048。
>
> fp16 なら重みだけで約 11.8 GiB なので、**10 GiB の VRAM には依然として載らない**
> という §2 の結論は変わらない。ただし CPU のみ (RAM 62 GiB) でも推論は可能であり、
> 614 配列は一度きりの計算なので実用上は進められる。詳細は `DSP_RESEARCH_PLAN.md` §5。

---

## 7. 外部の計算機・他ユーザのディレクトリ

このホストに存在する uid>=1000 のユーザは次のとおり:

| ユーザ | uid | home | daina から読めるか |
|---|---|---|---|
| fuwa | 1000 | /home/fuwa | 読める |
| chikenji | 1001 | /home/chikenji | 読める |
| morishita | 1002 | /home/morishita | **読めない** |
| daina | 1003 | /mnt/hdd/daina | (自分) |
| claude_morishita | 1004 | /mnt/hdd/claude_morishita | **読めない** |

**`tomita` というユーザはこのホストに存在しない。** `/mnt/hdd/tomita` も
`/home/tomita` も無い。詳細は `DSP_INVENTORY.md` を参照。

daina は `sudo` グループに入っている (`groups=1002(daina),27(sudo)`)。

---

## 8. 再現コマンド

```bash
cd /mnt/hdd/daina/dsp
./.venv/bin/python -I -c "import numpy, scipy, pandas, sklearn, torch; print('ok')"
./.venv/bin/python -I -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
nvidia-smi
df -h /mnt/hdd
```
