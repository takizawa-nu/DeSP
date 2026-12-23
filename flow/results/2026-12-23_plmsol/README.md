# 外部の可溶性予測器 PLM_Sol を特徴量に足す

2026-12-23。ジョブ 263959（t2-mig、予測）/ 263969（t2-share、評価）。

## なぜやったか

手元の 3,201 次元は `soluble` を当てる力が弱い。研究単位 LOO で **AUROC 0.611**
（SD 0.097、7 研究）しか出ない。これは手元の目標のなかで `expressed`（0.401）の次に低い。

PLM_Sol（Zhang et al., *Briefings in Bioinformatics* 25(5), bbae404, 2024）は、
大腸菌での可溶性だけを 78,031 本で学んだ道具である。手元に無い材料を持っている見込みがある。

PLM_Sol の構え:

- ProtT5-XL-UniRef50（3B、24 層）を**凍結**して残基ごとの表現 L×1024 を取る
- biLSTM（1024 → 256 双方向）で L×512 にする
- 幅 9 / 6 / 3 の 1 次元畳み込みを並列にかけ、それぞれ配列方向に最大値を取る
- 512×3 = 1,536 を連結して線形 1 層 + シグモイド → 可溶の確率

論文の成績（独立試験集合 4,000 本）: AUC 0.8342 / 正解率 0.7299 / F1 0.7542 / MCC 0.4690。
比べた 7 本（Protein_sol・SKADE・SWI・SoluProt・EPSOL・NetSolP・DeepSoluE）すべてに勝っている。

## 入れ方

公式の流れは bio_embeddings で `.h5` を作ってから `inference.py` に食わせる形だが、
bio_embeddings は aarch64 に入らない。そこで

- ProtT5 の埋め込みを `transformers` から直接取る（`T5EncoderModel`、fp32）
- 分類の頭だけを公式の重み `model_param.t7` から読み込む

という形で同じ計算をやり直した。頭の形は公式の `models/biLSTM_TextCNN.py` と同じにして、
`load_state_dict(..., strict=True)` を通している（パラメータ 7,347,201）。

埋め込みの作り方は bio_embeddings の `ProtTransT5XLU50Embedder` に合わせた。
U / Z / O / B を X に置き換え、残基の間に空白を入れ、`add_special_tokens=True` で
末尾に `</s>` を付け、encoder の `last_hidden_state` の先頭 L 残基分を取る。

取得元:

- PLM_Sol V1.1: Zenodo record 12881509（`Violet969/PLM_Sol-V1.1.zip`、41.5 MB）
  → `/home/a958995/ext/plmsol_src/Violet969-PLM_Sol-3589a95/`
  学習・検証・試験の FASTA（UESolDS 全 78,031 本）が同梱されている
- ProtT5-XL-UniRef50: HuggingFace `Rostlab/prot_t5_xl_uniref50`（`pytorch_model.bin` 11.28 GB）
  → `HF_HOME=/home/a958995/hf`
- `sentencepiece` 0.2.0 の aarch64 wheel を `envs/dsp-sif` に展開（T5Tokenizer に要る）

## 答え合わせ（再実装が正しいか）

PLM_Sol 自身の試験集合 4,000 本（可溶 2,000 / 不溶 2,000）を流した。140 秒。

| 指標 | この再実装 | 論文 | 差 |
| --- | --- | --- | --- |
| AUC | **0.83439** | 0.8342 | +0.0002 |
| 正解率 | **0.72975** | 0.7299 | −0.0002 |
| F1 | **0.75415** | 0.7542 | −0.0000 |
| MCC | **0.46883** | 0.4690 | −0.0002 |

混同行列は TP 1658 / TN 1261 / FP 739 / FN 342。

**4 指標とも小数第 4 位で一致した。** 埋め込みの取り方も分類の頭も正しく再現できている。
残る差は浮動小数点の精度（こちらは fp32）の範囲。

## 漏洩の確認

UESolDS は「PDB（2023 年 3 月版）で大腸菌を発現宿主とする配列」をまとめて
**Sol（可溶）として**取り込んでいる。手元の CSV には `pdb` 列が TRUE の設計が 44 本あり、
**44 本とも成功、43/44 が可溶、不溶側は 0 本**。この 44 本か近縁が学習データに
入っていると、PLM_Sol は成功側だけを言い当てることになる。

614 配列を UESolDS 78,031 本すべてに当てた（`plmsol_overlap.py`。6-mer で候補を絞り、
BLOSUM62 のアフィンギャップ Smith-Waterman で同一率と被覆率を出す）。

| 同一率（被覆 70% 以上） | 全分割 | 学習分割（train+validation） | 試験分割 |
| --- | --- | --- | --- |
| 95% 以上 | 36 | 20 | 16 |
| **90% 以上** | **41** | **20** | 21 |
| 75% 以上 | 50 | 24 | 26 |
| 50% 以上 | 115 | 68 | 47 |
| 25% 以上 | 179 | 120 | 59 |

**完全一致が 1 件**（`BH_10` → `train/PDB_230301_93540`、ラベル A-1）。

**同一率 75% 以上で当たった 50 件は、当たった相手が 50 件とも A-1（可溶）だった。**
A-0（不溶）は 1 件も無い。25% 以上まで広げると A-1 が 150、A-0 が 29。

学習分割に 90% 以上で当たった **20 本の内訳**:

| | 当たり（20 本） | 外れ |
| --- | --- | --- |
| 実験の成否 | **成功 20 / 不成功 0**（成功率 1.000） | 成功率 0.436 |
| 可溶 | **可溶 20 / 不溶 0**（可溶率 1.000） | 可溶率 0.867 |
| `pdb` 列 | TRUE 16 / FALSE 4 | — |

20 本 = 614 の 3.26%。成功 269 本の 7.4%、可溶 462 本の 4.3% にあたる。
研究別では Koepnick_2019 が 4 本、Lin_2015・Minami_2021・Sakuma_2021 が 3 本ずつ。

→ この 20 本を**評価からも学習からも外した版**を別条件として測った（240〜245）。
名前は `contaminated_train90.txt` に置いてある。

## 結果 1: 614 設計に流した確率

614 本で 11 秒。

| | 値 |
| --- | --- |
| 平均 | 0.9558 |
| SD | 0.0542 |
| 最小 / 中央 / 最大 | 0.6336 / 0.9772 / 0.9986 |
| **0.5 以上の割合** | **1.0000** |

**614 本すべてが「可溶」側に振り切れた。** 閾値 0.5 での正解率は 462/541 = 0.854 になるが、
これは「全部可溶と言う」だけで出る数字で、見分けたことにはならない。
分位点も 5% で 0.848、25% で 0.948 と 1 に寄っている。

走らせる前に見込んでいた通りである。614 本はデノボ設計で、荷電残基（D+E+K+R）が
**40.5%**、天然タンパク質のおよそ 23.6% の 1.7 倍ある。GRAVY は −0.93。
PLM_Sol が学んだ「可溶とはどういう配列か」から見ると、どれも可溶に見える。

ただし**順位には情報が残っている**（下）。

PLM_Sol の確率と、単純な配列の量との Spearman 相関:

| 量 | 相関 |
| --- | --- |
| 負電荷 DE の割合 | +0.230 |
| 荷電 DEKR の割合 | +0.199 |
| 正電荷 KR の割合 | +0.175 |
| ESMFold pLDDT | +0.161 |
| 疎水 AVLIFMW の割合 | +0.085 |
| GRAVY | −0.080 |
| 長さ | +0.015 |

**どれも弱い。** いちばん強い負電荷でも +0.23 しかないので、この確率は
電荷や長さを読んでいるだけではない。ProtT5 由来の何かを使っている。

## 結果 2: 確率 1 次元だけの素の見分け力

PLM_Sol は外から来た固定の点数なので、学習は要らない。そのまま AUROC を取れる。

| 目標 | n | まとめて | **研究ごとの平均** | SD | 研究数 | 手元の 3,201 次元 |
| --- | --- | --- | --- | --- | --- | --- |
| `soluble` | 541 | 0.692 | **0.611** | 0.157 | 7 | **0.611** |
| `success` | 614 | 0.719 | **0.626** | 0.119 | 11 | 0.802 |
| `monomeric` | 426 | 0.663 | **0.631** | 0.126 | 9 | 0.668 |
| `expressed` | 597 | 0.679 | **0.554** | 0.221 | 6 | 0.401 |

**`soluble` では、外部の道具の 1 次元が、手元の 3,201 次元とぴったり同じ 0.611 を出した。**

研究ごとの内訳（`soluble`）:

| 研究 | n | 可溶 | AUROC |
| --- | --- | --- | --- |
| Koepnick_2019 | 133 | 99 | 0.772 |
| Koga_2012 | 42 | 38 | 0.763 |
| Sakuma_2021 | 40 | 34 | 0.755 |
| Dou_2018 | 41 | 29 | 0.612 |
| Minami_2021 | 60 | 56 | 0.500 |
| Lin_2015 | 48 | 45 | 0.489 |
| **Koga_2021** | 88 | 72 | **0.387** |

**研究によって 0.387 から 0.772 まで振れる。** Koga_2021 では当て推量より悪い。
SD 0.157 は手元の 3,201 次元の 0.097 より大きく、7 研究平均の床は 0.157/√7 = 約 0.059 になる。

汚染 20 本を抜いても、まとめた AUROC は `soluble` 0.692 → 0.686、
`success` 0.719 → 0.712 としか動かない。**汚染はこの数字を作っている原因ではない。**
20 本の確率の平均は 0.9837（最小 0.9210）、それ以外は 0.9548 で、やや高いが外れ値ではない。

## 結果 3: 3,201 次元に足したとき

（評価ジョブ 263969 の結果を書く）

## 再現のしかた

```bash
# 1. PLM_Sol を取る
mkdir -p /home/a958995/ext/plmsol_dl/v11 && cd /home/a958995/ext/plmsol_dl/v11
curl -sL -o PLM_Sol-V1.1.zip \
  "https://zenodo.org/api/records/12881509/files/Violet969/PLM_Sol-V1.1.zip/content"
python3 -I -c "import zipfile; zipfile.ZipFile('PLM_Sol-V1.1.zip').extractall('/home/a958995/ext/plmsol_src')"

# 2. ProtT5 を取る (11.28 GB)
HF_HOME=/home/a958995/hf /home/a958995/envs/dsp/bin/python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('Rostlab/prot_t5_xl_uniref50', allow_patterns=[
  'pytorch_model.bin','config.json','spiece.model',
  'tokenizer_config.json','special_tokens_map.json'])"

# 3. sentencepiece の aarch64 wheel を venv に展開
/home/a958995/envs/dsp/bin/python -I -m pip download sentencepiece \
  --only-binary=:all: --platform manylinux2014_aarch64 --python-version 3.12 \
  --implementation cp --abi cp312 -d /home/a958995/ext/wheels
python3 -I -c "import zipfile; zipfile.ZipFile(
  '/home/a958995/ext/wheels/sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl'
  ).extractall('/home/a958995/envs/dsp-sif/lib/python3.12/site-packages')"

# 4. 漏洩の確認 (ログインノードで 3 分ほど)
python3 -I flow/scripts/plmsol_overlap.py \
  --fasta-dir /home/a958995/ext/plmsol_src/Violet969-PLM_Sol-3589a95/embedding_dataset \
  --out flow/results/2026-12-23_plmsol/overlap.json

# 5. 614 設計に流す + 答え合わせ
qsub flow/scripts/plmsol_run.sh

# 6. 評価
qsub -q t2-share flow/scripts/plmsol_eval.sh
```
