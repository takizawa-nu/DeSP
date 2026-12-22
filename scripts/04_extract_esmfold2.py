"""ESMFold2-Fast で構造を作り、信頼度ヘッドの表現を取り出す。

冨田さんの設定 (Notion「特徴量集めと…」§2) に合わせる:
  ESMFold2-Fast、単一配列 (MSA なし)
  num_loops = 3, num_sampling_steps = 50, 拡散サンプル 8 本
  8 本のうち **pTM が最大のサンプル**を採用する

取り出すもの:
  ef2_conf_single_mean (384) = ConfidenceHead の row_attention_pooling 出力の残基平均
  esmfold2_plddt_ca    (1)   = plddt_ca の残基平均
  構造 PDB                   = ProteinMPNN の入力にする

--save-pair を付けると、さらに ConfidenceHead のペア表現そのものを保存する:
  pair (L, L, 256) = row_attention_pooling の **入力**。384 次元の single は
                     これを行方向に 1 回重み付き平均して線形に写しただけなので、
                     「どの残基対が不確かか」は pair にしか残っていない。
  pae  (L, L)      = 予測整列誤差 (Å)。出力 dict にすでにある
  pde  (L, L)      = 予測距離誤差 (Å)。同上
追加の計算はいらない。フックはもともとこの入力を受け取っている。
614 本で約 3.2 GiB 増えるので、既定では切ってある。

本研究のため、**平均する前の残基ごとの値も保存する**。

1 配列 1 ファイルで書くので、途中で止めても再開できる。

拡散サンプリングは確率的なので、**乱数の種を --seed で固定する**。
05_extract_mpnn.py と同じく、配列 1 本ごとに torch.manual_seed(seed) を呼ぶ。
こうすると途中で止めて再開しても、各配列の結果は実行順に依らない。

出力先は既定で種ごとに分かれる (data/features/esmfold2_seed0 など)。
既存の data/features/esmfold2 を上書きしたいときだけ --tag "" を明示する。

使い方:
  ./.venv/bin/python -I scripts/04_extract_esmfold2.py --device cpu --limit 1
  ./.venv/bin/python -I scripts/04_extract_esmfold2.py --device cuda --seed 0
  ./.venv/bin/python -I scripts/04_extract_esmfold2.py --device cuda --seed 1 --tag flow_s1
"""
import argparse
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"

# 冨田さんの設定
FOLD_KWARGS = dict(num_loops=3, num_diffusion_samples=8, num_sampling_steps=50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--csv", default=str(CSV),
                    help="配列の CSV (Name, sequence 列)。既定は論文の SI")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    # 拡散サンプリングの乱数の種。05_extract_mpnn.py と同じ書き方で、
    # 配列 1 本ごとに torch.manual_seed(seed) を呼ぶ。
    ap.add_argument("--seed", type=int, default=0)
    # 出力先の接尾辞。既定は種ごとに分ける (_seed0 など)。
    # --tag "" とした時だけ、既存の data/features/esmfold2 を使う。
    ap.add_argument("--tag", default=None,
                    help='出力先の接尾辞。既定は "seed<種>"。"" で接尾辞なし')
    # GPU のカーネルには実行ごとにゆらぐものがあり、同じ種で回し直しても
    # pTM が 0.001〜0.005 動く (flow/results/2026-12-18_seed-variation)。
    # これを止めると種だけが効くようになる。1.4〜1.7 倍遅くなる。
    # 併せて CUBLAS_WORKSPACE_CONFIG=:4096:8 を環境変数で渡すこと。
    ap.add_argument("--deterministic", action="store_true",
                    help="決定的なカーネルだけを使う (同じ種なら完全に再現する)")
    ap.add_argument("--no-pdb", action="store_true")
    # ペア表現 (L, L, 256) と PAE/PDE マップも保存する。計算は増えないが
    # 614 本で約 3.2 GiB 増えるので、要るときだけ付ける。
    ap.add_argument("--save-pair", action="store_true",
                    help="ConfidenceHead のペア表現と PAE/PDE マップも保存する")
    # ESMFold2 は fp8 の言語モデルで学習されている (model.py の set_esmc_precision
    # の注記)。既定の fp8 のままにする。計算能力 8.9 未満では upcast されるので
    # 数値は変わらず、記憶容量だけ減る。
    ap.add_argument("--esmc-precision", default="fp8",
                    choices=["fp8", "bf16", "fp32"])
    # ペア表現は長さの 2 乗 x 拡散サンプル 8 本で効くので、長い配列で VRAM が
    # 足りなくなる。既定のチャンクは 64。細かくすると遅くなるが載る。
    ap.add_argument("--chunk-size", type=int, default=0,
                    help="0 なら既定のまま")
    # ESM-C は forward の前半で使い終わる。そこで CPU に退避すると約 6 GB が
    # 空き、折りたたみと拡散がそれを使える (model.py の _offload_esmc)。
    # 本家のコメントに「pLDDT unchanged」と検証済みの記載がある。
    ap.add_argument("--no-offload", action="store_true",
                    help="ESM-C の退避をやめる (VRAM に余裕がある場合)")
    # 冨田さんは import の前に triton の op override を外している
    # (Notion「特徴量集めと…」§実行環境)。GB200 は計算能力 10.0 なので、
    # 既定のままだと fp8 の triton カーネルが実際に走る。外すと素の実装に落ちる。
    ap.add_argument("--no-triton", action="store_true",
                    help="triton の op override を外す (冨田さんと同じ)")
    # 冨田さんは transformers 5.19.0 の HF アダプタ経由で読み込んでいる。
    # こちらの既定は esm の EsmFold2Model (ネイティブ) である。
    ap.add_argument("--hf-adapter", action="store_true",
                    help="EsmFold2HFAdapter 経由で読む (transformers >= 5.16 が要る)")
    args = ap.parse_args()

    if args.no_triton:
        import torch._native.registry as _reg
        _reg.deregister_op_overrides(disable_dsl_names="triton")
        print("triton の op override を外した", flush=True)

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("決定的アルゴリズムを要求した "
              f"(CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')})",
              flush=True)

    tag = f"seed{args.seed}" if args.tag is None else args.tag
    suffix = f"_{tag}" if tag else ""
    OUT = ROOT / f"data/features/esmfold2{suffix}"
    PDB = ROOT / f"data/structures/esmfold2{suffix}"
    print(f"種 {args.seed}  出力先 {OUT.relative_to(ROOT)} / "
          f"{PDB.relative_to(ROOT)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    PDB.mkdir(parents=True, exist_ok=True)

    # EsmFold2HFAdapter.from_pretrained は upstream transformers 5.16 を要求するが
    # 手元は 4.57。ネイティブの EsmFold2Model が同じ infer_protein / output_to_pdb
    # を持っているので、そちらを使う。
    if args.hf_adapter:
        import transformers
        from esm.models.esmfold2 import EsmFold2HFAdapter as EsmFold2Model
        print(f"HF アダプタ経由 (transformers {transformers.__version__})", flush=True)
    else:
        from esm.models.esmfold2 import EsmFold2Model

    df = pd.read_csv(args.csv)
    rows = list(enumerate(zip(df["Name"], df["sequence"])))[args.start:]
    if args.limit:
        rows = rows[: args.limit]

    t0 = time.time()
    model = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2-Fast", device=args.device,
        esmc_precision=args.esmc_precision,
    ).eval()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"ESMFold2-Fast ロード {time.time()-t0:.1f} s "
          f"({n_par/1e9:.2f} B パラメータ, {args.device}, "
          f"LM {args.esmc_precision})", flush=True)
    if args.device == "cuda" and not args.no_offload:
        model._offload_esmc = True
        print("  ESM-C を forward ごとに CPU へ退避する", flush=True)
    if args.chunk_size:
        model.set_chunk_size(args.chunk_size)
        print(f"  チャンク {args.chunk_size}", flush=True)
    if args.device == "cuda":
        print(f"  VRAM 使用 {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # ConfidenceHead の row_attention_pooling の出力が ef2_conf_single_mean の元。
    # 名前で探す。層の属性パスを決め打ちにしない。
    targets = [m for n, m in model.named_modules()
               if n.endswith("confidence_head.row_attention_pooling")]
    assert len(targets) == 1, f"row_attention_pooling が {len(targets)} 個見つかった"
    # inp[0] が row_attention_pooling の入力 = ペア表現 (サンプル数, L, L, 256)。
    # out が今までどおりの single (サンプル数, L, 384)。
    grabbed = {}
    targets[0].register_forward_hook(
        lambda mod, inp, out: grabbed.update(single=out.detach(),
                                             pair=inp[0].detach())
    )

    done = skipped = 0
    for i, (name, seq) in rows:
        dst = OUT / f"{i:04d}.npz"
        if dst.exists():
            skipped += 1
            continue
        ts = time.time()
        torch.manual_seed(args.seed)      # 拡散サンプリングの乱数を固定する
        grabbed.clear()
        with torch.no_grad():
            out = model.infer_protein(seq, **FOLD_KWARGS)

        ptm = out["ptm"].detach().float().cpu().numpy().reshape(-1)
        best = int(ptm.argmax())                      # pTM 最大のサンプル
        single = grabbed["single"]                    # (サンプル数, L, 384)
        assert single.shape[0] == len(ptm), f"{single.shape} vs ptm {ptm.shape}"
        assert single.shape[1] == len(seq), f"L={single.shape[1]} vs 配列長 {len(seq)}"
        assert single.shape[2] == 384, f"次元 {single.shape[2]}"
        single_b = single[best].float().cpu().numpy()            # (L, 384)
        plddt_ca = out["plddt_ca"].detach().float().cpu().numpy()[best]  # (L,)

        fields = dict(
            single=single_b.astype(np.float16),       # 平均する前
            plddt_ca=plddt_ca.astype(np.float32),     # 平均する前
            ptm=ptm.astype(np.float32),               # 8 本ぶん
            best=np.int32(best),
            length=np.int32(len(seq)),
        )

        if args.save_pair:
            # pair は fp32 のまま GPU にある。pTM 最大の 1 本だけ落とす。
            pair = grabbed["pair"]                    # (サンプル数, L, L, 256)
            assert pair.shape[0] == len(ptm), f"{pair.shape} vs ptm {ptm.shape}"
            assert pair.shape[1] == pair.shape[2] == len(seq), f"{pair.shape}"
            fields["pair"] = pair[best].float().cpu().numpy().astype(np.float16)
            # PAE / PDE は出力 dict にすでにある (ConfidenceHead._finish)。
            for k in ("pae", "pde"):
                m = out[k].detach().float().cpu().numpy()
                assert m.shape[-2:] == (len(seq), len(seq)), f"{k}: {m.shape}"
                m = m.reshape(-1, len(seq), len(seq))
                assert m.shape[0] == len(ptm), f"{k}: {m.shape} vs ptm {ptm.shape}"
                fields[k] = m[best].astype(np.float16)

        np.savez_compressed(dst, **fields)

        if not args.no_pdb:
            # output_to_pdb はサンプル 0 を描く。pTM 最大のものを 0 番に入れ替える。
            o = dict(out)
            c = o["sample_atom_coords"]
            if c.dim() == 4:
                idx = [best] + [k for k in range(c.shape[1]) if k != best]
                o["sample_atom_coords"] = c[:, idx]
            p = o["plddt"]
            idx2 = [best] + [k for k in range(p.shape[0]) if k != best]
            o["plddt"] = p[idx2]
            (PDB / f"{i:04d}_{name}.pdb").write_text(model.output_to_pdb(o))

        done += 1
        el = time.time() - ts
        print(f"  [{i:3d}] {name[:28]:28s} L={len(seq):3d} "
              f"pTM={ptm[best]:.3f}(第{best}) pLDDT={plddt_ca.mean():.3f} "
              f"{el:.1f}s", flush=True)

    (OUT / "spec.json").write_text(json.dumps({
        "model": "biohub/ESMFold2-Fast",
        "fold_kwargs": FOLD_KWARGS,
        "sample_selection": "pTM 最大",
        "seed": args.seed,
        "seed_scope": "配列 1 本ごとに torch.manual_seed(seed)",
        "deterministic": args.deterministic,
        "no_triton": args.no_triton,
        "hf_adapter": args.hf_adapter,
        "esmc_precision": args.esmc_precision,
        "offload_esmc": (args.device == "cuda" and not args.no_offload),
        "single": "ConfidenceHead.row_attention_pooling の出力 (384 次元)",
        "plddt_ca": "plddt_ca (代表原子 = CA の pLDDT)",
        "save_pair": args.save_pair,
        "pair": ("ConfidenceHead.row_attention_pooling の入力 (L, L, 256)。"
                 "pTM 最大の 1 本だけ" if args.save_pair else None),
        "pae_pde": ("予測整列誤差 / 予測距離誤差 (L, L) Å。pTM 最大の 1 本だけ"
                    if args.save_pair else None),
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"\n完了 {done} 本 (既存を飛ばした: {skipped}) 所要 {(time.time()-t0)/60:.1f} 分")


if __name__ == "__main__":
    main()
