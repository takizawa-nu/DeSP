"""ESM C の残基ごと表現を取り出して保存する。

冨田さんの `esmc6b_mean` の仕様に合わせる:
  - 最終層の、最終 norm 後の表現 (= esm の `embeddings` / `last_hidden_state`)
  - BOS / EOS を除外
  - 残基平均したものが `esmc6b_mean` (2,560 次元)

本研究のために、**平均する前の残基ごとの表現も保存する**。
可変長なので全配列を 1 本に連結し、offsets で切り出す形にする。

出力 (data/features/<model>/):
  per_residue.npy  (総残基数, D) fp16   連結した残基ごと表現
  offsets.npy      (N+1,)        int64  per_residue[offsets[i]:offsets[i+1]] が i 番目
  mean.npy         (N, D)        fp32   残基平均。冨田さんの *_mean に相当
  names.json                            行の順序 (CSV の Name) と仕様の記録

--save-ends を付けると、捨てている両端も保存する。

  bos.npy          (N, D)        fp32   BOS (= CLS) の表現
  eos.npy          (N, D)        fp32   EOS の表現

さらに data/features/<name>_cls/ と <name>_eos/ に、それぞれを mean.npy という
名前で書き出す。03_eval_features.py は <dir>/mean.npy しか読まないので、
--features にそのまま渡せるようにするための置き方である (中身は平均ではない)。

使い方:
  ./.venv/bin/python -I scripts/02_extract_esmc.py --model esmc_600m --device cuda
  ./.venv/bin/python -I scripts/02_extract_esmc.py --model esmc_6b   --device cpu
"""
import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esmc_600m")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 本だけ (検証用)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"],
                    help="auto は esm に任せる (cpu なら fp32、cuda なら bf16)。"
                         "fp32 を cuda で使うときは CPU に載せてから移す (重み 23.7 GiB)")
    ap.add_argument("--save-ends", action="store_true",
                    help="捨てている BOS (CLS) と EOS の表現も保存する")
    ap.add_argument("--out-name", default="",
                    help="data/features/<ここ> に書く。既定は --model と同じ")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig

    df = pd.read_csv(CSV)
    if args.limit:
        df = df.head(args.limit)
    seqs = df["sequence"].tolist()
    names = df["Name"].tolist()
    print(f"{len(seqs)} 配列、総残基数 {sum(map(len, seqs)):,}")

    t0 = time.time()
    # device は必ず from_pretrained に渡す。省略すると CUDA があれば CUDA に載せ
    # ようとするので、6B (fp32 で 23.7 GB) は .to("cpu") に到達する前に OOM する。
    # CPU のときは dtype=None (fp32)、CUDA のときは bf16 にキャストされる。
    if args.dtype == "fp32" and args.device != "cpu":
        # from_pretrained に cuda を渡すと bf16 にされるので、CPU に載せてから移す
        client = ESMC.from_pretrained(args.model, device="cpu", use_flash_attn=False)
        client = client.to(torch.float32).to(args.device).eval()
    else:
        client = ESMC.from_pretrained(
            args.model, device=args.device, use_flash_attn=False
        ).eval()
        if args.dtype == "bf16":
            client = client.to(torch.bfloat16)
    dev = next(client.parameters()).device
    dt = next(client.parameters()).dtype
    n_par = sum(p.numel() for p in client.parameters())
    print(f"{args.model} ロード {time.time()-t0:.1f} s  "
          f"({n_par/1e9:.2f} B パラメータ, {dev}, {dt})")
    assert dev.type == args.device, f"載った先が違う: {dev} != {args.device}"

    cfg = LogitsConfig(sequence=False, return_embeddings=True)
    chunks, lengths = [], []
    bos, eos = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(seqs):
            out = client.logits(client.encode(ESMProtein(sequence=s)), cfg)
            e = out.embeddings[0]              # (L+2, D): BOS + 残基 + EOS
            assert e.shape[0] == len(s) + 2, f"{e.shape} vs len {len(s)}"
            if args.save_ends:
                # 両端は 1 本につき 1 ベクトルしかないので fp32 のまま持つ
                bos.append(e[0].float().cpu().numpy())
                eos.append(e[-1].float().cpu().numpy())
            e = e[1:-1]                        # BOS/EOS を除外 -> (L, D)
            chunks.append(e.float().cpu().numpy().astype(np.float16))
            lengths.append(len(s))
            if (i + 1) % 25 == 0 or i + 1 == len(seqs):
                el = time.time() - t0
                print(f"  {i+1}/{len(seqs)}  {el:.0f}s 経過  "
                      f"残り約 {el/(i+1)*(len(seqs)-i-1)/60:.1f} 分", flush=True)

    per_res = np.concatenate(chunks, axis=0)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    mean = np.stack([c.astype(np.float32).mean(axis=0) for c in chunks])
    assert per_res.shape[0] == offsets[-1] == sum(lengths)
    assert mean.shape == (len(seqs), per_res.shape[1])

    # --limit は検証用。本番の特徴量を上書きしないよう別ディレクトリに書く。
    name = args.out_name or args.model
    if args.limit:
        name = f"{name}_limit{args.limit}"
    out = ROOT / "data/features" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "per_residue.npy", per_res)
    np.save(out / "offsets.npy", offsets)
    np.save(out / "mean.npy", mean)

    if args.save_ends:
        B = np.stack(bos).astype(np.float32)
        E = np.stack(eos).astype(np.float32)
        assert B.shape == E.shape == mean.shape, (B.shape, E.shape, mean.shape)
        np.save(out / "bos.npy", B)
        np.save(out / "eos.npy", E)
        # 03_eval_features.py は <dir>/mean.npy しか読まないので、
        # そこに置いて --features から指せるようにする (中身は平均ではない)
        for sub, arr, what in [("cls", B, "BOS (CLS) の表現"), ("eos", E, "EOS の表現")]:
            d = ROOT / "data/features" / f"{name}_{sub}"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "mean.npy", arr)
            (d / "names.json").write_text(json.dumps({
                "model": args.model, "device": args.device, "dtype": str(dt),
                "parent": name, "dim": int(arr.shape[1]),
                "spec": f"最終層・最終 norm 後の {what}。平均ではない。"
                        "ファイル名が mean.npy なのは 03_eval_features.py の都合。",
            }, ensure_ascii=False, indent=1), encoding="utf8")
            print(f"  -> {d.relative_to(ROOT)}/mean.npy  ({arr.shape[1]} 次元)")

    (out / "names.json").write_text(json.dumps({
        "model": args.model,
        "device": args.device,
        "dtype": str(dt),
        "n_sequences": len(seqs),
        "n_residues": int(per_res.shape[0]),
        "dim": int(per_res.shape[1]),
        "spec": "最終層・最終 norm 後 (esm の embeddings / last_hidden_state)。BOS/EOS 除外。",
        "save_ends": bool(args.save_ends),
        "names": names,
    }, ensure_ascii=False, indent=1), encoding="utf8")

    mb = per_res.nbytes / 2**20
    print(f"\nper_residue {per_res.shape} fp16 = {mb:.0f} MiB")
    print(f"mean        {mean.shape} fp32")
    print(f"所要 {(time.time()-t0)/60:.1f} 分 -> {out}")


if __name__ == "__main__":
    main()
