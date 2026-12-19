"""ESMFold2 が作った構造に ProteinMPNN を当て、内部表現を取り出す。

冨田さんの仕様 (Notion「特徴量集めと…」):
  mpnn_enc_mean (128) = エンコーダー最終層のノード表現の残基平均
  mpnn_dec_mean (128) = デコーダー最終層の隠れ状態 (W_out の入力) の残基平均
  重みは v_48_020 (protein_mpnn_run.py の既定)

コードの該当箇所 (protein_mpnn_utils.py):
  1069  h_V, h_E = layer(h_V, h_E, ...)   エンコーダー層ループ -> ここの h_V が enc
  1098  logits = self.W_out(h_V)          この入力の h_V が dec

どちらもフックで取る。backbone_noise は既定の 0.00 (座標に雑音を足さない)。
デコード順は乱数なので、種を固定する。

入力の構造と出力先は --struct-tag / --tag で切り替える。既定は接尾辞なしで、
これまでと同じ data/structures/esmfold2 を読み data/features/mpnn_ef2 に書く。
ProteinMPNN の置き場所は --mpnn-dir (または環境変数 DSP_MPNN_DIR) で指定する。

使い方:
  ./.venv/bin/python -I scripts/05_extract_mpnn.py --device cuda
  ./.venv/bin/python -I scripts/05_extract_mpnn.py --device cuda \
      --mpnn-dir /home/a958995/ProteinMPNN --struct-tag flow_s0
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
MPNN_DEFAULT = os.environ.get("DSP_MPNN_DIR", "/mnt/hdd/daina/ProteinMPNN")
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--csv", default=str(CSV),
                    help="配列の CSV (Name, sequence 列)。既定は論文の SI")
    ap.add_argument("--weights", default="v_48_020")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mpnn-dir", default=MPNN_DEFAULT)
    # 読む構造。data/structures/esmfold2<接尾辞> を指す。既定は接尾辞なし。
    ap.add_argument("--struct-tag", default="")
    # 出力先 data/features/mpnn_ef2<接尾辞>。既定は --struct-tag と同じ。
    ap.add_argument("--tag", default=None)
    # デコーダーの経路。forward = 教師強制 (冨田さんの仕様)。
    # uncond = unconditional_probs (配列情報なし、デコード順にも依存しない)。
    ap.add_argument("--mode", default="forward", choices=["forward", "uncond"])
    args = ap.parse_args()

    MPNN = pathlib.Path(args.mpnn_dir)
    sfx_in = f"_{args.struct_tag}" if args.struct_tag else ""
    tag_out = args.struct_tag if args.tag is None else args.tag
    sfx_out = f"_{tag_out}" if tag_out else ""
    PDB = ROOT / f"data/structures/esmfold2{sfx_in}"
    OUT = ROOT / f"data/features/mpnn_ef2{sfx_out}"
    print(f"構造 {PDB.relative_to(ROOT)} -> 特徴量 {OUT.relative_to(ROOT)} "
          f"(デコード順の種 {args.seed})", flush=True)

    sys.path.insert(0, str(MPNN))
    from protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize

    dev = torch.device(args.device)
    ckpt_path = MPNN / "vanilla_model_weights" / f"{args.weights}.pt"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = ProteinMPNN(
        ca_only=False, num_letters=21, node_features=128, edge_features=128,
        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.00,                 # protein_mpnn_run.py の既定
        k_neighbors=ck["num_edges"],
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(dev).eval()
    print(f"{args.weights}: 辺 {ck['num_edges']}, 雑音 {ck['noise_level']}", flush=True)

    grabbed = {}
    # エンコーダー最終層の出力は (h_V, h_E)。h_V が欲しい方。
    model.encoder_layers[-1].register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("enc", o[0].detach())
    )
    # W_out の「入力」がデコーダー最終層の隠れ状態。
    model.W_out.register_forward_pre_hook(
        lambda m, i: grabbed.__setitem__("dec", i[0].detach())
    )

    df = pd.read_csv(args.csv)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(enumerate(zip(df["Name"], df["sequence"])))
    if args.limit:
        rows = rows[: args.limit]

    t0 = time.time()
    done = skipped = 0
    for i, (name, seq) in rows:
        dst = OUT / f"{i:04d}.npz"
        if dst.exists():
            skipped += 1
            continue
        pdb = PDB / f"{i:04d}_{name}.pdb"
        if not pdb.exists():
            print(f"  [{i:3d}] 構造が無い: {pdb.name}", flush=True)
            continue

        pdb_dict_list = parse_PDB(str(pdb), ca_only=False)
        batch = [pdb_dict_list[0]]
        (X, S, mask, lengths, chain_M, chain_encoding_all, _, _, _, _,
         chain_M_pos, _, residue_idx, _, _, _, _, _, _, _) = tied_featurize(
            batch, dev, {batch[0]["name"]: (["A"], [])}, None, None, None, None, None,
            ca_only=False)

        torch.manual_seed(args.seed)          # デコード順の乱数を固定する
        randn = torch.randn(chain_M.shape, device=dev)
        grabbed.clear()
        with torch.no_grad():
            if args.mode == "uncond":
                # 配列情報を使わない経路。デコード順の乱数も入らない。
                model.unconditional_probs(X, mask, residue_idx, chain_encoding_all)
            else:
                model(X, S, mask, chain_M * chain_M_pos, residue_idx,
                      chain_encoding_all, randn)

        m = mask[0].bool().cpu().numpy()
        enc = grabbed["enc"][0].float().cpu().numpy()[m]    # (L, 128)
        dec = grabbed["dec"][0].float().cpu().numpy()[m]    # (L, 128)
        assert enc.shape == (len(seq), 128), f"enc {enc.shape} vs 配列長 {len(seq)}"
        assert dec.shape == (len(seq), 128), f"dec {dec.shape}"
        np.savez_compressed(dst, enc=enc.astype(np.float16),
                            dec=dec.astype(np.float16), length=np.int32(len(seq)))
        done += 1
        if done % 25 == 0 or done == 1:
            print(f"  {done} 本  {time.time()-t0:.0f}s", flush=True)

    (OUT / "spec.json").write_text(json.dumps({
        "weights": args.weights, "backbone_noise": 0.0, "seed": args.seed,
        "mpnn_dir": str(MPNN),
        "structures": f"ESMFold2-Fast (pTM 最大のサンプル) {PDB.relative_to(ROOT)}",
        "mode": args.mode,
        "enc": "encoder_layers[-1] の出力 h_V (128)",
        "dec": ("W_out の入力 h_V (128)" if args.mode == "forward"
                else "unconditional_probs の W_out の入力 h_V (128)"),
    }, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"\n完了 {done} 本 (飛ばした: {skipped}) 所要 {(time.time()-t0)/60:.1f} 分")


if __name__ == "__main__":
    main()
