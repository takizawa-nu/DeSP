#!/usr/bin/env python3
"""PLM_Sol (Zhang et al., Brief Bioinform 2024) を 614 設計に流して可溶性の確率を出す。

PLM_Sol の構え:
  ProtT5-XL-UniRef50 を凍結して残基ごとの表現 (L x 1024) を取り、
  biLSTM (1024 -> 256 双方向) に通して L x 512 にし、
  幅 9 / 6 / 3 の 1 次元畳み込みを並列にかけて、それぞれ配列方向に最大値を取り、
  512 x 3 = 1,536 を連結して線形 1 層 + シグモイド。出てくるのは可溶の確率。

公式の実装は bio_embeddings で .h5 を作ってから inference.py に食わせる流れだが、
bio_embeddings は aarch64 に入らないので、ここでは

  * ProtT5 の埋め込みを transformers から直接取り
  * 分類の頭だけを公式の重み (model_param.t7) から読み込む

という形で同じ計算をやり直す。頭の形は公式の models/biLSTM_TextCNN.py と同じで、
load_state_dict を strict=True で通すことで、形が合っていることを確かめている。

埋め込みの作り方は bio_embeddings の ProtTransT5XLU50Embedder に合わせてある:
  * U / Z / O / B を X に置き換える
  * 残基の間に空白を入れる
  * add_special_tokens=True (末尾に </s> が付く)
  * encoder の last_hidden_state の先頭 L 残基分を取る (</s> は捨てる)

再実装が正しいかは --fasta で PLM_Sol 自身の試験集合 (4,000 本) を流し、
論文の AUC 0.8342 / 正解率 0.7299 / MCC 0.4690 を再現できるかで確かめる。

使い方:
  # 614 設計
  python 22_plmsol_predict.py --plmsol-dir <展開先> --out-tag plmsol_s0det
  # 答え合わせ
  python 22_plmsol_predict.py --plmsol-dir <展開先> \
      --fasta <展開先>/embedding_dataset/test_dataset.fasta \
      --out-json flow/results/2026-12-23_plmsol/testset_check.json
"""
import argparse
import csv
import json
import pathlib
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/garcia_si/PRO-35-e70453-s002.csv"
T5_NAME = "Rostlab/prot_t5_xl_uniref50"


class BiLSTMTextCNN(nn.Module):
    """公式の models/biLSTM_TextCNN.py と同じ形。重みをそのまま読めるようにしてある。

    入力 x は [B, 1024, L]。公式の collate が permute してこの向きで渡すため。
    公式の forward は mask を受け取るが中では一度も使っていないので、ここでは取らない
    (1 本ずつ流すので詰め物も無い)。
    """

    def __init__(self, embeddings_dim: int = 1024):
        super().__init__()
        hidden_size = 256
        self.lstm = nn.LSTM(embeddings_dim, hidden_size,
                            bidirectional=True, batch_first=True)
        num_channels = [512, 512, 512]
        kernel_sizes = [9, 6, 3]
        self.dropout = nn.Dropout(0.25)
        self.convs = nn.ModuleList(
            nn.Conv1d(embeddings_dim // 2, c, k)
            for c, k in zip(num_channels, kernel_sizes))
        self.decoder = nn.Linear(sum(num_channels), 1)
        self.softmax = nn.Sigmoid()

    def forward(self, x):
        x = x.permute(0, 2, 1)                       # [B, L, 1024]
        lstm_output, _ = self.lstm(x)                # [B, L, 512]
        lstm_output = lstm_output.permute(0, 2, 1)   # [B, 512, L]
        pooled = [torch.max(conv(lstm_output), dim=2)[0] for conv in self.convs]
        combined = torch.cat(pooled, dim=1)          # [B, 1536]
        return self.softmax(self.decoder(self.dropout(combined)))


def load_head(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = BiLSTMTextCNN()
    model.load_state_dict(state, strict=True)   # 形が違えばここで落ちる
    model.eval().to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"分類の頭を読み込んだ: {path}  パラメータ {n:,}", file=sys.stderr)
    return model


def load_t5(device, dtype):
    from transformers import T5EncoderModel, T5Tokenizer
    tok = T5Tokenizer.from_pretrained(T5_NAME, do_lower_case=False)
    enc = T5EncoderModel.from_pretrained(T5_NAME, torch_dtype=dtype)
    enc.eval().to(device)
    # 1 残基 1 トークンになっているかを確かめる
    ids = tok("M E T K", add_special_tokens=True)["input_ids"]
    assert len(ids) == 5, f"トークン化がおかしい: {ids}"
    print(f"ProtT5 を読み込んだ ({dtype})。'M E T K' -> {ids}", file=sys.stderr)
    return tok, enc


@torch.no_grad()
def embed(seq, tok, enc, device):
    s = " ".join(re.sub(r"[UZOB]", "X", seq.upper()))
    b = tok(s, add_special_tokens=True, return_tensors="pt")
    out = enc(input_ids=b["input_ids"].to(device),
              attention_mask=b["attention_mask"].to(device)).last_hidden_state
    return out[0, :len(seq)]            # 末尾の </s> を落とす -> [L, 1024]


def read_fasta(path):
    name, buf = None, []
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(buf)
            name, buf = line[1:], []
        elif line:
            buf.append(line)
    if name is not None:
        yield name, "".join(buf)


def auroc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sr = s[order]
    i = 0
    while i < len(sr):                       # 同値は平均順位にする
        j = i
        while j + 1 < len(sr) and sr[j + 1] == sr[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plmsol-dir", required=True,
                    help="PLM_Sol を展開したディレクトリ (model_param/model_param.t7 を含む)")
    ap.add_argument("--fasta", default=None,
                    help="指定すると CSV ではなくこの FASTA を流す (答え合わせ用)")
    ap.add_argument("--out-tag", default="plmsol_s0det",
                    help="CSV を流したときの出力先 data/features/<tag>/")
    ap.add_argument("--out-json", default=None, help="FASTA を流したときの書き出し先")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available()
                          or args.device == "cpu" else "cpu")
    dtype = getattr(torch, args.dtype)
    head = load_head(pathlib.Path(args.plmsol_dir) / "model_param/model_param.t7", device)
    tok, enc = load_t5(device, dtype)

    # --- 流すものを決める ---
    if args.fasta:
        items, labels = [], []
        for head_line, seq in read_fasta(args.fasta):
            items.append((head_line.split()[0], seq.upper()))
            labels.append(1 if head_line.split()[-1] == "A-1" else 0)
    else:
        rows = list(csv.DictReader(open(CSV)))
        items = [(r["Name"].strip(), r["sequence"].strip().upper()) for r in rows]
        labels = None
    if args.limit:
        items = items[:args.limit]
        labels = labels[:args.limit] if labels else None
    print(f"流す本数: {len(items)}", file=sys.stderr)

    probs = np.zeros(len(items), dtype=np.float64)
    t0 = time.time()
    for i, (name, seq) in enumerate(items):
        e = embed(seq, tok, enc, device)                 # [L, 1024]
        x = e.T.unsqueeze(0).float()                     # [1, 1024, L]
        probs[i] = float(head(x).item())
        if (i + 1) % 100 == 0 or i + 1 == len(items):
            el = time.time() - t0
            print(f"  {i+1}/{len(items)}  {el:.0f}s  "
                  f"(残り約 {el/(i+1)*(len(items)-i-1):.0f}s)", file=sys.stderr)

    # --- 書き出し ---
    if args.fasta:
        acc = float(((probs >= 0.5).astype(int) == np.array(labels)).mean())
        y = np.array(labels)
        p = (probs >= 0.5).astype(int)
        tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
        den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / den if den else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
        res = {"fasta": args.fasta, "n": len(items), "auc": auroc(labels, probs),
               "accuracy": acc, "f1": f1, "mcc": mcc,
               "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
               "paper": {"auc": 0.8342, "accuracy": 0.7299,
                         "f1": 0.7542, "mcc": 0.4690},
               "dtype": args.dtype}
        print(json.dumps({k: v for k, v in res.items() if k != "paper"},
                         ensure_ascii=False, indent=1))
        print("論文の値:", res["paper"])
        if args.out_json:
            o = pathlib.Path(args.out_json)
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print("書き出し:", o)
    else:
        d = ROOT / "data/features" / args.out_tag
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "mean.npy", probs.reshape(-1, 1).astype(np.float32))
        with open(d / "prob.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Name", "plmsol_prob"])
            for (name, _), p in zip(items, probs):
                w.writerow([name, f"{p:.6f}"])
        (d / "meta.json").write_text(json.dumps(
            {"source": "PLM_Sol (Zhang et al. 2024)", "encoder": T5_NAME,
             "dtype": args.dtype, "n": len(items), "dims": 1,
             "mean": float(probs.mean()), "sd": float(probs.std()),
             "min": float(probs.min()), "max": float(probs.max()),
             "frac_ge_0.5": float((probs >= 0.5).mean())},
            ensure_ascii=False, indent=1))
        print(f"書き出し: {d}  確率 平均 {probs.mean():.4f} SD {probs.std():.4f} "
              f"最小 {probs.min():.4f} 最大 {probs.max():.4f} "
              f"0.5 以上 {(probs>=0.5).mean():.3f}")


if __name__ == "__main__":
    main()
