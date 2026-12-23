"""DSSP (Kabsch & Sander 1983) の水素結合判定を numpy だけで実装し、
各残基を H (らせん) / E (ストランド) / L (それ以外) に分ける。

mkdssp も stride も biotite も mdtraj も Biopython も入っていないので自前で書いた。
完全な DSSP の 8 状態ではなく、H と E だけを出す簡約版 (pydssp と同じ範囲)。
G/I は H に、B は E に含まれ、T/S は L に落ちる。

水素結合のエネルギー (kcal/mol):
    E = 0.084 * 332 * (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN)
    E < -0.5 なら結合あり
H は、一つ前の残基のカルボニル (C-O) の向きを N から伸ばして置く。
ESMFold2 の出力に水素は無いので、DSSP 本来の流儀どおりこちらで置いている。
"""
import numpy as np

HB_CUTOFF = -0.5
Q1Q2F = 0.084 * 332.0


def read_backbone(path):
    """PDB から N, CA, C, O を残基の並び順に読む。返り値は (L,3) が 4 本。"""
    want = {"N": {}, "CA": {}, "C": {}, "O": {}}
    order = []
    for line in open(path):
        if not line.startswith("ATOM"):
            continue
        name = line[12:16].strip()
        if name not in want:
            continue
        key = (line[21], line[22:27])            # chain, resSeq+iCode
        if key not in want[name]:
            want[name][key] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            if name == "CA":
                order.append(key)
    out = []
    for name in ("N", "CA", "C", "O"):
        d = want[name]
        missing = [k for k in order if k not in d]
        assert not missing, f"{path}: {name} が {len(missing)} 残基ぶん足りない"
        out.append(np.array([d[k] for k in order], np.float64))
    return out


def hbond_matrix(N, CA, C, O):
    """Hb[i, j] = 残基 i の C=O が残基 j の N-H と水素結合しているか。"""
    L = len(N)
    # H を N に付ける。残基 j の H は一つ前の残基の C->O 方向に置く (j=0 には無い)
    H = np.full((L, 3), np.nan)
    if L > 1:
        co = C[:-1] - O[:-1]                      # 一つ前のカルボニルの逆向き
        co /= np.maximum(np.linalg.norm(co, axis=1, keepdims=True), 1e-8)
        H[1:] = N[1:] + co                        # N-H は長さ 1 A とみなす

    def dist(a, b):                                # a は供与側 i, b は受容側 j
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    r_ON = dist(O, N)
    r_CN = dist(C, N)
    r_OH = dist(O, H)
    r_CH = dist(C, H)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = Q1Q2F * (1.0 / r_ON + 1.0 / r_CH - 1.0 / r_OH - 1.0 / r_CN)
    Hb = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0) < HB_CUTOFF

    # 近すぎる組と、H を置けなかった残基 (j=0) は除く
    idx = np.arange(L)
    Hb &= np.abs(idx[:, None] - idx[None, :]) >= 2
    Hb[:, 0] = False
    # CA どうしが 9 A より離れていたら結合はしない (DSSP と同じ足切り)
    Hb &= np.linalg.norm(CA[:, None, :] - CA[None, :, :], axis=2) < 9.0
    return Hb


def assign(N, CA, C, O):
    """'H' / 'E' / 'L' の文字配列 (L,) を返す。"""
    L = len(N)
    ss = np.full(L, "L", dtype="<U1")
    if L < 6:
        return ss
    Hb = hbond_matrix(N, CA, C, O)

    def hb(i, j):
        ok = (i >= 0) & (i < L) & (j >= 0) & (j < L)
        out = np.zeros(len(i), bool)
        out[ok] = Hb[i[ok], j[ok]]
        return out

    # らせん: 4-turn (CO(i) -> NH(i+4)) が i と i+1 で続いたら i+1..i+4 が H
    i = np.arange(L - 5)
    t4 = hb(i, i + 4) & hb(i + 1, i + 5)
    for s in np.flatnonzero(t4):
        ss[s + 1:s + 5] = "H"

    # ストランド: ブリッジ (平行 / 逆平行) に加わっている残基
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    far = np.abs(ii - jj) >= 3
    par = (hb(ii - 1, jj) & hb(jj, ii + 1)) | (hb(jj - 1, ii) & hb(ii, jj + 1))
    anti = (hb(ii, jj) & hb(jj, ii)) | (hb(ii - 1, jj + 1) & hb(jj - 1, ii + 1))
    br = far & (par | anti)
    bridge = np.zeros(L, bool)
    bridge[ii[br]] = True
    ss[bridge & (ss != "H")] = "E"
    return ss


def assign_pdb(path):
    return assign(*read_backbone(path))
