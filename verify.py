#!/usr/bin/env python3
"""Independent pure-NumPy verifier for the 32-orbital Anderson impurity model
(anderson_impurity_model_4i_28b_32e) classical variational bounds.

Recomputes every headline number directly from:
  data/anderson_impurity_model_4i_28b_32e.fcidump   (Hamiltonian integrals)
  assets/final_rdms.npz                             (Path A: SU(2) DMRG M=4000 1-/2-RDM)
  assets/variational_ci_witness.npz                 (Path B: explicit 16M-determinant CI state)

No DMRG or quantum-chemistry solver library is imported.
Usage: python3 verify.py [--root DIR] [--assets-dir DIR] [--json OUT]
"""
import argparse
import hashlib
import io
import json
import math
import pathlib
import re
import sys
import zipfile
import zlib
import numpy as np

FCIDUMP_SHA = "9c8ceb3faa39ccb9cf2c15632cdc748e449cf26197ee1e8251092a6bb49ce4b6"
E_SKQD = -62.25668182839704
L, NE, NA = 32, 32, 16
LADDER_M = [250, 500, 1000, 2000, 4000]
S2_DMRG_TOL = 1e-9
S2_CI_BOUND = 1e-4


class CheckFailed(Exception):
    pass


def need(ok, msg):
    if not bool(ok):
        raise CheckFailed(msg)


def finite(x, name):
    a = np.asarray(x)
    need(not np.iscomplexobj(a), f"{name}: complex values")
    need(a.dtype.kind == "f", f"{name}: dtype {a.dtype} is not real floating point")
    need(np.isfinite(a).all(), f"{name}: non-finite values")
    with np.errstate(over="ignore"):
        a64 = a.astype(np.float64)
    need(np.isfinite(a64).all(), f"{name}: values overflow float64")
    return a64


def num(x, name):
    need(type(x) in (int, float), f"{name}: {type(x).__name__} is not a real number")
    need(math.isfinite(x), f"{name}: non-finite")
    return float(x)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_fcidump(raw):
    need(sha256_bytes(raw) == FCIDUMP_SHA, "FCIDUMP sha256 differs from the official tracker file")
    text = raw.decode("ascii")
    head, body = re.split(r"&END", text, maxsplit=1)
    for k, v in (("NORB", L), ("NELEC", NE), ("MS2", 0)):
        m = re.search(rf"{k}\s*=\s*(-?\d+)", head)
        need(m and int(m.group(1)) == v, f"FCIDUMP header {k}")
    h = np.zeros((L, L))
    g = np.zeros((L,) * 4)
    core = 0.0
    for ln in body.splitlines():
        s = ln.split()
        if not s:
            continue
        need(len(s) == 5, "FCIDUMP line format")
        v = float(s[0])
        p, q, r, t = (int(x) - 1 for x in s[1:])
        if p < 0:
            core = v
        elif r < 0:
            h[p, q] = h[q, p] = v
        else:
            for a, b in ((p, q), (q, p)):
                for c, d in ((r, t), (t, r)):
                    g[a, b, c, d] = g[c, d, a, b] = v
    return h, g, core


def path_a(h, g, core, rdm1, rdm2, e_claim):
    """Verify DMRG energy, traces, spin singlet purity, and P/Q/G N-representability conditions."""
    D, G = finite(rdm1, "rdm1"), finite(rdm2, "rdm2")
    need(D.shape == (L, L) and G.shape == (L,) * 4, "RDM shapes")
    out = {
        "E_rdm": float(core + np.sum(h * D) + 0.5 * np.sum(g * G)),
        "trace_rdm1": float(np.trace(D)),
        "trace_rdm2": float(np.einsum("ppqq", G)),
        "rdm1_asym": float(abs(D - D.T).max()),
        "rdm2_sym": float(max(abs(G - G.transpose(2, 3, 0, 1)).max(), abs(G - G.transpose(1, 0, 3, 2)).max())),
        "partial_trace_err": float(abs(np.einsum("pqrr->pq", G) - (NE - 1) * D).max()),
    }
    w = np.linalg.eigvalsh(0.5 * (D + D.T))
    out["occ_min"], out["occ_max"] = float(w[0]), float(w[-1])
    P = G.transpose(0, 2, 1, 3).reshape(L * L, L * L)
    out["pair_min_eig"] = float(np.linalg.eigvalsh(0.5 * (P + P.T))[0])
    K = G + np.einsum("qr,ps->pqrs", np.eye(L), D)
    K = K.transpose(1, 0, 2, 3).reshape(L * L, L * L)
    out["ph_min_eig"] = float(np.linalg.eigvalsh(0.5 * (K + K.T))[0])
    I = np.eye(L)
    e = lambda t, x, y: np.einsum(t, x, y)
    Q = (
        G.transpose(3, 1, 2, 0)
        + 4 * e("rs,pq->prqs", I, I)
        - 2 * e("rq,ps->prqs", I, I)
        - 2 * e("rs,qp->prqs", I, D)
        - 2 * e("pq,sr->prqs", I, D)
        + e("rq,sp->prqs", I, D)
        + e("ps,qr->prqs", I, D)
    ).reshape(L * L, L * L)
    out["trace_hole_pair"] = float(np.trace(Q))
    out["hole_pair_min_eig"] = float(np.linalg.eigvalsh(0.5 * (Q + Q.T))[0])
    out["S2"] = float(0.75 * NE - 0.25 * NE * (NE - 1) - 0.5 * np.einsum("prrp", G))
    need(abs(out["E_rdm"] - e_claim) < 1e-9, f"Path A energy {out['E_rdm']!r} vs claimed {e_claim!r}")
    need(abs(out["trace_rdm1"] - NE) < 1e-9, "Tr rdm1 != 32")
    need(abs(out["trace_rdm2"] - NE * (NE - 1)) < 1e-7, "Tr rdm2 != 992")
    need(out["rdm1_asym"] < 1e-8 and out["rdm2_sym"] < 1e-8, "RDM symmetry")
    need(out["partial_trace_err"] < 1e-8, "2-RDM does not contract to 1-RDM")
    need(out["occ_min"] > -1e-9 and out["occ_max"] < 2 + 1e-9, "occupations outside [0, 2]")
    need(min(out["pair_min_eig"], out["ph_min_eig"], out["hole_pair_min_eig"]) > -1e-8, "2-RDM not PSD")
    need(abs(out["trace_hole_pair"] - (2 * L - NE) * (2 * L - NE - 1)) < 1e-7, "hole-pair trace")
    need(abs(out["S2"]) < S2_DMRG_TOL, f"Path A S^2 = {out['S2']!r} exceeds {S2_DMRG_TOL}")
    return out


def bits(S):
    return ((S[:, None] >> np.arange(L, dtype=np.uint64)) & np.uint64(1)).astype(np.int64)


def singles(S):
    o = bits(S)
    i, p = np.nonzero(o)
    before = (np.cumsum(o, 1) - o)[i, p]
    hole = S[i] ^ (np.uint64(1) << p.astype(np.uint64))
    s = np.argsort(hole, kind="stable")
    hs = hole[s]
    lo = np.searchsorted(hs, hole, "left")
    n = np.searchsorted(hs, hole, "right") - lo
    a = np.repeat(np.arange(len(hole)), n)
    b = s[np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)]
    k = p[a] != p[b]
    a, b = a[k], b[k]
    return i[a], i[b], p[a], p[b], 1.0 - 2.0 * ((before[a] + before[b]) & 1)


def string_matrix(M, S, conn):
    i, j, p, q, sg = conn
    X = np.zeros((len(S),) * 2)
    X[i, j] = sg * M[p, q]
    X[np.arange(len(S)), np.arange(len(S))] = bits(S) @ np.diag(M)
    return X


def path_b(h, g, core, w, e_claim):
    """Exact Rayleigh quotient of psi = sum_ij C_ij |alpha_i>|beta_j> from the raw integrals."""
    A, B = np.asarray(w["alpha_bits"]), np.asarray(w["beta_bits"])
    need(A.dtype == np.uint64 and B.dtype == np.uint64, "string dtype")
    C, R = finite(w["coeffs"], "coeffs"), finite(w["orbital_rotation"], "orbital_rotation")
    need(A.ndim == 1 and B.ndim == 1 and C.shape == (len(A), len(B)) and R.shape == (L, L), "witness shapes")
    need(len(np.unique(A)) == len(A) and len(np.unique(B)) == len(B), "repeated strings")
    need(
        (bits(A).sum(1) == NA).all()
        and (bits(B).sum(1) == NA).all()
        and (A >> np.uint64(L)).max() == 0
        and (B >> np.uint64(L)).max() == 0,
        "electron count per string",
    )
    ortho = float(abs(R.T @ R - np.eye(L)).max())
    need(ortho < 1e-12, f"orbital rotation not orthogonal ({ortho:.1e})")
    n2 = float(np.sum(C * C))
    need(abs(n2 - 1) < 1e-12, "witness norm")
    asym = float(abs(g - g.transpose(2, 1, 0, 3)).max())
    need(asym < 1e-10, "same-spin two-electron term asymmetry")
    hr = R.T @ h @ R
    lam, V = np.linalg.eigh(g.reshape(L * L, L * L))
    keep = abs(lam) > 1e-9
    lam, V = lam[keep], V[:, keep]
    resid = float(abs(g.reshape(L * L, L * L) - (V * lam) @ V.T).max())
    need(resid < 1e-10, "two-electron factorisation")
    ca = singles(A)
    same = np.array_equal(A, B)
    cb = ca if same else singles(B)
    e1 = float(np.sum((string_matrix(hr, A, ca) @ C) * C) + np.sum((C @ string_matrix(hr, B, cb).T) * C))
    e2 = 0.0
    for x in range(len(lam)):
        M = V[:, x].reshape(L, L)
        M = R.T @ (0.5 * (M + M.T)) @ R
        NAx = string_matrix(M, A, ca)
        NBx = NAx if same else string_matrix(M, B, cb)
        e2 += lam[x] * float(np.sum((NAx @ C) * (C @ NBx)))
    ex = 0.0
    occA, occB = bits(A), bits(B)
    for p in range(L):
        for q in range(p, L):
            if p == q:
                ex += float(np.sum(C * C * np.outer(occA[:, p], occB[:, p])))
                continue
            ma, mb = (ca[2] == p) & (ca[3] == q), (cb[2] == q) & (cb[3] == p)
            i, j, k, l = ca[0][ma], ca[1][ma], cb[0][mb], cb[1][mb]
            ex += 2 * float(ca[4][ma] @ (C[np.ix_(j, l)] * C[np.ix_(i, k)]) @ cb[4][mb])
    out = {
        "E_ci": float(core + e1 + e2),
        "n_alpha_strings": len(A),
        "n_beta_strings": len(B),
        "n_determinants": int(np.count_nonzero(C)),
        "norm": n2,
        "rotation_orthogonality": ortho,
        "S2": float(NA - ex),
    }
    need(abs(out["E_ci"] - e_claim) < 1e-9, f"Path B energy {out['E_ci']!r} vs claimed {e_claim!r}")
    need(-1e-12 <= out["S2"] < S2_CI_BOUND, f"Path B S^2 = {out['S2']!r} outside [0, {S2_CI_BOUND})")
    return out


def pair_element(h, g, a1, b1, a2, b2):
    def side(x, y):
        rem, add = sorted(set(y) - set(x)), sorted(set(x) - set(y))
        s = 0
        if len(rem) > 2:
            return None
        z = list(y)
        for r, a in zip(rem, add):
            k = z.index(r)
            s += k
            z.pop(k)
            m = sum(v < a for v in z)
            s += m
            z.insert(m, a)
        return rem, add, -1.0 if s & 1 else 1.0

    sa, sb = side(a1, a2), side(b1, b2)
    if sa is None or sb is None or len(sa[0]) + len(sb[0]) > 2:
        return 0.0
    ph = sa[2] * sb[2]
    na, nb = len(sa[0]), len(sb[0])
    if na + nb == 0:
        A, B = np.array(a1), np.array(b1)
        J = np.einsum("iijj->ij", g)
        K = np.einsum("ijji->ij", g)
        return float(
            h[A, A].sum()
            + h[B, B].sum()
            + 0.5 * (J - K)[np.ix_(A, A)].sum()
            + 0.5 * (J - K)[np.ix_(B, B)].sum()
            + J[np.ix_(A, B)].sum()
        )
    if na == 1 and nb == 1:
        return ph * float(g[sa[1][0], sa[0][0], sb[1][0], sb[0][0]])
    (rem, add, _), own, oth = (sa, a2, b2) if na else (sb, b2, a2)
    if na + nb == 1:
        q, p = rem[0], add[0]
        own = [x for x in own if x != q]
        return ph * float(h[p, q] + sum(g[p, q, r, r] - g[p, r, r, q] for r in own) + sum(g[p, q, r, r] for r in oth))
    q, s = rem
    p, r = add
    return ph * float(g[p, q, r, s] - g[p, s, r, q])


def cross_check(h, g, w, n=24):
    """Compare string algebra against direct Slater-Condon matrix elements on heavy strings."""
    R = np.asarray(w["orbital_rotation"])
    A = np.asarray(w["alpha_bits"])
    C = np.asarray(w["coeffs"])
    top = np.argsort(-(C * C).sum(1))[:n]
    S = A[top]
    hr = R.T @ h @ R
    gr = np.einsum("pqrs,pa,qb,rc,sd->abcd", g, R, R, R, R, optimize=True)
    occ = [list(np.nonzero(b)[0]) for b in bits(S)]
    c = singles(S)
    H1 = string_matrix(hr, S, c)
    lam, V = np.linalg.eigh(g.reshape(L * L, L * L))
    I = np.eye(n)
    H = np.kron(H1, I) + np.kron(I, H1)
    for x in np.nonzero(abs(lam) > 1e-9)[0]:
        N = string_matrix(R.T @ V[:, x].reshape(L, L) @ R, S, c)
        H += lam[x] * np.kron(N, N)
    rng = np.random.default_rng(3)
    worst, cnt = 0.0, 0
    for u in rng.choice(n * n, 60, replace=False):
        for v in range(n * n):
            worst = max(worst, abs(H[u, v] - pair_element(hr, gr, occ[u // n], occ[u % n], occ[v // n], occ[v % n])))
            cnt += 1
    need(worst < 1e-10, f"generic Slater-Condon disagrees by {worst}")
    return {"pairs": cnt, "max_abs_diff": worst}


def check_ladder(summary, su2_rows, sz_rows, fin, ea, eb):
    rows = summary["headline_ladder"]
    need([r["M"] for r in rows] == LADDER_M, "ladder bond dimensions")
    need(len(rows) == len(su2_rows), "ladder length mismatch")
    for r, s in zip(rows, su2_rows):
        need(r["M"] == s["M"] and r["threads"] == s["threads"], "ladder M/threads mismatch")
        need(abs(num(r["E"], "E") - num(s["E_var_expectation"], "src E")) < 1e-12, "ladder E mismatch")
        need(abs(num(r["dw"], "dw") - num(s["discarded_weight"], "src dw")) < 1e-12, "ladder dw mismatch")
    need(all(b["E"] <= a["E"] + 1e-9 for a, b in zip(rows, rows[1:])), "ladder energies must not rise")
    need(abs(rows[-1]["E"] - ea) < 1e-9, "ladder final E != Path A energy")
    need(abs(rows[-1]["E"] - num(fin["E_dmrg_expectation"], "final_state E")) < 1e-12, "final_state mismatch")
    best_sz = min(sz_rows, key=lambda r: num(r["E_var_expectation"], "SZ E"))
    sd = summary["second_dmrg"]
    need(sd["M"] == best_sz["M"] and abs(sd["E"] - best_sz["E_var_expectation"]) < 1e-12, "SZ check mismatch")
    need(abs(rows[-1]["E"] - rows[-2]["E"]) < 1e-6, "ladder convergence > 1e-6 Eh")
    need(rows[-1]["dw"] < 1e-7, "discarded weight >= 1e-7")
    need(abs(sd["E"] - ea) < 1e-5, "SU(2) vs SZ difference >= 1e-5 Eh")
    need(ea < E_SKQD - 1e-4 and eb < E_SKQD - 1e-4, "bounds do not beat SKQD by > 1e-4 Eh")
    need(eb >= ea - 1e-9, "CI energy below DMRG energy")


def load_npz(raw, keys):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        need(set(keys) <= set(z.files), "missing npz keys")
        return {k: z[k] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--assets-dir", type=pathlib.Path, default=None, help="Directory holding final_rdms.npz and variational_ci_witness.npz (default: <root>/assets)")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    assets = (args.assets_dir or (root / "assets")).resolve()
    try:
        man = json.loads((root / "manifest.json").read_text())
        for rel, expected in man["repo_files"].items():
            b = (root / rel).read_bytes()
            need(sha256_bytes(b) == expected, f"SHA-256 mismatch for {rel}")
        raw_rdm = (assets / "final_rdms.npz").read_bytes()
        need(sha256_bytes(raw_rdm) == man["release_assets"]["final_rdms.npz"], "SHA-256 mismatch for final_rdms.npz")
        raw_ci = (assets / "variational_ci_witness.npz").read_bytes()
        need(sha256_bytes(raw_ci) == man["release_assets"]["variational_ci_witness.npz"], "SHA-256 mismatch for variational_ci_witness.npz")

        h, g, core = read_fcidump((root / "data/anderson_impurity_model_4i_28b_32e.fcidump").read_bytes())
        summary = json.loads((root / "results/summary.json").read_text())
        su2_rows = json.loads((root / "results/ladder_su2.json").read_text())
        sz_rows = json.loads((root / "results/ladder_sz.json").read_text())
        fin = json.loads((root / "results/final_state.json").read_text())

        rdm = load_npz(raw_rdm, ("rdm1", "rdm2"))
        wit = load_npz(raw_ci, ("alpha_bits", "beta_bits", "coeffs", "orbital_rotation"))

        pa = path_a(h, g, core, rdm["rdm1"], rdm["rdm2"], num(summary["E_dmrg"], "E_dmrg"))
        pb = path_b(h, g, core, wit, num(summary["E_ci"], "E_ci"))
        check_ladder(summary, su2_rows, sz_rows, fin, pa["E_rdm"], pb["E_ci"])
        cc = cross_check(h, g, wit)

        rep = {
            "path_a_dmrg": pa,
            "path_b_ci": pb,
            "slater_condon_cross_check": cc,
            "delta_dmrg_vs_skqd_Eh": pa["E_rdm"] - E_SKQD,
            "delta_ci_vs_skqd_Eh": pb["E_ci"] - E_SKQD,
        }
    except (CheckFailed, OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f"VERIFY FAILED: {type(exc).__name__}: {exc}")
        return 1

    print(json.dumps(rep, indent=2))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n")
    print("VERIFY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
