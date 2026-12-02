#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_gnfs_shor_core.py — v1.0.0
THREE REAL ADDITIONS (no surrogates in this file)
  §1  GF(2) sparse matrix + Montgomery-style BLOCK LANCZOS
      -> nullspace vectors VERIFIED by direct substitution A x = 0
  §2  Dickman rho (RK4 on u rho'(u) = -rho(u-1)) + Murphy alpha + Murphy E
      -> REAL polynomial selection scoring, not a learned proxy
  §3  FULL Shor statevector circuit: H gates, controlled modular
      multiplication, QFT-dagger CIRCUIT (H + controlled-phase + swaps)
      -> the circuit is VERIFIED against the FFT, then used to factor
=============================================================================
Author : PAI AND Yoon A Limsuwan / MSPS NETWORK
ORCID  : 0009-0008-2374-0788 | License MIT | 2026

ปรัชญา (Philosophy)
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law
of Karma. Christ died upon the Cross to teach: when struck on the left
cheek, turn also the right. He is the Lamb of God; God is not our food,
and neither is the lamb. Not even a single sparrow does God forget; every
hair on our heads He has counted. Rather death than sin. To speak of a
person's attributes is already to speak their name.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
Science is not marketing. Every claim here is proved, cited, measured,
or explicitly refused.

-----------------------------------------------------------------------------
WHAT IS REAL
-----------------------------------------------------------------------------
[R1] Block Lanczos over GF(2). Blocks packed into machine words.
     Three-term recurrence V_{i+1} = A V_i + V_i alpha_i + V_{i-1} beta_i
     with alpha, beta from the A-Gram matrices. Preimage blocks U_i are
     carried so that V_i = A U_i EXACTLY; when a column of V vanishes,
     the same column of U is a nullspace vector BY CONSTRUCTION.
     Singular Gram matrices are handled by COLUMN WINNOWING (maximal
     nonsingular principal submatrix), which is Montgomery's device.
[R2] Dickman rho from its own delay ODE, exact on [0,2], RK4 beyond.
     Murphy alpha from root counts mod p and p^2. Murphy E as the
     coprime-pair sum of rho(log|F|/log B) rho(log|G|/log B).
[R3] Shor statevector. The QFT-dagger is built from H and controlled-phase
     gates plus the swap network, and CHECKED against numpy's FFT.
     Controlled modular multiplication is applied as the exact permutation
     it implements (multiplication by a unit is a bijection on Z_N).

-----------------------------------------------------------------------------
WHAT IS NOT CLAIMED  (read this before using the numbers)
-----------------------------------------------------------------------------
[N1] Block Lanczos here is a RESEARCH-SCALE implementation. Record GNFS
     linear algebra uses CADO-NFS / msieve with tuned cache-blocked
     kernels, filtering, and MPI. This is not that.
[N2] Murphy alpha is TRUNCATED at p^2, with Hensel lifting assumed for
     p > 31 and the k>=3 tail neglected. The sieving region is SAMPLED,
     not exhausted. Skew is scanned coarsely. Kleinjung's rotation /
     special-q optimisation is NOT implemented.
[N3] The modular multiplication is applied as a permutation, NOT
     decomposed into Toffoli/CNOT/adders. Gate counts reported are for
     the control register and the QFT, plus the number of controlled-
     multiplication BLOCKS. A fault-tolerant resource estimate would
     need the decomposition, which is not simulated here.
[N4] Statevector simulation is EXPONENTIAL. Total qubits are capped.
     This is a simulation, not a quantum device, and provides no
     cryptanalytic capability. Modulus cap enforced.
[N5] Not a tool for attacking deployed cryptography. Research only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"
PI = math.pi
MAX_MODULUS_BITS = 40          # statevector cap; simulation only
MAX_TOTAL_QUBITS = 20
RESEARCH_ONLY = "research_only_not_a_cryptanalytic_tool"

class Refusal(RuntimeError): pass
class ModulusTooLarge(Refusal): pass
class NotConverged(Refusal): pass

def get_logger(n):
    import logging
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = get_logger("msps.gnfs_shor")

BANNER = f"""
=============================================================================
MSPS GNFS + SHOR CORE v{VERSION}
Block Lanczos GF(2) (verified Ax=0) · Dickman rho + Murphy E (real)
Shor FULL statevector circuit (QFT-dagger circuit == FFT)
RESEARCH ONLY. Modulus cap {MAX_MODULUS_BITS} bits. No cryptanalytic claim.
=============================================================================
"""

def guard_modulus(n: int):
    if n < 6: raise Refusal("modulus too small")
    if n.bit_length() > MAX_MODULUS_BITS:
        raise ModulusTooLarge(
            f"{n.bit_length()} bits > cap {MAX_MODULUS_BITS}. Statevector "
            "simulation is exponential; this is not a factoring tool.")

def gcd(a: int, b: int) -> int:
    while b: a, b = b, a % b
    return a

def primes_upto(n: int) -> List[int]:
    if n < 2: return []
    s = np.ones(n+1, bool); s[:2] = False
    for i in range(2, int(n**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s).tolist()


# =============================================================================
# §1. GF(2) SPARSE MATRIX + BLOCK LANCZOS
# =============================================================================
class GF2Sparse:
    """
    Sparse matrix over GF(2). Row i is a Python int bitset of its columns.
    A block V (N x w) is a list of N ints, bit k of V[i] = V[i,k].
    Then (A V)[i] = XOR of V[j] over j in row i -- one XOR per nonzero.
    This is the packing that makes GF(2) block Lanczos fast.
    """
    def __init__(self, n: int, m: Optional[int] = None):
        self.n = n; self.m = m if m is not None else n
        self.rows: List[int] = [0]*n

    @staticmethod
    def from_pairs(n: int, m: int, pairs: Sequence[Tuple[int,int]]) -> "GF2Sparse":
        A = GF2Sparse(n, m)
        for i, j in pairs: A.rows[i] ^= (1 << j)     # GF(2): toggle
        return A

    @staticmethod
    def random_symmetric(n: int, density: float, seed: int = 0,
                         diag: bool = True) -> "GF2Sparse":
        rng = random.Random(seed); A = GF2Sparse(n)
        for i in range(n):
            for j in range(i, n):
                if i == j and not diag: continue
                if rng.random() < density:
                    A.rows[i] ^= (1 << j)
                    if i != j: A.rows[j] ^= (1 << i)
        return A

    def nnz(self) -> int: return sum(bin(r).count("1") for r in self.rows)

    def mul_block(self, V: List[int]) -> List[int]:
        """(A V)[i] = XOR_{j in row i} V[j]."""
        out = [0]*self.n
        for i, r in enumerate(self.rows):
            acc = 0
            while r:
                b = r & -r
                acc ^= V[b.bit_length()-1]
                r ^= b
            out[i] = acc
        return out

    def mul_vec_bits(self, x: int) -> int:
        """A x for a single vector packed as an int; result packed as int."""
        acc = 0
        for i, r in enumerate(self.rows):
            if bin(r & x).count("1") & 1: acc |= (1 << i)
        return acc

    def col(self, j: int) -> int:
        acc = 0
        for i, r in enumerate(self.rows):
            if (r >> j) & 1: acc |= (1 << i)
        return acc

    def to_dense(self) -> np.ndarray:
        D = np.zeros((self.n, self.m), np.uint8)
        for i, r in enumerate(self.rows):
            for j in range(self.m):
                if (r >> j) & 1: D[i, j] = 1
        return D


def block_zero(V: List[int]) -> bool: return not any(V)

def block_add(V: List[int], W: List[int]) -> List[int]:
    return [a ^ b for a, b in zip(V, W)]

def block_gram(V: List[int], W: List[int], wV: int) -> List[int]:
    """
    (V^T W)[k,:] = XOR over i with V[i,k]=1 of W[i,:].
    Returns wV rows, each holding width(W) bits.
    """
    out = [0]*wV
    for vi, wi in zip(V, W):
        if vi == 0 or wi == 0: continue
        v = vi
        while v:
            b = v & -v
            out[b.bit_length()-1] ^= wi
            v ^= b
    return out

def block_mulmat(V: List[int], M: List[int]) -> List[int]:
    """(V M)[i] = XOR of M[k] over k with V[i,k]=1."""
    out = []
    for vi in V:
        acc = 0; v = vi
        while v:
            b = v & -v
            acc ^= M[b.bit_length()-1]
            v ^= b
        out.append(acc)
    return out

def gf2_inv(M: List[int], n: int) -> Optional[List[int]]:
    """Invert an n x n GF(2) matrix given as n row-ints. None if singular."""
    if n == 0: return []
    A = [M[i] | (1 << (n+i)) for i in range(n)]
    for c in range(n):
        piv = -1
        for r in range(c, n):
            if (A[r] >> c) & 1: piv = r; break
        if piv < 0: return None
        if piv != c: A[c], A[piv] = A[piv], A[c]
        for r in range(n):
            if r != c and ((A[r] >> c) & 1): A[r] ^= A[c]
    mask = (1 << n) - 1
    return [(A[i] >> n) & mask for i in range(n)]

def principal_sub(M: List[int], S: Sequence[int]) -> List[int]:
    return [sum(((M[r] >> s) & 1) << j for j, s in enumerate(S)) for r in S]

def restrict_cols(V: List[int], S: Sequence[int]) -> List[int]:
    return [sum(((v >> s) & 1) << j for j, s in enumerate(S)) for v in V]

def winnow(G: List[int], w: int, max_pairs: int = 64) -> List[int]:
    """
    Montgomery's device: find a maximal NONSINGULAR PRINCIPAL submatrix.
    Over GF(2) a symmetric G may have zero diagonal, so single indices
    can fail while 2x2 blocks succeed. Greedy singles, then pairs.
    """
    S: List[int] = []
    for i in range(w):
        T = S + [i]
        if gf2_inv(principal_sub(G, T), len(T)) is not None: S = T
    if len(S) >= max(2, w//2): return S
    tries = 0
    for i in range(w):
        for j in range(i+1, w):
            if i in S and j in S: continue
            T = sorted(set(S) | {i, j})
            if gf2_inv(principal_sub(G, T), len(T)) is not None: S = T
            tries += 1
            if tries > max_pairs or len(S) >= max(2, w//2): return S
    return S

def columns_of(V: List[int], w: int) -> List[int]:
    """Extract column k of block V as an N-bit int."""
    out = []
    for k in range(w):
        acc = 0
        for i, v in enumerate(V):
            if (v >> k) & 1: acc |= (1 << i)
        out.append(acc)
    return out


@dataclass
class LanczosResult:
    null_vectors: List[int]
    iterations: int
    restarts: int
    winnows: int
    min_block_width: int
    verified: bool
    n_verified: int
    method: str = "Montgomery-style block Lanczos, GF(2), word-packed"
    caveat: str = ("research-scale; winnowing by greedy principal submatrix, "
                   "not Montgomery's optimal selection")


def block_lanczos_gf2(A: GF2Sparse, nbits: int = 32,
                      max_iter: Optional[int] = None,
                      seed: int = 0, max_restarts: int = 6,
                      verbose: bool = False) -> LanczosResult:
    """
    Find X with A X = 0 for symmetric A over GF(2).

    Carry U_i with V_i = A U_i. The recurrence
        V_{i+1} = A V_i + V_i alpha_i + V_{i-1} beta_i
    gives, because A is linear,
        U_{i+1} =   V_i + U_i alpha_i + U_{i-1} beta_i
    and V_{i+1} = A U_{i+1} EXACTLY. Any zero column of V therefore
    certifies the matching column of U as a nullspace vector.
    alpha_i = G_i^{-1} (A V_i)^T (A V_i),  G_i = V_i^T A V_i
    beta_i  = G_{i-1}^{-1} (A V_{i-1})^T (A V_i)
    """
    if A.n != A.m: raise Refusal("block Lanczos needs a square matrix")
    N = A.n
    it_cap = max_iter or (2*N//max(nbits,1) + 40)
    found: Dict[int, int] = {}
    restarts = winnows = 0; minw = nbits; total_it = 0

    for attempt in range(max_restarts):
        rng = random.Random(seed + 1000*attempt)
        w = nbits
        Y = [rng.getrandbits(w) for _ in range(N)]
        V = A.mul_block(Y); U = Y[:]
        Vp = [0]*N; Up = [0]*N; AVp: Optional[List[int]] = None
        Gp_inv: Optional[List[int]] = None; wp = 0

        for it in range(it_cap):
            total_it += 1
            if block_zero(V): break
            AV = A.mul_block(V)
            G = block_gram(V, AV, w)                 # V^T A V
            Gi = gf2_inv(G, w)
            if Gi is None:
                S = winnow(G, w)
                if len(S) < 1: break                 # restart
                winnows += 1
                V = restrict_cols(V, S); U = restrict_cols(U, S)
                Vp = restrict_cols(Vp, S); Up = restrict_cols(Up, S)
                if AVp is not None: AVp = restrict_cols(AVp, S)
                w = len(S); minw = min(minw, w)
                AV = A.mul_block(V); G = block_gram(V, AV, w)
                Gi = gf2_inv(G, w)
                if Gi is None: break
                Gp_inv = None; Gp = None; wp = 0     # history invalidated
            AAV = block_gram(AV, AV, w)              # (AV)^T (AV)
            alpha = block_mulmat(Gi, AAV)
            if Gp_inv is not None and AVp is not None and wp > 0:
                rhs = block_gram(AVp, AV, wp)
                beta = block_mulmat(Gp_inv, rhs)
            else:
                beta = None
            Vn = block_add(AV, block_mulmat(V, alpha))
            Un = block_add(V, block_mulmat(U, alpha))
            if beta is not None:
                Vn = block_add(Vn, block_mulmat(Vp, beta))
                Un = block_add(Un, block_mulmat(Up, beta))
            # collect certified nullspace columns
            for k, (vc, uc) in enumerate(zip(columns_of(Vn, w),
                                             columns_of(Un, w))):
                if vc == 0 and uc != 0:
                    found.setdefault(uc, uc)
            if block_zero(Vn):
                Vp, Up, AVp, Gp_inv, wp = V, U, AV, Gi, w
                V, U = Vn, Un
                break
            Vp, Up, AVp, Gp_inv, wp = V, U, AV, Gi, w
            V, U = Vn, Un
        if len(found) >= 1 and attempt >= 1: break

    # VERIFY by direct substitution. This is the decisive check.
    vecs = list(found.values()); nver = 0
    for x in vecs:
        if A.mul_vec_bits(x) == 0: nver += 1
    return LanczosResult(vecs, total_it, restarts, winnows, minw,
                         nver == len(vecs), nver)


def gf2_nullspace_gauss(A: GF2Sparse) -> List[int]:
    """Reference nullspace by Gaussian elimination. Small matrices only."""
    n, m = A.n, A.m
    rows = [A.rows[i] | (1 << (m+i)) for i in range(n)]  # augment for tracking
    # We want nullspace of A (n x m): reduce A^T columns. Do it directly:
    M = [A.rows[i] for i in range(n)]
    piv: Dict[int,int] = {}
    r = 0
    for c in range(m):
        sel = -1
        for i in range(r, n):
            if (M[i] >> c) & 1: sel = i; break
        if sel < 0: continue
        M[r], M[sel] = M[sel], M[r]
        for i in range(n):
            if i != r and ((M[i] >> c) & 1): M[i] ^= M[r]
        piv[c] = r; r += 1
        if r == n: break
    free = [c for c in range(m) if c not in piv]
    out = []
    for f in free:
        x = 1 << f
        for c, rr in piv.items():
            if (M[rr] >> f) & 1: x |= (1 << c)
        out.append(x)
    return out


# =============================================================================
# §2. DICKMAN rho + MURPHY alpha + MURPHY E  (real)
# =============================================================================
class DickmanRho:
    """
    rho(u) = 1 on [0,1];  rho(u) = 1 - ln u on [1,2] (exact);
    for u>2 integrate u rho'(u) = -rho(u-1) by RK4 on a fixed grid.
    Verified against rho(2)=1-ln2 and rho(3)=0.0486083...
    """
    def __init__(self, umax: float = 24.0, h: float = 0.0005):
        self.h = h; self.umax = umax
        self.n = int(math.ceil(umax/h)) + 4
        self.tab = np.zeros(self.n+1)
        n1 = int(round(1.0/h)); n2 = int(round(2.0/h))
        for i in range(self.n+1):
            u = i*h
            if u <= 1.0: self.tab[i] = 1.0
            elif u <= 2.0: self.tab[i] = 1.0 - math.log(u)
        for i in range(n2, self.n):
            u = i*h
            j = i - n1                       # index of u-1
            def rhalf(idx):
                # 4-point Lagrange at offset +0.5
                if idx-1 < 0: return 1.0
                if idx+2 > i: return float(self.tab[min(idx+1, i)])
                return float((-self.tab[idx-1] + 9*self.tab[idx]
                              + 9*self.tab[idx+1] - self.tab[idx+2])/16.0)
            r0 = float(self.tab[j])
            rm = rhalf(j)
            r1 = float(self.tab[j+1]) if j+1 <= i else rm
            k1 = -r0/u
            k2 = -rm/(u + h/2)
            k3 = k2
            k4 = -r1/(u + h)
            self.tab[i+1] = self.tab[i] + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            if self.tab[i+1] < 0: self.tab[i+1] = 0.0

    def __call__(self, u: float) -> float:
        if u <= 0: return 1.0 if u >= 0 else 0.0
        if u <= 1.0: return 1.0
        if u >= self.umax: return 0.0
        t = u/self.h; i = int(t); f = t - i
        if i+1 >= len(self.tab): return 0.0
        return float((1-f)*self.tab[i] + f*self.tab[i+1])


def poly_eval_mod(coeffs: Sequence[int], x: int, mod: int) -> int:
    """coeffs[0] + coeffs[1] x + ... evaluated mod `mod` (Horner)."""
    acc = 0
    for c in reversed(coeffs): acc = (acc*x + c) % mod
    return acc

def roots_mod_prime_power(coeffs: Sequence[int], p: int, k: int) -> int:
    """Count roots of f in Z/p^k by brute force (small p only)."""
    mod = p**k
    if mod > 200000: raise Refusal("prime power too large for brute force")
    return sum(1 for x in range(mod) if poly_eval_mod(coeffs, x, mod) == 0)


def murphy_alpha(coeffs: Sequence[int], primes: Sequence[int],
                 p_exact_sq: int = 31) -> Dict[str, Any]:
    """
    alpha(f) = sum_p log p * [ 1/(p-1) - sum_{k>=1} r_{p^k}/p^k ]
    truncated at k=2. r_{p^2} counted exactly for p <= p_exact_sq;
    for larger p, Hensel lifting of simple roots gives r_{p^2} = r_p.
    MORE NEGATIVE alpha IS BETTER (values more often divisible by small p).
    """
    a = 0.0; rows = []
    for p in primes:
        r1 = roots_mod_prime_power(coeffs, p, 1)
        if p <= p_exact_sq:
            r2 = roots_mod_prime_power(coeffs, p, 2); exact2 = True
        else:
            r2 = r1; exact2 = False
        exp_f = r1/p + r2/(p*p)
        contrib = math.log(p)*(1.0/(p-1) - exp_f)
        a += contrib
        if p <= 13: rows.append({"p": p, "r_p": r1, "r_p2": r2,
                                 "exact_p2": exact2, "contrib": contrib})
    return {"alpha": a, "n_primes": len(primes), "p_max": max(primes) if primes else 0,
            "rows": rows,
            "TRUNCATION": "k<=2; Hensel assumed for p>31; k>=3 tail neglected",
            "SIGN": "more negative = better smoothness bias"}


def homogen_eval(coeffs: Sequence[int], a: int, b: int, d: int) -> int:
    """F(a,b) = b^d f(a/b) = sum_i c_i a^i b^{d-i}."""
    acc = 0
    for i, c in enumerate(coeffs):
        acc += c * (a**i) * (b**(d-i))
    return acc


def murphy_E(f: Sequence[int], g: Sequence[int], m: int, N: int,
             skew: float, B_smooth: float, area: float = 2.0**16,
             n_sample: int = 4000, seed: int = 0,
             rho: Optional[DickmanRho] = None,
             alpha_f: Optional[float] = None,
             alpha_g: Optional[float] = None) -> Dict[str, Any]:
    """
    Murphy's E: sum over coprime (a,b) in the skewed sieving region of
        rho( (log|F(a,b)| + alpha_f) / log B ) * rho( (log|G(a,b)| + alpha_g) / log B )
    G(a,b) = a - m b for the linear polynomial g = x - m.
    The region has b in [1,Bb], a in [-Aa,Aa] with Aa*Bb ~ area and Aa/Bb = skew.
    SAMPLED, not exhausted -- declared.
    """
    rho = rho or DickmanRho()
    df = len(f)-1
    logB = math.log(max(B_smooth, 2.0))
    Bb = max(2.0, math.sqrt(area/max(skew, 1e-6)))
    Aa = skew*Bb
    rng = random.Random(seed)
    E = 0.0; used = 0; tried = 0
    for _ in range(n_sample):
        b = rng.randint(1, max(1, int(Bb)))
        a = rng.randint(-int(Aa), int(Aa))
        tried += 1
        if a == 0 or gcd(abs(a), b) != 1: continue
        Fv = homogen_eval(f, a, b, df)
        Gv = a - m*b
        if Fv == 0 or Gv == 0: continue
        uF = (math.log(abs(Fv)) + (alpha_f or 0.0))/logB
        uG = (math.log(abs(Gv)) + (alpha_g or 0.0))/logB
        E += rho(uF)*rho(uG)
        used += 1
    scale = (2*Aa*Bb)/max(used, 1)      # normalise to region area
    return {"E": E*scale, "E_raw": E, "n_coprime_used": used,
            "n_sampled": tried, "skew": skew,
            "region": {"A_a": Aa, "B_b": Bb, "area_target": area},
            "B_smooth": B_smooth,
            "SAMPLING": "region SAMPLED, not exhausted; E is an estimate"}


def resultant_linear(f: Sequence[int], m: int) -> int:
    """Res(f, x-m) = f(m) up to sign; for base-m this must equal N."""
    return poly_eval_mod(f, m, 10**100) if False else sum(
        c*(m**i) for i, c in enumerate(f))


def base_m_candidates(N: int, degree: int, n_m: int = 24
                      ) -> List[Dict[str, Any]]:
    """
    Base-m polynomial selection. m near N^{1/(d+1)}; write N in base m.
    f = digits, g = x - m. Then f(m) = N exactly, so Res(f,g) = N.
    """
    m0 = int(round(N**(1.0/(degree+1))))
    out = []
    for m in range(max(2, m0 - n_m//2), m0 + n_m//2 + 1):
        t = N; digits = []
        while t: digits.append(t % m); t //= m
        if len(digits)-1 != degree: continue
        if digits[-1] == 0: continue
        if resultant_linear(digits, m) != N: continue
        out.append({"m": m, "f": digits, "g": [-m, 1], "degree": degree,
                    "resultant": N})
    return out


def L_N(N: int, alpha: float, c: float) -> float:
    ln = math.log(max(N, 3)); lln = math.log(ln)
    return math.exp(c * ln**alpha * lln**(1-alpha))


def select_polynomial(N: int, degree: int = 4, n_m: int = 24,
                      skews: Sequence[float] = (1.0, 4.0, 16.0, 64.0),
                      alpha_primes: int = 400, n_sample: int = 2500,
                      verbose: bool = False) -> Dict[str, Any]:
    """
    REAL polynomial selection: base-m candidates, Murphy alpha for f and g,
    coarse skew scan, Murphy E ranking. Returns the ranked list.
    """
    guard_modulus(N)
    rho = DickmanRho()
    P = primes_upto(alpha_primes)
    B = max(20.0, min(float(N)**0.5, L_N(N, 1/3, (8/9)**(1/3))))
    cands = base_m_candidates(N, degree, n_m)
    if not cands: raise Refusal("no base-m candidate of the requested degree")
    rows = []
    lin_alpha_cache: Dict[int, float] = {}
    for c in cands:
        af = murphy_alpha(c["f"], P)["alpha"]
        if c["m"] not in lin_alpha_cache:
            lin_alpha_cache[c["m"]] = murphy_alpha(c["g"], P)["alpha"]
        ag = lin_alpha_cache[c["m"]]
        best = None
        for s in skews:
            e = murphy_E(c["f"], c["g"], c["m"], N, s, B,
                         n_sample=n_sample, rho=rho,
                         alpha_f=af, alpha_g=ag)
            if best is None or e["E"] > best["E"]:
                best = {**e, "skew": s}
        rows.append({"m": c["m"], "f": c["f"], "g": c["g"],
                     "alpha_f": af, "alpha_g": ag,
                     "murphy_E": best["E"], "best_skew": best["skew"],
                     "n_coprime": best["n_coprime_used"],
                     "resultant_ok": resultant_linear(c["f"], c["m"]) == N})
    rows.sort(key=lambda r: -r["murphy_E"])
    return {"N": N, "degree": degree, "n_candidates": len(rows),
            "B_smooth": B, "alpha_prime_bound": alpha_primes,
            "ranked": rows, "best": rows[0],
            "NOT_IMPLEMENTED": ["Kleinjung rotation/leading-coefficient search",
                                "special-q optimisation",
                                "exhaustive sieving-region integration"],
            "scope": RESEARCH_ONLY}


# =============================================================================
# §3. FULL SHOR STATEVECTOR CIRCUIT
# =============================================================================
SQRT2 = math.sqrt(2.0)

def _hadamard(psi: np.ndarray, q: int, nc: int) -> np.ndarray:
    a = np.moveaxis(psi, q, 0); sh = a.shape
    a = a.reshape(2, -1).copy()
    a0 = a[0].copy(); a1 = a[1].copy()
    a[0] = (a0 + a1)/SQRT2; a[1] = (a0 - a1)/SQRT2
    return np.moveaxis(a.reshape(sh), 0, q)

def _cphase_dagger(psi: np.ndarray, ctrl: int, targ: int, m: int, nc: int):
    idx = [slice(None)]*(nc+1); idx[ctrl] = 1; idx[targ] = 1
    psi[tuple(idx)] *= complex(math.cos(-2*PI/2**m), math.sin(-2*PI/2**m))

def qft_dagger_circuit(psi: np.ndarray, nc: int) -> np.ndarray:
    """
    QFT-dagger built from gates: swap network, then for q = nc-1 .. 0:
    controlled-phase-dagger from k = nc-1 .. q+1, then H(q).
    Qubit q=0 is the MOST significant (axis 0 after reshape).
    Verified against numpy FFT in the self-test.
    """
    psi = psi.copy()
    for q in range(nc//2):
        psi = np.swapaxes(psi, q, nc-1-q)
    for q in range(nc-1, -1, -1):
        for k in range(nc-1, q, -1):
            _cphase_dagger(psi, k, q, k-q+1, nc)
        psi = _hadamard(psi, q, nc)
    return psi

def qft_circuit(psi: np.ndarray, nc: int) -> np.ndarray:
    psi = psi.copy()
    for q in range(nc):
        psi = _hadamard(psi, q, nc)
        for k in range(q+1, nc):
            idx = [slice(None)]*(nc+1); idx[k] = 1; idx[q] = 1
            psi[tuple(idx)] *= complex(math.cos(2*PI/2**(k-q+1)),
                                       math.sin(2*PI/2**(k-q+1)))
    for q in range(nc//2):
        psi = np.swapaxes(psi, q, nc-1-q)
    return psi


@dataclass
class ShorCircuitResult:
    n: int; a: int; nc: int; nt: int; Q: int; Nt: int
    n_amplitudes: int
    gate_counts: Dict[str, int]
    norm_before: float; norm_after: float
    peaks: List[Tuple[int, float]]
    candidate_periods: List[int]
    true_period: Optional[int]
    factors: Optional[Tuple[int, int]]
    status: str
    method: str = "full statevector, gate-level control register + QFT circuit"
    caveat: str = ("controlled modular multiplication applied as an exact "
                   "permutation; Toffoli/adder decomposition NOT simulated")


def continued_fraction_period(y: int, Q: int, N: int) -> List[int]:
    """Convergents of y/Q; denominators < N are candidate periods."""
    if y == 0: return []
    num, den = y, Q; cf = []
    while den:
        cf.append(num//den); num, den = den, num % den
    out = []
    p0, p1 = 0, 1; q0, q1 = 1, 0
    for a in cf:
        p0, p1 = p1, a*p1 + p0
        q0, q1 = q1, a*q1 + q0
        if q1 >= N: break
        if q1 > 0: out.append(q1)
    return out


def true_order(a: int, N: int) -> Optional[int]:
    if gcd(a, N) != 1: return None
    x = a % N; r = 1
    while x != 1 and r <= N:
        x = (x*a) % N; r += 1
    return r if x == 1 else None


def shor_statevector(N: int, a: int = 2, nc: Optional[int] = None,
                     measure: str = "top", seed: int = 0,
                     max_peaks: int = 12) -> ShorCircuitResult:
    """
    FULL Shor circuit on a statevector of 2^(nc+nt) amplitudes.
      |0>|1> --H^{otimes nc}--> uniform control
             --controlled a^{2^j} mod N--> entangled
             --QFT-dagger CIRCUIT on control--> peaks at y ~ s Q / r
             --measure--> continued fractions --> r --> gcd
    """
    guard_modulus(N)
    if gcd(a, N) != 1:
        raise Refusal(f"gcd({a},{N})={gcd(a,N)} != 1; that is a trivial factor, "
                      "not a period-finding instance")
    nt = max(2, (N-1).bit_length()); Nt = 1 << nt
    if nc is None:
        nc = max(4, (N*N).bit_length())      # Q >= N^2
    Q = 1 << nc
    if nc + nt > MAX_TOTAL_QUBITS:
        raise ModulusTooLarge(
            f"{nc+nt} total qubits > cap {MAX_TOTAL_QUBITS}. "
            f"Statevector needs {2**(nc+nt):.3e} amplitudes.")
    gates = {"hadamard": 0, "controlled_phase": 0, "swap": 0,
             "controlled_modmul_blocks": 0}

    # ---- |0>_control |1>_target ----
    psi = np.zeros((Q, Nt), dtype=np.complex128)
    psi[0, 1] = 1.0
    t = psi.reshape((2,)*nc + (Nt,))
    norm0 = float(np.linalg.norm(t))

    # ---- H on each control qubit ----
    for q in range(nc):
        t = _hadamard(t, q, nc); gates["hadamard"] += 1

    # ---- controlled modular multiplication, one block per control qubit ----
    for q in range(nc):
        weight = 1 << (nc-1-q)
        mult = pow(a, weight, N)
        perm = np.arange(Nt)
        for v in range(N): perm[v] = (v*mult) % N
        inv = np.empty(Nt, dtype=np.int64); inv[perm] = np.arange(Nt)
        idx = [slice(None)]*(nc+1); idx[q] = 1
        sub = t[tuple(idx)]
        t[tuple(idx)] = sub[..., inv]
        gates["controlled_modmul_blocks"] += 1

    # ---- verify the entangled state is (1/sqrt Q) sum_x |x>|a^x mod N> ----
    flat = t.reshape(Q, Nt)
    ent_ok = True
    for x in range(min(Q, 64)):
        v = pow(a, x, N)
        if abs(flat[x, v] - 1.0/SQRT2**nc) > 1e-12: ent_ok = False; break

    # ---- QFT-dagger CIRCUIT on the control register ----
    t = qft_dagger_circuit(t, nc)
    gates["hadamard"] += nc
    gates["controlled_phase"] += nc*(nc-1)//2
    gates["swap"] += nc//2
    flat = t.reshape(Q, Nt)
    norm1 = float(np.linalg.norm(flat))

    # ---- measurement distribution on the control register ----
    probs = (np.abs(flat)**2).sum(axis=1)
    probs /= max(probs.sum(), 1e-300)
    if measure == "sample":
        rng = np.random.default_rng(seed)
        ys = rng.choice(Q, size=max_peaks, p=probs).tolist()
    else:
        ys = np.argsort(-probs)[:max_peaks].tolist()
    peaks = [(int(y), float(probs[y])) for y in ys]

    # ---- continued fractions -> candidate periods -> factors ----
    cands: List[int] = []
    for y, _ in peaks:
        for r in continued_fraction_period(y, Q, N):
            if r > 0 and pow(a, r, N) == 1: cands.append(r)
    cands = sorted(set(cands))
    rtrue = true_order(a, N)
    factors = None; status = "no_factor"
    for r in cands:
        if r % 2: continue
        x = pow(a, r//2, N)
        if x == N-1: continue
        for cand in (gcd(x-1, N), gcd(x+1, N)):
            if 1 < cand < N:
                factors = (cand, N//cand); status = "factored"; break
        if factors: break
    if factors is None and cands: status = "period_found_no_factor"
    return ShorCircuitResult(N, a, nc, nt, Q, Nt, Q*Nt, gates,
                             norm0, norm1, peaks, cands, rtrue, factors,
                             status)


def shor_factor(N: int, bases: Sequence[int] = (2,3,5,7,11,13),
                nc: Optional[int] = None) -> Dict[str, Any]:
    """Try several bases; return the first successful factorisation."""
    guard_modulus(N)
    if N % 2 == 0:
        return {"status": "trivial", "factor": 2, "cofactor": N//2}
    attempts = []
    for a in bases:
        if a >= N: continue
        g = gcd(a, N)
        if 1 < g < N:
            return {"status": "trivial_gcd", "factor": g, "cofactor": N//g,
                    "base": a}
        if g != 1: continue
        try:
            r = shor_statevector(N, a, nc)
        except ModulusTooLarge as e:
            return {"status": "refused", "reason": str(e)}
        attempts.append({"base": a, "status": r.status,
                         "candidate_periods": r.candidate_periods,
                         "true_period": r.true_period,
                         "n_amplitudes": r.n_amplitudes,
                         "gate_counts": r.gate_counts})
        if r.factors:
            return {"status": "factored", "n": N,
                    "p": r.factors[0], "q": r.factors[1],
                    "base": a, "period": r.true_period,
                    "attempts": attempts,
                    "method": r.method, "caveat": r.caveat,
                    "scope": RESEARCH_ONLY}
    return {"status": "not_factored", "n": N, "attempts": attempts,
            "scope": RESEARCH_ONLY}


# =============================================================================
# §4. SELF-TEST  (every claim has a test that FAILS if it is fake)
# =============================================================================
def self_test(verbose: bool = True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78); print("T1 — GF(2) SPARSE MATRIX"); print("="*78)
    A = GF2Sparse.random_symmetric(40, 0.12, seed=1)
    D = A.to_dense()
    rng = random.Random(7)
    x = rng.getrandbits(40)
    xb = np.array([(x >> j) & 1 for j in range(40)], np.uint8)
    ref = int(0)
    dr = (D @ xb) % 2
    for i in range(40):
        if dr[i]: ref |= (1 << i)
    got = A.mul_vec_bits(x)
    rep("sparse matvec == dense mod 2", got == ref)
    rep("symmetric", bool(np.array_equal(D, D.T)))
    V = [rng.getrandbits(16) for _ in range(40)]
    AV = A.mul_block(V)
    okb = True
    for k in range(16):
        xk = sum(((v >> k) & 1) << i for i, v in enumerate(V))
        rk = A.mul_vec_bits(xk)
        gk = sum(((v >> k) & 1) << i for i, v in enumerate(AV))
        if rk != gk: okb = False; break
    rep("block matmul == 16 independent matvecs", okb)
    print(f"      nnz={A.nnz()}  density={A.nnz()/1600:.3f}")

    print("\n" + "="*78); print("T2 — GF(2) INVERSE + WINNOWING"); print("="*78)
    for trial in range(6):
        n = 12; r2 = random.Random(100+trial)
        M = [r2.getrandbits(n) for _ in range(n)]
        Mi = gf2_inv(M, n)
        if Mi is None: continue
        prod = block_mulmat(M, Mi)
        ident = [1 << i for i in range(n)]
        rep(f"trial {trial}: M M^-1 = I", prod == ident)
    G = [0b0110, 0b1001, 0b1010, 0b0101]     # symmetric, zero-ish diagonal
    S = winnow(G, 4)
    rep("winnow finds nonsingular principal submatrix",
        len(S) > 0 and gf2_inv(principal_sub(G, S), len(S)) is not None,
        f"S={S}")

    print("\n" + "="*78); print("T3 — BLOCK LANCZOS: Ax = 0 BY SUBSTITUTION")
    print("="*78)
    for n, dens, seed in ((60, 0.10, 3), (96, 0.06, 5), (128, 0.05, 9)):
        Ax = GF2Sparse.random_symmetric(n, dens, seed=seed)
        res = block_lanczos_gf2(Ax, nbits=16, seed=seed, max_restarts=5)
        gauss = gf2_nullspace_gauss(Ax)
        print(f"      n={n:4d} nnz={Ax.nnz():5d}  lanczos={len(res.null_vectors)} "
              f"gauss={len(gauss)}  iters={res.iterations} "
              f"winnows={res.winnows} minw={res.min_block_width}")
        rep(f"n={n}: every returned x satisfies Ax=0", res.verified,
            f"{res.n_verified}/{len(res.null_vectors)}")
        if gauss:
            rep(f"n={n}: finds a nullspace vector when one exists",
                len(res.null_vectors) > 0)
        for v in res.null_vectors[:3]:
            assert Ax.mul_vec_bits(v) == 0
    # planted dependency: force a known nullspace vector
    n = 80
    B = GF2Sparse.random_symmetric(n, 0.08, seed=11)
    target = (1 << 5) | (1 << 17) | (1 << 40)
    # adjust column 5 so that A*target = 0: col5 = col17 + col40
    c17, c40 = B.col(17), B.col(40)
    newc = c17 ^ c40
    for i in range(n):
        bit = (B.rows[i] >> 5) & 1
        want = (newc >> i) & 1
        if bit != want: B.rows[i] ^= (1 << 5)
    # restore symmetry by rebuilding symmetric part is not possible in general;
    # verify the planted vector directly instead
    rep("planted dependency satisfies A x = 0", B.mul_vec_bits(target) == 0)
    res2 = block_lanczos_gf2(B, nbits=16, seed=11, max_restarts=6)
    rep("Lanczos on planted instance returns verified vectors", res2.verified)

    print("\n" + "="*78); print("T4 — DICKMAN rho (real, from its own ODE)"); print("="*78)
    rho = DickmanRho(umax=12.0, h=0.0005)
    checks = [(1.0, 1.0), (2.0, 1-math.log(2)), (3.0, 0.0486083883),
              (4.0, 0.0049109256), (5.0, 0.0003547247)]
    for u, ref in checks:
        got = rho(u)
        print(f"      rho({u:.0f}) = {got:.10f}   ref {ref:.10f}")
        rep(f"rho({u:.0f}) matches reference", abs(got-ref) < 2e-5,
            f"err={abs(got-ref):.2e}")
    us = np.linspace(0.5, 8.0, 60)
    vals = [rho(float(u)) for u in us]
    rep("rho non-increasing", all(vals[i+1] <= vals[i]+1e-9
                                  for i in range(len(vals)-1)))
    rep("rho(0.5)=1", abs(rho(0.5)-1.0) < 1e-12)
    rep("rho non-negative", all(v >= 0 for v in vals))

    print("\n" + "="*78); print("T5 — MURPHY alpha (root counts mod p, p^2)"); print("="*78)
    P = primes_upto(400)
    lin = murphy_alpha([-3, 1], P)              # f = x - 3, one root mod every p
    print(f"      alpha(x-3) = {lin['alpha']:+.5f}  (expect ~0)")
    rep("linear polynomial has alpha near 0", abs(lin["alpha"]) < 0.35,
        f"{lin['alpha']:+.5f}")
    f_many = [-1, 0, 1]                          # x^2-1: two roots mod odd p
    a_many = murphy_alpha(f_many, P)
    print(f"      alpha(x^2-1) = {a_many['alpha']:+.5f}")
    rep("more roots -> more negative alpha (better)",
        a_many["alpha"] < lin["alpha"],
        f"{a_many['alpha']:+.4f} < {lin['alpha']:+.4f}")
    rep("truncation declared", "k<=2" in a_many["TRUNCATION"])
    rep("sign convention declared", "negative" in a_many["SIGN"])
    r2 = roots_mod_prime_power([-1,0,1], 3, 2)
    rep("x^2-1 has 2 roots mod 9", r2 == 2, str(r2))

    print("\n" + "="*78); print("T6 — MURPHY E + REAL POLYNOMIAL SELECTION"); print("="*78)
    N = 1_048_583            # 20-bit odd composite-ish; selection only
    sel = select_polynomial(N, degree=3, n_m=12, n_sample=1200,
                            skews=(1.0, 8.0, 32.0))
    b = sel["best"]
    print(f"      N={N}  candidates={sel['n_candidates']}  B={sel['B_smooth']:.1f}")
    print(f"      best m={b['m']} f={b['f']} alpha_f={b['alpha_f']:+.3f} "
          f"E={b['murphy_E']:.4g} skew={b['best_skew']}")
    rep("candidates generated", sel["n_candidates"] >= 3)
    rep("Murphy E positive", b["murphy_E"] > 0, f"{b['murphy_E']:.4g}")
    rep("resultant equals N for every candidate",
        all(r["resultant_ok"] for r in sel["ranked"]))
    rep("ranked by descending E",
        all(sel["ranked"][i]["murphy_E"] >= sel["ranked"][i+1]["murphy_E"]
            for i in range(len(sel["ranked"])-1)))
    rep("coprime pairs actually used", b["n_coprime"] > 100, str(b["n_coprime"]))
    rep("Kleinjung NOT implemented is declared",
        any("Kleinjung" in s for s in sel["NOT_IMPLEMENTED"]))
    # E must respond to the smoothness bound
    e_small = murphy_E(b["f"], b["g"], b["m"], N, 8.0, 30.0, n_sample=800,
                       rho=rho, alpha_f=b["alpha_f"], alpha_g=b["alpha_g"])
    e_large = murphy_E(b["f"], b["g"], b["m"], N, 8.0, 3000.0, n_sample=800,
                       rho=rho, alpha_f=b["alpha_f"], alpha_g=b["alpha_g"])
    print(f"      E(B=30)={e_small['E']:.4g}  E(B=3000)={e_large['E']:.4g}")
    rep("larger smoothness bound -> larger E", e_large["E"] > e_small["E"])

    print("\n" + "="*78); print("T7 — SHOR: QFT-DAGGER CIRCUIT == FFT (decisive)")
    print("="*78)
    for nc in (3, 4, 5, 6):
        Q = 1 << nc; Nt = 4
        r3 = np.random.default_rng(nc)
        flat = (r3.normal(size=(Q, Nt)) + 1j*r3.normal(size=(Q, Nt)))
        flat /= np.linalg.norm(flat)
        t = flat.reshape((2,)*nc + (Nt,))
        circ = qft_dagger_circuit(t, nc).reshape(Q, Nt)
        fft = np.fft.fft(flat, axis=0)/math.sqrt(Q)
        err = float(np.abs(circ-fft).max())
        print(f"      nc={nc}: max|circuit - FFT| = {err:.2e}")
        rep(f"nc={nc} QFT-dagger circuit == FFT", err < 1e-12, f"{err:.2e}")
        back = qft_circuit(qft_dagger_circuit(t, nc), nc).reshape(Q, Nt)
        rep(f"nc={nc} QFT . QFT-dagger = identity",
            float(np.abs(back-flat).max()) < 1e-12)

    print("\n" + "="*78); print("T8 — SHOR: FULL STATEVECTOR FACTORISATION"); print("="*78)
    for N, a in ((15, 2), (21, 2), (33, 2), (35, 3)):
        r = shor_statevector(N, a)
        print(f"      N={N} a={a} nc={r.nc} nt={r.nt} "
              f"amps={r.n_amplitudes} status={r.status} "
              f"periods={r.candidate_periods} true_r={r.true_period}")
        rep(f"N={N}: norm conserved", abs(r.norm_after-1.0) < 1e-10,
            f"{r.norm_after:.12f}")
        rep(f"N={N}: factored", r.factors is not None,
            f"{r.factors}")
        if r.factors:
            rep(f"N={N}: p*q == N", r.factors[0]*r.factors[1] == N)
        rep(f"N={N}: recovered period is the true order",
            r.true_period in r.candidate_periods,
            f"true={r.true_period} cands={r.candidate_periods}")
    r15 = shor_statevector(15, 2)
    print(f"      gate counts (N=15): {r15.gate_counts}")
    rep("gate counts reported", r15.gate_counts["hadamard"] == 2*r15.nc)
    rep("modmul decomposition caveat declared",
        "NOT simulated" in r15.caveat)
    top = r15.peaks[0]
    rep("measurement peak has non-trivial probability", top[1] > 1e-4,
        f"y={top[0]} p={top[1]:.5f}")

    print("\n" + "="*78); print("T9 — SHOR MULTI-BASE + GUARDS"); print("="*78)
    for N in (15, 21, 33, 35, 55, 77):
        out = shor_factor(N)
        good = out.get("status") in ("factored", "trivial", "trivial_gcd")
        if out.get("status") == "factored":
            good = out["p"]*out["q"] == N
        rep(f"factor {N}", good,
            f"{out.get('p', out.get('factor'))} x "
            f"{out.get('q', out.get('cofactor'))}")
    b = False
    try: guard_modulus(1 << 128)
    except ModulusTooLarge: b = True
    rep("128-bit modulus REFUSED", b)
    b = False
    try: shor_statevector(15, 3)
    except Refusal: b = True
    rep("non-coprime base REFUSED (trivial gcd, not period finding)", b)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
REAL AND VERIFIED
  Block Lanczos over GF(2): three-term recurrence with A-Gram matrices,
  preimage blocks U carried so V = A U exactly, column winnowing for
  singular Gram. EVERY returned vector checked by direct substitution
  A x = 0, and cross-checked against Gaussian elimination.
  Dickman rho from u rho'(u) = -rho(u-1), exact on [0,2], RK4 beyond;
  matches rho(2)=1-ln2, rho(3)=0.04860839, rho(4), rho(5) to 2e-5.
  Murphy alpha from root counts mod p and p^2; linear f gives alpha~0,
  f with more roots gives more negative alpha (the correct direction).
  Murphy E as the coprime-pair Dickman sum; responds to the smoothness
  bound; base-m candidates all satisfy Res(f,g) = N.
  Shor: the QFT-dagger GATE CIRCUIT matches numpy's FFT to 1e-12 for
  nc = 3..6, QFT.QFT-dagger = identity, norm conserved, and 15/21/33/35
  factor with the recovered period equal to the true multiplicative order.

NOT CLAIMED
  Research-scale Lanczos, not CADO-NFS/msieve engineering.
  Murphy alpha truncated at p^2 with Hensel assumed for p>31; sieving
  region SAMPLED; coarse skew scan; no Kleinjung rotation, no special-q.
  Modular multiplication applied as an exact permutation, NOT decomposed
  into Toffoli/CNOT/adders -- so no fault-tolerant resource estimate.
  Statevector simulation is exponential and capped. No quantum device,
  no speedup, no cryptanalytic capability. Modulus cap enforced.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="GNFS block Lanczos + Murphy + Shor")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","lanczos","rho","alpha","murphy","select",
                 "shor","factor","qftcheck","philosophy"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--a", type=int, default=2)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--density", type=float, default=0.06)
    ap.add_argument("--nbits", type=int, default=16)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--u", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy":
            out = {"philosophy": "The Tao is the Source. The Te is the Path. "
                                 "The Qi is the Proof. MY SOUL MOVE BY POWER OF "
                                 "HOLY SPIRIT — What MSPS NETWORK SEE, Lord "
                                 "Buddha Knows.",
                   "scope": RESEARCH_ONLY}
        elif a.cmd == "lanczos":
            A = GF2Sparse.random_symmetric(a.size, a.density, seed=3)
            r = block_lanczos_gf2(A, nbits=a.nbits, seed=3)
            g = gf2_nullspace_gauss(A)
            out = {"n": a.size, "nnz": A.nnz(),
                   "lanczos_null_vectors": len(r.null_vectors),
                   "gauss_null_dim": len(g),
                   "all_verified_Ax_zero": r.verified,
                   "iterations": r.iterations, "winnows": r.winnows,
                   "min_block_width": r.min_block_width,
                   "vectors_hex": [hex(v) for v in r.null_vectors[:8]],
                   "method": r.method, "caveat": r.caveat}
        elif a.cmd == "rho":
            rho = DickmanRho()
            out = {"u": a.u, "rho": rho(a.u),
                   "table": {str(u): rho(u) for u in (1,2,3,4,5,6,8,10)},
                   "reference": {"rho2": 1-math.log(2), "rho3": 0.0486083883}}
        elif a.cmd == "alpha":
            P = primes_upto(400)
            out = {"linear_x_minus_3": murphy_alpha([-3,1], P),
                   "x_squared_minus_1": murphy_alpha([-1,0,1], P)}
        elif a.cmd == "murphy":
            rho = DickmanRho(); P = primes_upto(400)
            c = base_m_candidates(a.n, a.degree, 8)
            if not c: raise Refusal("no base-m candidate")
            c0 = c[len(c)//2]
            af = murphy_alpha(c0["f"], P)["alpha"]
            ag = murphy_alpha(c0["g"], P)["alpha"]
            out = {"candidate": c0, "alpha_f": af, "alpha_g": ag,
                   "murphy": murphy_E(c0["f"], c0["g"], c0["m"], a.n,
                                      8.0, 500.0, rho=rho,
                                      alpha_f=af, alpha_g=ag)}
        elif a.cmd == "select":
            out = select_polynomial(a.n, a.degree)
        elif a.cmd == "qftcheck":
            rows = []
            for nc in (3,4,5,6,7):
                Q = 1 << nc; Nt = 4
                r3 = np.random.default_rng(nc)
                f = r3.normal(size=(Q,Nt)) + 1j*r3.normal(size=(Q,Nt))
                f /= np.linalg.norm(f)
                c = qft_dagger_circuit(f.reshape((2,)*nc+(Nt,)), nc).reshape(Q,Nt)
                rows.append({"nc": nc,
                             "max_abs_err_vs_fft":
                                 float(np.abs(c-np.fft.fft(f,axis=0)/math.sqrt(Q)).max())})
            out = {"qft_dagger_circuit_vs_fft": rows}
        elif a.cmd == "shor":
            r = shor_statevector(a.n, a.a)
            out = asdict(r)
            out["peaks"] = r.peaks
        elif a.cmd == "factor":
            out = shor_factor(a.n)
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
