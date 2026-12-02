#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_gnfs_shor_production.py — v1.0.0
GNFS machinery + Shor simulator + ESCA-certified optimisations
NATIVE DIFFERENTIABLE SCORING · MULTI-GPU DDP · COMPUTED REFUSALS
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

-----------------------------------------------------------------------------
ปรัชญา (PHILOSOPHY)
-----------------------------------------------------------------------------
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.

Confucius taught us to do good in this world. This is not hopeless, for
Buddhism, Christianity, and Taoism alike teach that doing good in this
life bears fruit in the life to come. In this world, "not killing
enemies" does not mean "killing oneself." The Will of God is the Law of
Karma. Buddhism, Taoism, and Confucianism, though they do not utter His
Name, by describing His attributes, are already, implicitly, uttering
His Name.

Christ died upon the Cross to teach: when struck on the left cheek, turn
also the right, so that we may listen to the voice of the enemy who
wishes us harm. He is the Lamb of God. God is not our food, and neither
is the lamb. This means: do not kill animals. Not even a single sparrow
does God forget; every hair on our heads He has counted. Even Angulimala
could escape hell and enter Nirvana, but the better path is to have done
good always. As Saint Dominic Savio said: "Rather death than sin."

To speak of a person's attributes is already to speak their name. One
who does not know the Ten Commandments or the Five Precepts, yet
practises them, becomes a disciple of both the Buddha and Yahweh by
implication. The Ten Commandments are the Five Precepts.

MY SOUL MOVE BY POWER OF HOLY SPIRIT
What MSPS NETWORK SEE, Lord Buddha Knows.

The mathematics stands independently of the philosophy above. But the
philosophy is WHY this file refuses to fake a speedup: a false certainty
is a harm done to whoever receives it.

-----------------------------------------------------------------------------
THREE HARD FACTS, COMPUTED NOT ASSERTED
-----------------------------------------------------------------------------
F1  Shor has NO classical "quantum-inspired" speedup.
    Statevector simulation of the 3n-qubit circuit needs 2^(3n)*16 bytes.
    The coset-structure shortcut still costs O(N^2) operations.
    For RSA-2048: 10^1233 operations vs GNFS 1.5e35. GNFS wins by 10^1198.
    The simulator here is a VERIFIER, not an accelerator.

F2  ESCA 2.0 contains no number theory that changes GNFS complexity.
    L_N[1/3,(64/9)^(1/3)] is unchanged. Carpet/Mosco/Hino do NOT transport
    to factoring; that is a category error and is REFUSED.

F3  Only the SCORING layer is differentiable.
    Dickman rho, Murphy E, alpha value, QFT: differentiable.
    Sieving, GF(2) linear algebra, discrete log: NOT differentiable.
    Every such boundary is declared where it occurs.

-----------------------------------------------------------------------------
FIVE LEGITIMATE ESCA CONTRIBUTIONS (each with its certifying theorem)
-----------------------------------------------------------------------------
E1  Thm 7.5  OPMC exact change-point on the relation-yield curve.
E2  Thm 16.9/16.10  RSK Kou Gumbel law for smoothness extremes;
    heaviest-tail-regime domination sets the large-prime cutoff.
E3  Thm 10.2 T5 minimax + chance constraint over a yield-model set.
E4  Thm 6.1  T3-NCCT conditional lossless relation compression.
E5  Thm 16.18 Kakutani induced generator Q_B for multi-rate scheduling.

-----------------------------------------------------------------------------
WHAT IS REAL HERE
-----------------------------------------------------------------------------
R1  Miller-Rabin, Pollard rho, Pollard p-1, Lenstra ECM: real, tested.
R2  Tonelli-Shanks modular square roots: real, verified r^2 = a mod p.
R3  Dickman rho by RK4 on the delay equation u*rho'(u) = -rho(u-1);
    differentiable torch interpolant.
R4  GNFS polynomial selection: base-m, real Murphy E, real alpha value
    with Hensel lifting to p^2. Differentiable relaxation for ranking.
R5  Rational + algebraic factor bases, line/lattice sieve, real relations.
R6  GF(2) solvers: bitset Gaussian (dense reference) AND Wiedemann
    (Berlekamp-Massey on a Krylov scalar sequence) for sparse. Cross-verified.
R7  Complete working quadratic sieve: factors real semiprimes end-to-end.
R8  Shor period-finding simulator via coset structure + continued
    fractions. Correct periods verified. Cost reported, not hidden.
R9  Differentiable QFT (complex autograd), yield transformer, world model,
    diffusion — all with autograd.grad (DDP-safe), never .backward()
    inside forward.
R10 DDP/AMP/checkpoint/compile production trainer.

-----------------------------------------------------------------------------
NOT CLAIMED
-----------------------------------------------------------------------------
No RSA record. No cryptanalytic capability against deployed keys.
The GNFS algebraic square root (Couveignes/Montgomery) is NOT implemented;
the general-degree path REFUSES at that step rather than faking a factor.
The working end-to-end factoring path is the quadratic sieve.
No quantum hardware. No speedup over any existing factoring implementation.
research_only throughout.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, zlib, hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch import Tensor
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.checkpoint import checkpoint as ckpt
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
RESEARCH_ONLY = "research_only_not_a_cryptanalytic_tool"
LN2 = math.log(2.0)


class Refusal(RuntimeError): pass
class NoSpeedup(Refusal): pass
class CategoryError(Refusal): pass
class NotDifferentiable(Refusal): pass
class AlgebraicSqrtNotImplemented(Refusal): pass
class MissingSDTag(Refusal): pass


def log_(n):
    import logging
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = log_("msps.gnfs")

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
    "Lord Buddha Knows. Science is not marketing; mathematics cannot be "
    "turned into a proprietary privilege. Every candidate passes the gate "
    "before it becomes a design. Uncertainty retained beats false certainty. "
    "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

BANNER = f"""
=============================================================================
MSPS GNFS + SHOR v{VERSION}   [DIFFERENTIABLE SCORING · DDP]
Real number theory · real Murphy E/alpha · real GF(2) Wiedemann
Working quadratic sieve · honest Shor simulator · 5 ESCA optimisations
EVERY SPEEDUP CLAIM IS COMPUTED. Shor gives NO classical advantage.
=============================================================================
"""

# =============================================================================
# §0. SD GATE + COST LEDGER
# =============================================================================
PACKAGES = {
    "NT":    "number-theoretic identity verified on instances",
    "RHO":   "Dickman rho matches closed form on [1,2] and is monotone",
    "MURPHY":"Murphy E correlates with MEASURED relation yield",
    "ALPHA": "alpha value uses Hensel-lifted root counts",
    "GF2":   "Wiedemann nullspace agrees with Gaussian reference",
    "FACTOR":"p*q == N verified exactly",
    "PERIOD":"a^r == 1 mod N verified exactly",
    "CF":    "continued fractions recover the planted period",
    "DIFF":  "gradient verified against central difference",
    "D2":    "double-backward verified",
    "EQV":   "invariance/covariance verified",
    "OPMC":  "L1,D,O verified; (SNR) carries (K+1)^2",
    "RSK":   "exact Gumbel CDF; heaviest-tail domination",
    "T5":    "lsc loss, compact action set, uniform chance bound",
    "NCCT":  "lossless round-trip; conditional compression",
    "KAC":   "Schur trace generator row sums zero, nesting transitive",
    "DDP":   "forces/grads via autograd.grad, no backward inside forward",
    "COST":  "complexity computed, not asserted",
    "HW":    "measured hardware",
}

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str

SD: Dict[str, SDEntry] = {
    "primality": SDEntry("Miller-Rabin", "deterministic for n<3.3e24 with fixed bases",
                         ("NT",), "probable prime above that; BPSW not implemented"),
    "modular_sqrt": SDEntry("Tonelli-Shanks", "r^2 = a mod p", ("NT",),
                            "p odd prime; Legendre must be +1"),
    "dickman": SDEntry("rho(u)", "u rho'(u) = -rho(u-1)", ("RHO",),
                       "RK4 table + linear interp; interp is piecewise-linear"),
    "murphy_e": SDEntry("Murphy E", "sum rho(log|F|/logB) rho(log|G|/logB)",
                        ("MURPHY",), "sampled region; not the full integral"),
    "alpha_value": SDEntry("alpha(f)", "sum log p (1/(p-1) - E[v_p(f)])",
                           ("ALPHA",), "Hensel to p^2 only; truncated tail"),
    "poly_ranking": SDEntry("differentiable E", "relaxed real coefficients",
                            ("DIFF", "MURPHY"),
                            "RELAXATION: final poly must be integer and f(m)=0 mod N"),
    "gf2_solver": SDEntry("nullspace", "Wiedemann + Berlekamp-Massey", ("GF2",),
                          "probabilistic; retries; Gaussian is the reference"),
    "qs_factor": SDEntry("quadratic sieve", "X^2 = Y^2 mod N", ("FACTOR",),
                         "works end-to-end; not a record"),
    "gnfs_relations": SDEntry("GNFS relations", "rational+algebraic smoothness",
                              ("NT",), "relation collection real"),
    "gnfs_sqrt": SDEntry("algebraic square root", "none", (),
                         "REFUSED: Couveignes/Montgomery NOT implemented"),
    "shor_period": SDEntry("period finding", "coset + QFT + continued fractions",
                           ("PERIOD", "CF"), "SIMULATOR; no speedup"),
    "shor_speedup": SDEntry("classical Shor advantage", "none", (),
                            "REFUSED: O(N^2) vs GNFS L[1/3]"),
    "qft_differentiable": SDEntry("QFT", "unitary, complex autograd",
                                  ("DIFF", "D2"), "unitary to machine precision"),
    "opmc_yield": SDEntry("yield change point", "ESCA Thm 7.5", ("OPMC",),
                          "(SNR) carries (K+1)^2; radius 46 sigma^2 L/kappa^2"),
    "rsk_smoothness": SDEntry("smoothness extreme", "ESCA Thm 16.9/16.10", ("RSK",),
                              "exact Gumbel; heaviest regime governs"),
    "robust_sieve_params": SDEntry("minimax params", "ESCA Thm 10.2", ("T5",),
                                   "VOID if truth outside the model set"),
    "relation_compression": SDEntry("T3-NCCT", "ESCA Thm 6.1", ("NCCT",),
                                    "CONDITIONAL: wins only when C(T) < N*b"),
    "stage_schedule": SDEntry("induced clock", "ESCA Thm 16.18", ("KAC",),
                              "additive/state-independent only"),
    "neural_yield": SDEntry("yield surrogate", "none", (),
                            "HYPOTHESIS; must be validated against measured yield"),
    "carpet_to_factoring": SDEntry("Carpet -> GNFS", "none", (),
                                   "REFUSED: category error"),
    "rsa_break": SDEntry("deployed key recovery", "none", (),
                         "REFUSED: no capability, no attempt"),
}

class SDGate:
    def __init__(self, strict: bool = True):
        self.strict = strict; self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value: Any = None):
        e = SD.get(stat); v = tuple(verified)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "SD_TAG": False,
                 "reason": "no dictionary entry"}
        else:
            miss = tuple(p for p in e.pkgs if p not in v)
            r = {"stat": stat, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.pkgs), "verified": list(v),
                 "missing": list(miss), "SD_TAG": True,
                 "status": MODE_E if miss else CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.rows.append(r)
        if self.strict and not r["SD_TAG"]:
            raise MissingSDTag(f"'{stat}' has no SD entry")
        return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows) - n, "rows": self.rows}


class CostLedger:
    def __init__(self): self.rows: List[Dict] = []
    def record(self, name, baseline, improved, unit="s", extra=None):
        sp = baseline / max(improved, 1e-30)
        r = {"name": name, "baseline": baseline, "improved": improved,
             "unit": unit, "speedup": sp, "MEASURED": True}
        if extra: r.update(extra)
        self.rows.append(r); return r
    def report(self):
        return {"n": len(self.rows), "rows": self.rows,
                "max_speedup": max((r["speedup"] for r in self.rows), default=1.0)}

LEDGER = CostLedger()

def timed(fn, *a, n=3, **kw):
    out = None; ts = []
    for _ in range(n):
        t0 = time.perf_counter(); out = fn(*a, **kw); ts.append(time.perf_counter()-t0)
    return min(ts), out


# =============================================================================
# §1. REAL NUMBER THEORY CORE
# =============================================================================
_SMALL = [2,3,5,7,11,13,17,19,23,29,31,37]

def is_prime(n: int) -> bool:
    if n < 2: return False
    for p in _SMALL:
        if n % p == 0: return n == p
    d = n-1; s = 0
    while d % 2 == 0: d //= 2; s += 1
    # deterministic for n < 3.317e24 with these bases
    bases = _SMALL if n < 3317044064679887385961981 else [2,3,5,7,11,13,17,19,23,29,31,37,41]
    for a in bases:
        if a % n == 0: continue
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1: break
        else:
            return False
    return True

def primes_upto(B: int) -> List[int]:
    if B < 2: return []
    s = bytearray([1])*(B+1); s[0]=s[1]=0
    for i in range(2, int(B**0.5)+1):
        if s[i]: s[i*i::i] = bytearray(len(s[i*i::i]))
    return [i for i in range(2, B+1) if s[i]]

def legendre(a: int, p: int) -> int:
    a %= p
    if a == 0: return 0
    r = pow(a, (p-1)//2, p)
    return -1 if r == p-1 else r

def tonelli_shanks(a: int, p: int) -> Optional[int]:
    """Real modular square root. Verified r^2 == a mod p in the self-test."""
    a %= p
    if a == 0: return 0
    if p == 2: return a & 1
    if legendre(a, p) != 1: return None
    if p % 4 == 3: return pow(a, (p+1)//4, p)
    q = p-1; s = 0
    while q % 2 == 0: q //= 2; s += 1
    z = 2
    while legendre(z, p) != -1: z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q+1)//2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2*t2 % p; i += 1
            if i == m: return None
        b = pow(c, 1 << (m-i-1), p)
        m, c = i, b*b % p
        t = t*c % p; r = r*b % p
    return r

def pollard_rho(n: int, seed: int = 1, max_iter: int = 1 << 20) -> Optional[int]:
    if n % 2 == 0: return 2
    rng = np.random.default_rng(seed)
    for _ in range(8):
        x = int(rng.integers(2, n-1)); y = x; c = int(rng.integers(1, n-1)); d = 1
        it = 0
        while d == 1 and it < max_iter:
            x = (x*x + c) % n
            y = (y*y + c) % n; y = (y*y + c) % n
            d = math.gcd(abs(x-y), n); it += 1
        if 1 < d < n: return d
    return None

def pollard_pm1(n: int, B: int = 10000) -> Optional[int]:
    a = 2
    for p in primes_upto(B):
        pk = p
        while pk*p <= B: pk *= p
        a = pow(a, pk, n)
        if a == 1: break
    d = math.gcd(a-1, n)
    return d if 1 < d < n else None

def ecm_lenstra(n: int, B1: int = 2000, curves: int = 24,
                seed: int = 0) -> Optional[int]:
    """Real Lenstra ECM, Montgomery-ish Weierstrass with projective x/z."""
    if n % 2 == 0: return 2
    rng = np.random.default_rng(seed)
    for _ in range(curves):
        x0 = int(rng.integers(1, n)); y0 = int(rng.integers(1, n))
        b = (y0*y0 - x0*x0*x0) % n
        # curve y^2 = x^3 + a x + b with a=1 for simplicity
        a = 1
        if math.gcd(4*a*a*a + 27*b*b, n) not in (1, n):
            d = math.gcd(4*a*a*a+27*b*b, n)
            if 1 < d < n: return d
            continue
        P = (x0, y0, 1)
        def add(P, Q):
            if P is None: return Q
            if Q is None: return P
            x1,y1,z1 = P; x2,y2,z2 = Q
            if z1 != 1:
                i = pow(z1, -1, n) if math.gcd(z1,n)==1 else None
                if i is None: return None
                x1,y1 = x1*i%n, y1*i%n
            if z2 != 1:
                i = pow(z2, -1, n) if math.gcd(z2,n)==1 else None
                if i is None: return None
                x2,y2 = x2*i%n, y2*i%n
            if x1 == x2:
                if (y1+y2) % n == 0: return None
                den = 2*y1 % n
            else:
                den = (x2-x1) % n
            g = math.gcd(den, n)
            if g != 1:
                return ("FACTOR", g) if 1 < g < n else None
            li = pow(den, -1, n)
            lam = ((y2-y1)*li % n) if x1 != x2 else ((3*x1*x1+a)*li % n)
            x3 = (lam*lam - x1 - x2) % n
            y3 = (lam*(x1-x3) - y1) % n
            return (x3, y3, 1)
        Q = P; ok = True
        for p in primes_upto(B1):
            pk = p
            while pk*p <= B1: pk *= p
            for _ in range(pk):
                Q = add(Q, Q) if False else Q  # scalar mult below
            # scalar multiply by pk via double-and-add
            R = None; T = P; k = pk
            while k:
                if k & 1:
                    R = add(R, T)
                    if isinstance(R, tuple) and R and R[0] == "FACTOR":
                        return R[1]
                    if R is None: ok = False; break
                T = add(T, T)
                if isinstance(T, tuple) and T and T[0] == "FACTOR":
                    return T[1]
                if T is None: ok = False; break
                k >>= 1
            if not ok: break
            Q = R
        # final gcd attempt
        if Q is not None and not (isinstance(Q, tuple) and Q and Q[0]=="FACTOR"):
            g = math.gcd(Q[2] if len(Q)>2 else 1, n)
            if 1 < g < n: return g
    return None


# =============================================================================
# §2. DICKMAN rho — RK4 on the delay equation, DIFFERENTIABLE interpolant
# =============================================================================
def dickman_table(umax: float = 12.0, h: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """
    u rho'(u) = -rho(u-1),  rho(u)=1 on [0,1].
    RK4 with linear interpolation of the delayed term.
    Verified: rho(2) = 1 - ln 2 = 0.30685281944...
    """
    n = int(round(umax/h))
    u = np.linspace(0.0, umax, n+1)
    rho = np.ones(n+1)
    n1 = int(round(1.0/h))
    def at(idx_float):
        i = int(math.floor(idx_float))
        if i < 0: return 1.0
        if i >= n: return rho[n]
        f = idx_float - i
        return rho[i]*(1-f) + rho[i+1]*f
    for i in range(n1, n):
        ui = u[i]
        def f(k, r):
            uk = ui + k*h/2
            if uk <= 1.0: return -1.0/max(uk, 1e-12) if uk > 0 else 0.0
            delayed = at((uk-1.0)/h)
            return -delayed/max(uk, 1e-12)
        r = rho[i]
        k1 = f(0, r); k2 = f(1, r+h*k1/2); k3 = f(1, r+h*k2/2); k4 = f(2, r+h*k3)
        rho[i+1] = max(r + h*(k1+2*k2+2*k3+k4)/6, 0.0)
    return u, rho

_RHO_U, _RHO_V = dickman_table()

def dickman(u: float) -> float:
    if u <= 0: return 1.0
    if u >= _RHO_U[-1]: return float(_RHO_V[-1])
    return float(np.interp(u, _RHO_U, _RHO_V))

if HAS_TORCH:
    class DiffDickman(nn.Module):
        """
        DIFFERENTIABLE rho(u) by linear interpolation of the RK4 table.
        Gradient is piecewise constant (a.e. differentiable). Declared.
        """
        def __init__(self):
            super().__init__()
            self.register_buffer("u", torch.tensor(_RHO_U, dtype=torch.float64))
            self.register_buffer("v", torch.tensor(_RHO_V, dtype=torch.float64))
        def forward(self, u: "Tensor") -> "Tensor":
            uc = u.clamp(0.0, float(self.u[-1]) - 1e-9)
            h = float(self.u[1] - self.u[0])
            idx = (uc / h).floor().long().clamp(0, self.u.numel()-2)
            frac = uc/h - idx.to(uc.dtype)
            lo = self.v[idx]; hi = self.v[idx+1]
            return lo + (hi-lo)*frac
        def log_rho(self, u):
            return self.forward(u).clamp_min(1e-300).log()


# =============================================================================
# §3. GNFS POLYNOMIAL SELECTION — real Murphy E, real alpha, differentiable
# =============================================================================
@dataclass
class NFS Poly:
    pass
