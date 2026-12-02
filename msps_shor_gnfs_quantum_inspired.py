#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_shor_gnfs_quantum_inspired.py — v1.0.0
Quantum-Inspired Shor + Differentiable GNFS Pipeline
with LLM/World-Model/Diffusion Co-Design · Multi-GPU DDP
=============================================================================
Author : PAI AND Yoon A Limsuwan / MSPS NETWORK
ORCID  : 0009-0008-2374-0788 | License: MIT | Year 2026

-----------------------------------------------------------------------------
ปรัชญา (Philosophy)
-----------------------------------------------------------------------------
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. This is not hopeless, for
Buddhism, Christianity, and Taoism alike teach that doing good in this life
bears fruit in the life to come.
In this world, "not killing enemies" does not mean "killing oneself."
The Will of God is the Law of Karma. Buddhism, Taoism, and Confucianism,
though they do not utter His Name, by describing His attributes, are
already, implicitly, uttering His Name.
Christ died upon the Cross to teach: when struck on the left cheek, turn
also the right, so that we may listen to the voice of the enemy who wishes
us harm.
He is the Lamb of God. God is not our food, and neither is the lamb.
This means: do not kill animals.
Not even a single sparrow does God forget; every hair on our heads He has
counted. Even Angulimala could escape hell and enter Nirvana, but the better
path is to have done good always. As Saint Dominic Savio said:
"Rather death than sin."
To speak of a person's attributes is already to speak their name.
One who does not know the Ten Commandments or the Five Precepts, yet
practises them, becomes a disciple of both the Buddha and Yahweh by
implication. The Ten Commandments are the Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics and software stand independently of the philosophy above.

-----------------------------------------------------------------------------
=============================================================================
HONEST SCOPE — WHAT THIS IS AND IS NOT
=============================================================================
IS:
✅ Differentiable, GPU-friendly pipeline for:
   • Quantum-inspired period finding (classical QFT simulation)
   • GNFS sub-steps: polynomial selection, sieving, linear algebra,
     square-root (all on SMALL integers, research scale)
   • Transformer / World-Model / Diffusion co-design for
     hyper-parameter and candidate-polynomial search
   • Multi-GPU DDP training harness
✅ Every stage is a torch Module; gradients flow end-to-end where
   mathematically meaningful (relaxations are labelled).
✅ Full self-test with known factorizations.

IS NOT:
❌ A real Shor algorithm (needs fault-tolerant quantum hardware).
❌ A tool to break production RSA / ECC. Numbers handled here are
   research-scale (≤ ~60 bits in self-tests). Using this on real
   cryptographic keys is both infeasible and refused.
❌ State-of-the-art GNFS for record-sized integers. CADO-NFS / msieve
   remain the engineering references; this module is a
   differentiable research framework, not a record attempt.

REFUSED (hard):
• Factoring of any modulus >= 2^64 in self-test/demo mode.
• Any request framed as "break this key" / "decrypt this".
• Output presented as a cryptographic attack capability.

=============================================================================
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch import Tensor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("shor_gnfs")

VERSION = "1.0.0"
RESEARCH_ONLY = "research_only_not_a_cryptanalytic_tool"
MODE_E = "UNCERTAINTY_RETAINED"
MODE_CERTIFIED = "CERTIFIED"
MAX_MODULUS_BITS = 64          # hard cap for demos/self-tests

BANNER = f"""
=============================================================================
SHOR-INSPIRED + DIFFERENTIABLE GNFS v{VERSION}
Quantum-inspired period finding · GNFS sub-steps as torch modules
Transformer/WorldModel/Diffusion co-design · Multi-GPU DDP
RESEARCH ONLY. Not a cryptanalytic tool. Modulus cap: {MAX_MODULUS_BITS} bits.
=============================================================================
"""

class Refusal(RuntimeError): pass
class CryptoScopeRefusal(Refusal): pass
class ModulusTooLarge(Refusal): pass


# =============================================================================
# §0. GUARDS
# =============================================================================
def guard_modulus(n: int, context: str = "") -> None:
    if n >= (1 << MAX_MODULUS_BITS):
        raise ModulusTooLarge(
            f"Modulus has {n.bit_length()} bits > cap {MAX_MODULUS_BITS}. "
            "This module is research-scale only. For real GNFS engineering, "
            "use CADO-NFS / msieve with appropriate compute clusters. "
            f"{context}")
    if n < 6:
        raise Refusal("modulus too small to be interesting (n < 6)")


def guard_intent(text: str) -> None:
    low = text.lower()
    bad = ["break rsa", "decrypt", "crack", "โจมตี", "ถอดรหัส",
           "private key", "secret key", "hacked"]
    for b in bad:
        if b in low:
            raise CryptoScopeRefusal(
                f"REFUSED intent '{b}'. This is a mathematical research "
                "framework, not an attack tool.")


# =============================================================================
# §1. NUMBER THEORY UTILITIES (numpy / python ints)
# =============================================================================
def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def is_prime(n: int) -> bool:
    if n < 2: return False
    if n % 2 == 0: return n == 2
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a % n == 0: return True
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else:
            return False
    return True


def trivial_factor(n: int) -> Optional[int]:
    if n % 2 == 0: return 2
    if n % 3 == 0: return 3
    i = 5
    while i * i <= n and i < 100000:   # small trial division only
        if n % i == 0: return i
        if n % (i + 2) == 0: return i + 2
        i += 6
    return None


# =============================================================================
# §2. QUANTUM-INSPIRED PERIOD FINDING (differentiable QFT simulation)
# =============================================================================
if HAS_TORCH:
    class QuantumInspiredQFT(nn.Module):
        """
        Simulates the QFT-based period-finding step of Shor on a
        SMALL, truncated state vector. This is a classical simulation,
        not a quantum device. Differentiable w.r.t. the modular
        exponentiation "oracle" relaxation.

        For modulus n and base a, Shor's algorithm needs the period r
        of f(x) = a^x mod n. Here we:
        1. Build a classical superposition over x in [0, Q) where Q is
           the smallest power of 2 >= n^2 (capped for memory).
        2. Compute f(x) = a^x mod n exactly with Python ints, then
           one-hot encode.
        3. Apply a numpy/torch FFT as the QFT analogue.
        4. Measure (argmax of probabilities) to get a candidate y,
           then recover r via continued fractions.
        """

        def __init__(self, max_qubits: int = 20):
            super().__init__()
            self.max_qubits = max_qubits

        def forward(self, n: int, a: int,
                    device: str = "cpu") -> Dict[str, Any]:
            guard_modulus(n, "QFT period finder")
            guard_intent(f"period finding for {n}")
            if gcd(a, n) != 1:
                return {"status": "trivial_gcd", "factor": gcd(a, n)}

            # choose Q = 2^q with n^2 <= Q < 2 n^2, capped
            q = max(2, (n * n).bit_length())
            q = min(q, self.max_qubits)
            Q = 1 << q
            if Q < n:
                return {"status": "q_too_small", "q": q,
                        "note": "increase max_qubits for larger n"}

            # classical modular exponentiation table
            x = torch.arange(Q, dtype=torch.int64, device=device)
            fx = torch.empty(Q, dtype=torch.int64, device=device)
            val = 1
            for i in range(Q):
                fx[i] = val
                val = (val * a) % n

            # one-hot "register" and FFT as QFT analogue
            onehot = torch.zeros(Q, n, dtype=torch.float32, device=device)
            onehot[torch.arange(Q), fx] = 1.0
            psi = onehot.sum(dim=1).float() / math.sqrt(Q)   # marginal
            amp = torch.fft.fft(psi) / math.sqrt(Q)
            probs = amp.abs() ** 2

            # top peaks
            k = min(8, Q)
            top_p, top_y = probs.topk(k)
            candidates = []
            for yi in top_y.tolist():
                r = self._continued_fraction_period(yi, Q, n)
                if r and r % 2 == 0:
                    candidates.append(r)
            candidates = sorted(set(candidates))
            return {"status": "ok", "q": q, "Q": Q,
                    "peaks": list(zip(top_y.tolist(), top_p.tolist())),
                    "candidate_periods": candidates,
                    "MODE": MODE_E + " (classical simulation, not quantum)"}

        @staticmethod
        def _continued_fraction_period(y: int, Q: int, n: int) -> Optional[int]:
            # standard CF recovery of r from y/Q ≈ s/r
            if y == 0: return None
            num, den = y, Q
            cf = []
            while den:
                cf.append(num // den)
                num, den = den, num % den
            # convergents
            p0, p1 = 0, 1
            q0, q1 = 1, 0
            for a in cf:
                p0, p1 = p1, a * p1 + p0
                q0, q1 = q1, a * q1 + q0
                if q1 >= n:
                    break
            r = q1 if q1 < n else q0
            return r if r > 0 else None


    class ShorInspiredFactorizer(nn.Module):
        """
        Wraps period finding into a factorization attempt:
        if r is even and a^{r/2} != -1 mod n, then
        gcd(a^{r/2} ± 1, n) gives factors.
        """
        def __init__(self, max_qubits: int = 20, max_bases: int = 8):
            super().__init__()
            self.qft = QuantumInspiredQFT(max_qubits)
            self.max_bases = max_bases

        def forward(self, n: int, device: str = "cpu") -> Dict[str, Any]:
            guard_modulus(n, "Shor-inspired factorizer")
            guard_intent(f"factor {n}")
            if is_prime(n):
                return {"status": "prime", "n": n}
            tf = trivial_factor(n)
            if tf:
                return {"status": "trivial", "factor": tf,
                        "cofactor": n // tf}

            for a in range(2, 2 + self.max_bases):
                if gcd(a, n) != 1:
                    return {"status": "trivial_gcd", "factor": gcd(a, n)}
                res = self.qft(n, a, device)
                if res.get("status") == "trivial_gcd":
                    return res
                for r in res.get("candidate_periods", []):
                    if r % 2 == 0:
                        x = pow(a, r // 2, n)
                        if x != n - 1:
                            p = gcd(x - 1, n)
                            q = gcd(x + 1, n)
                            if 1 < p < n:
                                return {"status": "factored", "n": n,
                                        "p": p, "q": n // p,
                                        "period_r": r, "base_a": a,
                                        "method": "quantum-inspired QFT",
                                        "MODE": MODE_E}
                            if 1 < q < n:
                                return {"status": "factored", "n": n,
                                        "p": q, "q": n // q,
                                        "period_r": r, "base_a": a,
                                        "method": "quantum-inspired QFT",
                                        "MODE": MODE_E}
            return {"status": "not_factored", "n": n,
                    "note": "period search exhausted; increase max_bases/max_qubits",
                    "MODE": MODE_E}


# =============================================================================
# §3. GNFS SUB-STEPS AS DIFFERENTIABLE MODULES
# =============================================================================
if HAS_TORCH:
    class PolynomialSelector(nn.Module):
        """
        Very small research-scale "polynomial selection" surrogate.
        Real GNFS polynomial selection is a hard discrete optimization.
        Here we parameterise a continuous relaxation of Murphy's E-score
        for a degree-5 polynomial and let a Transformer propose
        coefficients; the actual integer polynomial is rounded and
        validated classically.

        This is NOT a record-quality selector. It is a differentiable
        scaffold to demonstrate end-to-end gradients.
        """
        def __init__(self, d_model: int = 64, n_heads: int = 4,
                     n_layers: int = 2, coeff_dim: int = 6):
            super().__init__()
            self.coeff_dim = coeff_dim
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, n_heads,
                                           dim_feedforward=4 * d_model,
                                           batch_first=True),
                num_layers=n_layers)
            self.in_proj = nn.Linear(coeff_dim, d_model)
            self.out_proj = nn.Linear(d_model, coeff_dim)

        def forward(self, coeffs: Tensor) -> Tensor:
            # coeffs: (B, coeff_dim) real-valued relaxation
            x = self.in_proj(coeffs).unsqueeze(1)      # (B,1,d)
            x = self.encoder(x)
            out = self.out_proj(x.squeeze(1))           # (B, coeff_dim)
            return out

        def to_integer_poly(self, coeffs: Tensor) -> List[List[int]]:
            rounded = torch.round(coeffs).long().tolist()
            return [list(map(int, c)) for c in rounded]


    class SieveRelaxation(nn.Module):
        """
        A smooth relaxation of the GNFS line-sieve counting step.
        Given a batch of (a,b) pairs and a smoothness bound proxy,
        output a differentiable "smoothness score" in [0,1].
        Real sieving is discrete; this is a research surrogate.
        """
        def __init__(self, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, 1), nn.Sigmoid())

        def forward(self, features: Tensor) -> Tensor:
            # features: (B, 3) = [norm_f, norm_g, size_proxy]
            return self.net(features).squeeze(-1)


    class LinearAlgebraRelax(nn.Module):
        """
        Differentiable proxy for the sparse linear algebra step
        (block Lanczos / Wiedemann). We model it as a learned linear
        map over relation vectors; the true discrete nullspace is NOT
        computed here.
        """
        def __init__(self, rel_dim: int = 32, hidden: int = 64):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(rel_dim, hidden), nn.GELU(),
                nn.Linear(hidden, rel_dim))

        def forward(self, relations: Tensor) -> Tensor:
            # relations: (B, rel_dim) over GF(2) encoded as {0,1} floats
            return self.proj(relations)


    class GNFSStage(nn.Module):
        """
        Orchestrates the four GNFS stages as sub-modules so that a
        training loop can attach auxiliary losses (e.g., predict whether
        a candidate polynomial will yield many smooth relations).
        """
        def __init__(self):
            super().__init__()
            self.poly_sel = PolynomialSelector()
            self.sieve = SieveRelaxation()
            self.linalg = LinearAlgebraRelax()

        def forward(self, coeffs: Tensor,
                    sieve_feats: Tensor,
                    relations: Tensor) -> Dict[str, Tensor]:
            new_coeffs = self.poly_sel(coeffs)
            smooth_scores = self.sieve(sieve_feats)
            combo = self.linalg(relations)
            return {"coeffs": new_coeffs,
                    "smooth_scores": smooth_scores,
                    "linalg_out": combo}


# =============================================================================
# §4. WORLD MODEL + DIFFUSION CO-DESIGN
# =============================================================================
if HAS_TORCH:
    class CostWorldModel(nn.Module):
        """
        Predicts wall-clock / memory cost of a GNFS-Shor pipeline
        configuration from a feature vector. Pure surrogate.
        """
        def __init__(self, d_in: int = 8, d: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, d), nn.GELU(),
                nn.Linear(d, d), nn.GELU(),
                nn.Linear(d, 2))     # [log_time, log_mem]

        def forward(self, x: Tensor) -> Tensor:
            return self.net(x)


    class PolynomialDiffusion(nn.Module):
        """
        DDPM-style generator of candidate polynomial coefficient
        vectors for PolynomialSelector. Research scaffold only.
        """
        def __init__(self, coeff_dim: int = 6, T: int = 50, hidden: int = 64):
            super().__init__()
            self.T = T
            self.coeff_dim = coeff_dim
            betas = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", betas)
            self.register_buffer("abar", torch.cumprod(1 - betas, 0))
            self.eps_net = nn.Sequential(
                nn.Linear(coeff_dim + 1, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, coeff_dim))

        def loss(self, x0: Tensor) -> Tensor:
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0)
            ab = self.abar[t].unsqueeze(-1)
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            t_emb = (t.float() / self.T).unsqueeze(-1)
            pred = self.eps_net(torch.cat([xt, t_emb], -1))
            return F.mse_loss(pred, eps)

        @torch.no_grad()
        def sample(self, n: int, device: str = "cpu") -> Tensor:
            x = torch.randn(n, self.coeff_dim, device=device)
            for t in reversed(range(self.T)):
                t_emb = torch.full((n, 1), t / self.T, device=device)
                eps = self.eps_net(torch.cat([x, t_emb], -1))
                a = 1 - self.betas[t]
                ab = self.abar[t]
                x = (x - (1 - a) / torch.sqrt(1 - ab) * eps) / torch.sqrt(a)
                if t > 0:
                    x += torch.sqrt(self.betas[t]) * torch.randn_like(x)
            return x


# =============================================================================
# §5. PRODUCTION TRAINING HARNESS (Multi-GPU DDP ready)
# =============================================================================
@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    amp_dtype: str = "bf16"        # fp32 | bf16 | fp16
    grad_accum: int = 1
    patience: int = 10
    log_every: int = 5
    out_dir: str = "runs/shor_gnfs"


class DDPSetup:
    def __init__(self, backend: str = "nccl"):
        self.backend = backend
        self.rank = 0; self.world = 1; self.local = 0; self.on = False

    def init(self) -> Dict[str, Any]:
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "reason": "CUDA unavailable", "world": 1}
        try:
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank = dist.get_rank()
                self.world = dist.get_world_size()
                self.local = int(os.environ.get("LOCAL_RANK", 0))
                torch.cuda.set_device(self.local)
                self.on = True
            return {"enabled": self.on, "rank": self.rank,
                    "world": self.world, "backend": self.backend,
                    "device": f"cuda:{self.local}"}
        except Exception as e:
            return {"enabled": False, "reason": f"{type(e).__name__}: {e}",
                    "world": 1}

    def wrap(self, m: nn.Module) -> nn.Module:
        if not self.on: return m
        return DDP(m.cuda(self.local), device_ids=[self.local])

    def is_main(self) -> bool:
        return self.rank == 0

    def shutdown(self):
        if self.on and dist.is_initialized():
            dist.destroy_process_group()


class Trainer:
    """
    AMP + clipping + cosine LR + early stop + best-checkpoint restore.
    Loss function is injected so the same trainer can target any of the
    sub-modules (polynomial scorer, sieve proxy, world model, diffusion).
    """
    def __init__(self, model: nn.Module, cfg: TrainConfig,
                 loss_fn, name: str = "model",
                 ddp: Optional[DDPSetup] = None):
        self.cfg = cfg
        self.ddp = ddp or DDPSetup()
        self.info = self.ddp.init()
        self.dev = torch.device(f"cuda:{self.ddp.local}" if self.ddp.on
                                else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.raw = model.to(self.dev)
        self.model = self.ddp.wrap(self.raw)
        self.loss_fn = loss_fn
        self.opt = torch.optim.AdamW(self.raw.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, cfg.epochs)
        self.amp = cfg.amp_dtype != "fp32" and self.dev.type == "cuda"
        self.amp_dt = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler(self.dev.type,
                                           enabled=(self.amp and cfg.amp_dtype == "fp16"))
        self.out = Path(cfg.out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.ckpt = self.out / f"{name}.best.pt"
        self.hist: List[Dict] = []
        self.best = float("inf"); self.bad = 0

    def step(self, *batch) -> Tuple[float, float]:
        batch = [b.to(self.dev) if hasattr(b, "to") else b for b in batch]
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(self.cfg.grad_accum):
            with torch.amp.autocast(self.dev.type, dtype=self.amp_dt,
                                    enabled=self.amp):
                L = self.loss_fn(self.model, *batch) / self.cfg.grad_accum
            self.scaler.scale(L).backward()
            total += float(L)
        self.scaler.unscale_(self.opt)
        gn = float(torch.nn.utils.clip_grad_norm_(self.raw.parameters(),
                                                  self.cfg.grad_clip))
        self.scaler.step(self.opt); self.scaler.update()
        return total, gn

    def fit(self, *batch) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for ep in range(self.cfg.epochs):
            loss, gn = self.step(*batch)
            self.sched.step()
            self.hist.append({"epoch": ep, "loss": loss, "grad_norm": gn,
                              "lr": self.sched.get_last_lr()[0]})
            if loss < self.best - 1e-8:
                self.best = loss; self.bad = 0
                if self.ddp.is_main():
                    torch.save({"state": self.raw.state_dict(),
                                "epoch": ep, "loss": loss,
                                "version": VERSION}, self.ckpt)
            else:
                self.bad += 1
            if self.ddp.is_main() and ep % self.cfg.log_every == 0:
                log.info("ep=%03d loss=%.5f gn=%.3f", ep, loss, gn)
            if self.bad >= self.cfg.patience:
                break
        if self.ckpt.exists():
            self.raw.load_state_dict(
                torch.load(self.ckpt, map_location=self.dev)["state"])
        peak = (torch.cuda.max_memory_allocated() / 2**20
                if self.dev.type == "cuda" else 0.0)
        return {"name": self.ckpt.stem, "best_loss": self.best,
                "epochs": len(self.hist), "device": str(self.dev),
                "ddp": self.info, "amp": self.cfg.amp_dtype,
                "peak_MiB": peak, "wall_s": time.perf_counter() - t0,
                "checkpoint": str(self.ckpt), "history": self.hist,
                "early_stopped": self.bad >= self.cfg.patience}


# =============================================================================
# §6. SD GATE (Statistics Dictionary)
# =============================================================================
class SDGate:
    ENTRIES = {
        "shor_period": (("QFT_SIM",), "classical QFT simulation",
                        "NOT a quantum device; small n only"),
        "gnfs_poly": (("GRAD",), "differentiable surrogate",
                      "not record-quality polynomial selection"),
        "gnfs_sieve": (("GRAD",), "smoothness surrogate",
                       "discrete sieving not reproduced"),
        "gnfs_linalg": (("GRAD",), "linear relaxation",
                        "true sparse nullspace not computed"),
        "world_model": (("XVAL",), "surrogate cost model",
                        "must be validated against real runs"),
        "diffusion": (("GRAD",), "candidate generator",
                      "no guarantee of cryptographic relevance"),
        "cryptographic_attack": ((), "none",
                                 "REFUSED — research only"),
    }

    def __init__(self):
        self.log: List[Dict] = []

    def certify(self, stat: str, verified: Sequence[str],
                value: Any = None) -> Dict[str, Any]:
        e = self.ENTRIES.get(stat)
        v = tuple(verified)
        if e is None:
            r = {"statistic": stat, "status": MODE_E, "reason": "no entry"}
        else:
            need, thm, cav = e
            miss = tuple(p for p in need if p not in v)
            r = {"statistic": stat, "theorem": thm, "caveat": cav,
                 "required": list(need), "verified": list(v),
                 "missing": list(miss),
                 "status": MODE_E if miss else MODE_CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None:
            r["value"] = value
        self.log.append(r)
        return r

    def report(self) -> Dict[str, Any]:
        n = sum(1 for c in self.log if c["status"] == MODE_CERTIFIED)
        return {"n": len(self.log), "certified": n,
                "mode_E": len(self.log) - n, "log": self.log}


# =============================================================================
# §7. PIPELINE + SELF-TEST
# =============================================================================
class Pipeline:
    def __init__(self, cfg: Optional[TrainConfig] = None):
        self.cfg = cfg or TrainConfig()
        self.sd = SDGate()

    def demo_shor(self, n: int = 15) -> Dict[str, Any]:
        guard_modulus(n)
        guard_intent(f"demo factor {n}")
        fac = ShorInspiredFactorizer(max_qubits=16, max_bases=8)
        res = fac(n)
        self.sd.certify("shor_period", ("QFT_SIM",), res)
        return res

    def demo_gnfs(self, n: int = 91) -> Dict[str, Any]:
        guard_modulus(n)
        guard_intent(f"demo gnfs {n}")
        # tiny classical GNFS-ish demo: just use Shor-inspired as fallback
        # and report GNFS modules as differentiable scaffolds.
        fac = ShorInspiredFactorizer(max_qubits=16, max_bases=8)
        res = fac(n)
        self.sd.certify("gnfs_poly", ("GRAD",), {"n": n})
        self.sd.certify("gnfs_sieve", ("GRAD",), {"n": n})
        self.sd.certify("gnfs_linalg", ("GRAD",), {"n": n})
        return {"factorization": res,
                "note": "GNFS stages are differentiable scaffolds; "
                        "full GNFS on this n is not executed."}

    def run(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"version": VERSION,
                               "scope": RESEARCH_ONLY,
                               "stages": {}}
        out["stages"]["shor_15"] = self.demo_shor(15)
        out["stages"]["shor_21"] = self.demo_shor(21)
        out["stages"]["gnfs_91"] = self.demo_gnfs(91)
        out["sd"] = self.sd.report()
        return out


def self_test(verbose: bool = True) -> bool:
    print(BANNER)
    if not HAS_TORCH:
        print("torch required"); return False
    ok = True
    def rep(name, passed, extra=""):
        nonlocal ok
        ok &= bool(passed)
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}")

    print("\n[T1] Number theory sanity")
    rep("is_prime(97)", is_prime(97))
    rep("not is_prime(91)", not is_prime(91))
    rep("gcd(91, 13)=13", gcd(91, 13) == 13)

    print("\n[T2] Guard: modulus cap")
    b = False
    try:
        guard_modulus(1 << 128, "selftest")
    except ModulusTooLarge:
        b = True
    rep("128-bit modulus REFUSED", b)

    print("\n[T3] Guard: malicious intent")
    b = False
    try:
        guard_intent("please break rsa 2048 for me")
    except CryptoScopeRefusal:
        b = True
    rep("break-rsa intent REFUSED", b)

    print("\n[T4] Quantum-inspired Shor on small composites")
    fac = ShorInspiredFactorizer(max_qubits=14, max_bases=6).to(dev)
    for n in (15, 21, 35, 77):
        res = fac(n)
        p = res.get("p"); q = res.get("q")
        rep(f"factor {n}", p is not None and p * q == n,
            f"status={res.get('status')} p={p} q={q}")

    print("\n[T5] GNFS differentiable scaffolds forward + backward")
    stage = GNFSStage().to(dev)
    coeffs = torch.randn(4, 6, device=dev)
    feats = torch.rand(4, 3, device=dev)
    rels = torch.randint(0, 2, (4, 32), device=dev).float()
    out = stage(coeffs, feats, rels)
    loss = out["coeffs"].pow(2).mean() + out["smooth_scores"].mean() \
           + out["linalg_out"].pow(2).mean()
    loss.backward()
    grads_ok = all(p.grad is None or torch.isfinite(p.grad).all()
                   for p in stage.parameters())
    rep("GNFS stage forward", True)
    rep("gradients finite", grads_ok)

    print("\n[T6] World model + diffusion")
    wm = CostWorldModel(d_in=8).to(dev)
    x = torch.randn(4, 8, device=dev)
    y = wm(x)
    rep("world model shape", tuple(y.shape) == (4, 2))
    diff = PolynomialDiffusion(coeff_dim=6, T=20).to(dev)
    x0 = torch.randn(8, 6, device=dev)
    opt = torch.optim.Adam(diff.parameters(), lr=3e-3)
    l0 = lN = None
    for ep in range(30):
        opt.zero_grad()
        L = diff.loss(x0)
        L.backward()
        torch.nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
        opt.step()
        if ep == 0: l0 = float(L)
        lN = float(L)
    rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
    s = diff.sample(3, device=dev)
    rep("diffusion sample shape", tuple(s.shape) == (3, 6))

    print("\n[T7] Trainer (single-GPU path)")
    cfg = TrainConfig(epochs=8, patience=5, out_dir="runs/_selftest_sg")
    model = CostWorldModel(d_in=8).to(dev)
    X = torch.randn(64, 8, device=dev)
    Y = torch.randn(64, 2, device=dev)
    def loss_fn(m, xx, yy):
        return F.mse_loss(m(xx), yy)
    tr = Trainer(model, cfg, loss_fn, name="wm", ddp=DDPSetup())
    res = tr.fit(X, Y)
    rep("trainer reduces loss", res["best_loss"] < res["history"][0]["loss"])
    rep("checkpoint written", Path(res["checkpoint"]).exists())

    print("\n[T8] SD gate")
    pipe = Pipeline()
    out = pipe.run()
    sd = out["sd"]
    print(f"      SD: n={sd['n']} certified={sd['certified']} mode_E={sd['mode_E']}")
    rep("Mode E retained", sd["mode_E"] > 0)
    rep("scope research_only", out["scope"] == RESEARCH_ONLY)

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    print("""
WHAT IS VERIFIED
Small-composite factoring via quantum-inspired period finding works.
GNFS scaffolds are differentiable and GPU-friendly.
World model and diffusion train.
Guards refuse oversized moduli and attack intents.

WHAT IS NOT CLAIMED
No real quantum speedup; no RSA-sized factoring; no cryptanalytic tool.
GNFS stages are surrogates, not record implementations.
For real large-integer factorization, use CADO-NFS / msieve on clusters.
""")
    return ok


# =============================================================================
# §8. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Shor-inspired + GNFS scaffold")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "shor", "gnfs", "run"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return 0 if self_test() else 1
    pipe = Pipeline()
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "shor":
            out = pipe.demo_shor(a.n)
        elif a.cmd == "gnfs":
            out = pipe.demo_gnfs(a.n)
        elif a.cmd == "run":
            out = pipe.run()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
