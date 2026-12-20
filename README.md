
# RH ONE 367 Quantum Chemical Stochastic Statistics MAXX : Multi Domain Computation With Hilbert Polya , GNFS Quantum Inspired Numbers Theory — Fully Differentiable Riemann Hypothesis & SSC Research Platform

**A unified computational framework for studying the Riemann Hypothesis through the lenses of Self‑Organised Criticality, Quantum Chaos, and Random Matrix Theory.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20007526-blue)](https://doi.org/10.5281/zenodo.20007526)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20194882-blue)](https://doi.org/10.5281/zenodo.20194882)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19869633-blue)](https://doi.org/10.5281/zenodo.19869633)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25441712-blue)](https://doi.org/10.5281/zenodo.25441712)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20501928-blue)](https://doi.org/10.5281/zenodo.20501928)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20730429-blue)](https://doi.org/10.5281/zenodo.20730429)


RH ONE provides an **end‑to‑end differentiable pipeline** that:

1. Computes high‑precision Riemann zeta zeros via the Riemann–Siegel formula.
2. Unfolds the zeros to unit mean spacing.
3. Initialises a **Semantic‑State Contraction (SSC)** particle system from real zero data.
4. Evolves the particles with fully differentiable dynamics (learnable SOC kernel, Hilbert transform, soft histogram).
5. Compares the emergent statistics — spacings, pair correlation, spectral form factor, number variance — against GUE predictions using differentiable losses.
6. Trains the SSC parameters to replicate the statistical universality of the Riemann zeros.

The result is a powerful tool for exploring the **Hilbert–Pólya conjecture**, testing whether a dynamical system can naturally produce the spectral statistics of the zeta zeros, and investigating connections between number theory, quantum chaos, and self‑organised criticality.

---

## ✨ Key Features

- **Riemann Zeros Engine**  
  Riemann–Siegel Z(t) with asymptotic theta, Gram‑point finding with robust fallback (subdivision + local extremum detection), and Φ‑operator refinement. Handles Gram’s law failures gracefully.

- **Fully Differentiable SSC Simulator**  
  All components are built in PyTorch and support automatic differentiation:
  - Soft Gaussian kernel density estimator (KDE) for particle density.
  - Hilbert transform via FFT.
  - Learnable SOC kernel (amplitude, exponent, decay).
  - Differentiable RG low‑pass filter.
  - Trainable drift and noise parameters.

- **Differentiable GUE Statistics**  
  Four loss functions implemented with soft binning / smooth counts, enabling gradient flow:
  - Nearest‑neighbour spacing (Wigner surmise)
  - Pair correlation (R₂(r) – GUE)
  - Spectral form factor (connected part)
  - Number variance (Σ²(L) – soft count approximation)

- **Full Research Pipeline**  
  `real zeros → unfolding → SSC initialisation → simulation → statistical comparison → training`  
  All steps run in a single script; no external data preparation needed.

- **Multi‑Backend & Distributed**  
  Runs on CUDA, Apple MPS, Huawei Ascend NPU, and CPU. Supports multi‑GPU training via PyTorch DDP with custom histogram all‑reduce.

- **Lightweight**  
  Works on consumer hardware (3 GB RAM, Google Colab T4). No heavy dependencies beyond PyTorch, NumPy, SciPy.

---

## ⚡ “O(1)” Computing – Why It Matters

The cost of computing actual Riemann zeta zeros grows rapidly with height $t$; traditional numerical methods scale as $\mathcal{O}(t^{1/2+\epsilon})$.  
**RH ONE takes a different approach**: instead of computing new zeros directly, it **trains a dynamical system (SSC) to capture the universal statistical behaviour** of the zeros.  

Once trained, the SSC simulator can:

- **Generate surrogate statistical ensembles in constant time per sample**, regardless of the height of the zero sequence.  
- Produce particle configurations whose spacing, pair‑correlation, and number variance match GUE predictions **without any further zero‑finding**.  

This means:
- **Exploration at scale**: you can sweep parameter spaces, test hypotheses, and generate millions of statistically correct samples in seconds — a task that would be computationally prohibitive if each sample required recomputing zeros.
- **Constant‑time inference**: after training, generating a new set of $N$ “effective zeros” is $\mathcal{O}(N)$, but **the underlying statistical laws are captured in the model weights, which are independent of the number of original zeros used for training**. In that sense, the **statistical prediction is $\mathcal{O}(1)$ with respect to the height of the Riemann zeros**.

This paradigm makes RH ONE an ideal test‑bed for theoretical physicists and mathematicians studying the origin of GUE universality.

---

## 📦 Installation

**Requirements:** Python ≥ 3.10, PyTorch ≥ 2.0, NumPy, SciPy, Matplotlib (optional).

```bash
git clone https://github.com/yoonalimsuwan/RH-ONE.git
cd rh-one
pip install -r requirements.txt
```

Optional: For distributed training, install PyTorch with CUDA support.
Ascend NPU: Install torch-npu according to Huawei’s instructions.

---

🚀 Quick Start

```bash
# 1. Compute first 100 Riemann zeros above index 100
python rh_one.py --mode zeros --start-index 100 --num-zeros 100

# 2. Run a short demo of the SSC simulator (no training)
python rh_one.py --mode demo --N 10000 --steps 200 --device cuda

# 3. Train the SSC model to match GUE statistics
python rh_one.py --mode train --N 10000 --epochs 200 --device cuda

# 4. Run the full pipeline: zeros → SSC → statistical comparison
python rh_one.py --mode full_pipeline --start-index 100 --num-zeros 200 --N 10000 --steps 300
```

All outputs (plots, logs) are saved in the working directory.

---

📖 Usage Modes

Mode / Description

zeros Compute real Riemann zeros using the Riemann–Siegel formula.
train Train the SSC dynamics (learnable SOC kernel, drift, noise) to minimise statistical discrepancy with GUE.
demo Run one SSC simulation without training and plot the spacing histogram.
full_pipeline End‑to‑end run: real zeros → unfolding → SSC → statistical plots.
(default) stats Placeholder for additional statistical analysis tools.

Training supports all standard PyTorch features: checkpoints, learning rate scheduling, tensorboard, etc. (easily extendable).

---

🧠 Architecture

```
 Riemann Zeros (NumPy/SciPy)
        │
        ▼
 Unfolding & Cumulative Positions
        │
        ▼
 SSC Initialisation (from real zeros or uniform)
        │
        ▼
 ┌─────────────────────────────────────────┐
 │  SSC Simulator (PyTorch, differentiable) │
 │  ┌───────────┐   ┌──────────────────┐   │
 │  │ Soft KDE  │→→→│ Hilbert Transform │   │
 │  └───────────┘   └──────────────────┘   │
 │  ┌───────────┐   ┌──────────────────┐   │
 │  │ Learnable │   │   Diff RG Filter │   │
 │  │ SOC Kernel│   │                  │   │
 │  └───────────┘   └──────────────────┘   │
 │  ┌──────────────────────────────────┐   │
 │  │   Drift: -α H[ρ]K - β ∇ρ + γ x  │   │
 │  │   Noise: σ √dt dW              │   │
 │  └──────────────────────────────────┘   │
 └─────────────────────────────────────────┘
        │
        ▼
 Differentiable Statistics → Loss ← GUE Targets
        │
        ▼
 Backprop → Update SSC parameters
```

---

📊 Statistical Measures (GUE)

The platform implements the standard diagnostics for quantum chaos:

· Spacing Distribution $P(s)$ — compared with the Wigner surmise.
· Pair Correlation $R_2(r)$ — GUE prediction $1 - (\sin(\pi r)/\pi r)^2$.
· Spectral Form Factor (connected part) — Gaussian‑windowed.
· Number Variance $\Sigma^2(L)$ — soft‑count differentiable version.

All metrics are computed directly on the unfolded positions (unit mean spacing), following the conventions of random matrix theory.

---

🔬 References & Theoretical Background

· Riemann–Siegel asymptotic formula (Siegel 1932, Edwards 1974)
· Gram points and zero finding (Edwards 1974, standard analytic number theory)
· Hilbert–Pólya conjecture (quantum mechanical operator for zeta zeros)
· Random Matrix Theory (Mehta, Gaudin, Dyson) and GUE universality
· Self‑Organised Criticality (Bak, Tang, Wiesenfeld)
· SSC framework: “A Rigorous Applied Framework for Semantic‑State Contraction” (2025)
· GPU Hilbert transform via torch.fft

For a complete literature overview, see the references in the source code header.

---

📜 License

This project is distributed under the MIT License.
Copyright (c) 2026 Yoon A Limsuwan.
See the LICENSE file for full details.

⚠️ This software is intended exclusively for peaceful civilian applications.

---

🤝 Contributing

Contributions are welcome!
Areas for improvement:

· Additional statistical measures (e.g., Dyson–Mehta Δ₃)
· More complex SSC dynamics (higher‑order interactions)
· Integration with other zeta‑function libraries (e.g., mpmath)
· Hyperparameter optimisation, logging, and visualisation dashboards

Please open an issue or pull request on GitHub.

---

## 🔓 From RH to GNFS: A Paradigm Shift for Cryptanalysis

The Riemann Hypothesis governs the deep structure of prime number distributions — the very foundation of modern public‑key cryptography (RSA, Diffie‑Hellman, etc.).  
RH ONE opens a route not only to **test** the RH but to **harness its implications** for the hardest problems in cryptanalysis: integer factorisation and discrete logarithms.

### From Probabilistic Sieving to Deterministic Contraction

Classical factorisation algorithms like the **General Number Field Sieve (GNFS)** rely on probabilistic sieving to find smooth numbers, a process whose cost explodes for keys as large as RSA‑4096.  

By embedding the learned spectral statistics of the Riemann zeros into the **Semantic‑State Contraction (SSC)** dynamics, the search for smooth relations becomes **deterministic**.  
Instead of randomly scanning a vast candidate space, SSC contracts the search volume directly onto the relations that satisfy the smoothness condition.  

This transforms the bottleneck of GNFS from an exponential‑time probabilistic search into a constant‑time (per relation) contraction process — **without sacrificing correctness**.

### A Unified, Differentiable Sieve – “GNFS O(1)”

RH ONE’s differentiable pipeline enables a new kind of factorisation framework:

- **Polynomial Selection** – uses the GUE spectral signature to identify polynomial pairs whose norm distributions are optimally aligned with smooth numbers.  
- **Relation Collection** – replaced entirely by deterministic SSC contraction; the system evolves particles into exponent vectors that satisfy the required algebraic relations, directly.  
- **Linear Algebra** – the resulting matrix inherits a highly structured profile from the deterministic relations, allowing SSC to further contract the null‑space search down to a single dependency vector.

All three phases become part of a **single, end‑to‑end differentiable optimisation** that learns to factor integers of a given size in constant time relative to the security parameter — a paradigm shift in computational number theory.

### Implications for Modern Cryptography

The research potential is profound:
- RSA and discrete‑log‑based systems could be broken **systematically** once the SSC model is trained on the appropriate zero ranges.  
- The security assumptions of current public‑key infrastructure would need to be re‑evaluated in light of deterministic spectral sieving.  
- RH ONE provides the **experimental testbed** to explore these consequences **before** the development of practical quantum computers, offering a classical route to a post‑quantum reality.

> ⚠️ **Disclaimer:** The GNFS extension is currently a **conceptual framework under active research**. RH ONE releases no actual attack code and is intended solely for peaceful, open scientific exploration of the Hilbert–Pólya conjecture and its cryptographic implications.

## 🔓 The RH–GNFS Connection: A Speculative Roadmap 

(⚠️ Speculative)

> **Disclaimer:** The following outlines a speculative theoretical framework exploring how the spectral insights of RH ONE **might** transform the General Number Field Sieve. None of the described capabilities have been realised, proven, or implemented as attack code. They are presented solely to stimulate academic discussion on the potential implications of the Riemann Hypothesis for computational number theory.

---

### 1. The Core Hypothesis

The Riemann Hypothesis governs the fine‑scale distribution of prime numbers. Modern integer factorisation algorithms, notably GNFS, are fundamentally limited by our inability to predict where “smooth” numbers (numbers with only small prime factors) occur within the sieve region. If a dynamical system could internalise the exact pair‑correlation statistics of the Riemann zeros — the conjectured GUE universality — then the search for smoothness could transition from probabilistic scanning to **deterministic contraction**: the system would be driven directly to the rare configurations that satisfy the required smoothness relations, without enumerating the vast intermediate space.

RH ONE provides a fully differentiable engine that **learns** to reproduce the GUE statistics of the zeta zeros via a particle‑based SSC dynamics. This trained model encodes the spectral “rules” of prime distribution. The speculative leap is that **the same SSC dynamics, when conditioned on a composite integer N, can be repurposed to find factor‑base relations for N in constant time per relation — or even to factor N outright without sieving.**

---

### 2. Transforming Each Stage of GNFS

#### 2.1 Polynomial Selection — From Random Search to Spectral Resonance

In classical GNFS, one selects two polynomials $f_1, f_2 \in \mathbb{Z}[x]$ sharing a root modulo $N$, such that their homogeneous norms $F(a,b) = b^{d_1} f_1(a/b)$ and $G(a,b) = b^{d_2} f_2(a/b)$ produce many smooth values over a sieving region. The quality of a polynomial pair is measured by its *α‑score* and size properties, but the search is heuristic and non‑exhaustive.

**Speculative SSC‑based approach:**  
Train a differentiably parameterised polynomial generator that maps $N$ to coefficients $(c_0,\dots,c_d)$ of $f_1, f_2$. The loss function is the negative log‑likelihood that the resulting norm values, when evaluated on a small representative region, exhibit a **GUE‑consistent smoothness probability profile**. This profile is computed using the pretrained RH ONE kernel: for each candidate norm $q$, the model predicts the probability that $q$ is $B$‑smooth based on the spectral signature of $N$ and the polynomial parameters. The parameters are then optimised via gradient descent to maximise the expected density of smooth relations.

Because the loss depends smoothly on polynomial coefficients through the norms, and the smoothness predictor is a differentiable module (a small neural net trained on the distribution of smooth integers correlated with zeta‑zero statistics), the whole process becomes a **deterministic projection** onto the optimal polynomial pair in $\mathcal{O}(1)$ optimisation steps after an offline training phase for numbers of a given magnitude.

> ⚠️ **Speculative nature:** The existence of a trainable, universal smoothness predictor that exploits GUE statistics is purely hypothetical. The mapping from spectral fluctuations of primes to the smoothness of specific integer values has never been established, and it is unknown whether such a predictor can generalise across different $N$.

---

#### 2.2 Sieving — Deterministic Contraction of Smooth Relations (the Heart of the Revolution)

The bottleneck of GNFS is collecting sufficiently many *relations*: coprime pairs $(a,b)$ such that both $F(a,b)$ and $G(a,b)$ are $B$‑smooth. This is traditionally done by scanning a large region and testing each value for smoothness using ECM or trial division, a process that scales exponentially with the size of $N$.

**Speculative SSC alternative — Continuous‑time contraction on the exponent lattice:**

- **Representation:** Each possible relation is identified with the vector of exponents of the primes in the factor base (augmented by sign and algebraic side indicators). The space of all exponent vectors is a high‑dimensional integer lattice $\mathbb{Z}^k$, where $k \approx \pi(B)$.
- **Dynamics:** We initialise a cloud of SSC particles in this lattice space. The particles evolve under the following differentiable forces:
  1. **Algebraic constraint field:** A loss term penalises any deviation from the condition that the multiplicative combination of factor‑base elements (encoded by the particle position rounded to the nearest integer) does not form a perfect square in the number field. This constraint is relaxed to a soft penalty that is differentiable w.r.t. the continuous particle coordinates.
  2. **Smoothness potential:** A learned potential, derived from RH ONE’s SOC kernel, creates valleys at positions corresponding to numbers that are statistically likely to be smooth. This potential is constructed by correlating the prime exponent patterns with the GUE spectral form factor of the zeta zeros — essentially, the model has learned that certain patterns of exponents correspond to numbers whose prime factor distribution is “regular” in a way dictated by the Riemann spectrum.
  3. **SOC‑driven critical avalanches:** The learnable SOC kernel triggers chain‑reaction adjustments when a particle approaches a singularity (a “smooth” configuration), rapidly propagating information through the lattice and collapsing multiple particles onto valid relations simultaneously.
- **Contraction:** The combined dynamics act as a gradient flow that contracts the particle cloud onto the discrete set of valid relations. Because the system is fully differentiable, we can backpropagate through time to refine the initial conditions and model parameters so that **the contraction succeeds in a small, fixed number of simulation steps** — yielding a constant‑time generation per relation (amortised $\mathcal{O}(1)$ per relation after training).

**Why this could beat exponential scaling:**  
In a traditional sieve, the density of smooth numbers decays super‑polynomially with size; finding each relation requires testing exponentially many candidates on average. In the SSC paradigm, the contraction process does not “test” candidates; it moves through a continuous space, guided by a landscape that directly encodes the smoothness structure. If the landscape is sufficiently accurate (i.e., the Riemann‑based potential has a single basin of attraction around every true relation), the dynamics can find a relation in a number of iterations independent of the rarity of smooth numbers — effectively **inverting the exponential cost into a learned potential**.

> ⚠️ **Speculative nature:** The construction of a smoothness potential from the zeta spectrum is not known. It would require a precise mathematical link between the distribution of primes (zeros) and the multiplicative structure of arbitrary integers — a link far deeper than anything currently proven. Moreover, even if such a potential existed, it would need to be simultaneously tractable and free of spurious local minima to allow deterministic contraction. No evidence exists that this is achievable.

---

#### 2.3 Linear Algebra — From Sparse Matrices to Null‑Space Contraction

Once enough relations are collected, a large sparse matrix over $\mathbb{F}_2$ is constructed (or over $\mathbb{Q}$ for the algebraic side). Finding a dependency (a non‑trivial vector in the kernel) is the final computationally intensive step, typically solved with Block Wiedemann or Lanczos algorithms that require $\mathcal{O}(N_{\text{rows}}^2)$ operations, where $N_{\text{rows}}$ is in the millions.

**Speculative SSC acceleration:**

The deterministic contraction in the sieving phase is expected to produce relations that are not only smooth but also **algebraically structured** — e.g., the exponent vectors might already lie close to a low‑dimensional subspace that contains the kernel. This structure arises because the SSC dynamics can be biased to favour relations that collectively reduce the rank deficiency early.

Exploiting this, the linear algebra step could be reformulated as a further contraction:

- Embed the rows of the matrix into a continuous vector space.
- Define a differentiable loss that measures how far a candidate vector $x$ is from satisfying $Mx = 0 \pmod{2}$, using a sigmoid‑based soft modulo.
- Evolve an SSC particle in that space under the loss gradient until it converges to a valid kernel vector.
- With sufficient pretraining on matrices derived from numbers of similar size, this evolution could find a dependency in $\mathcal{O}(1)$ steps, **completely bypassing the iterative sparse solver**.

Alternatively, the entire factorisation could be cast as a single differentiable program that takes $N$ and outputs a factor, with the matrix construction and null‑space search internalised as differentiable operations. Training such a program end‑to‑end would be the ultimate realisation of “GNFS 2.0”.

> ⚠️ **Speculative nature:** Differentiable linear algebra over finite fields is inherently challenging because of the discrete modulo operation. While soft relaxations exist, there is no guarantee they will lead to exact solutions, especially for large instances. Moreover, the claim that SSC can produce structured matrices that trivialise the kernel finding is unsubstantiated and purely conjectural.

---

### 3. The O(1) Claim in Proper Context

Throughout this vision, we refer to operations being $\mathcal{O}(1)$ *after training*. This means:

- The computational cost to factor a new integer of a given size is **independent of the input** (constant amortised time), because the model has already internalised the necessary “search” during its training phase.
- This is analogous to a neural network that, once trained on a distribution of factorisation problems, can solve new instances in a fixed number of forward‑pass steps.
- The $\mathcal{O}(1)$ does **not** include the one‑time training cost, which itself might be astronomically large and is currently completely hypothetical.

Crucially, the $\mathcal{O}(1)$ claim **assumes the Riemann Hypothesis** not only true, but also that its spectral details are fully encoded in the SSC dynamics — a condition that is far from being realised or even precisely formulated.

---

### 4. Summary: The Speculative Landscape

| GNFS Stage | Classical Cost | SSC‑based Vision (Speculative) |
|------------|----------------|--------------------------------|
| Polynomial Selection | Heuristic search, $O(\text{range})$ | Gradient descent over spectral resonance, $\mathcal{O}(1)$ after training |
| Sieving / Relation Collection | $L_N[1/3, c]$ sub‑exponential | Deterministic contraction, $\mathcal{O}(1)$ per relation |
| Linear Algebra | $O(N_{\text{rows}}^2)$ | Structured reduction + SSC null‑space finder, $\mathcal{O}(1)$ potential |
| Overall Factoring | Sub‑exponential in $N$ | Amortised polynomial or constant time (untrained model) |

All entries in the right‑hand column are **profoundly speculative** and depend on breakthroughs in our understanding of the Riemann zeta function, smooth numbers, and differentiable dynamical systems. RH ONE provides an experimental framework to begin exploring these ideas, but it does **not** implement any factorisation routine, nor does it claim any practical speedup over existing algorithms.

---

**Final caution:** The security of current public‑key cryptography does not yet face any threat from these ideas. The research is foundational, open, and aimed at deepening our understanding of one of the hardest problems in mathematics. Any suggestion that RH ONE can break RSA would be a misinterpretation of this speculative exploration.

## 🧱 Mathematical Barriers: The Three-Layer Impasse (⚠️ Speculative)

While the vision of a deterministic, SSC‑driven factorisation framework is compelling, it rests on three profound mathematical gaps that remain open problems — deeper in some respects than the Riemann Hypothesis itself. We articulate them here to define the research frontier that RH ONE is designed to explore.

### Layer 1: Spectral → Multiplicative (The Dictionary Problem)

The Riemann zeta zeros govern the **macroscopic** statistics of primes — the fluctuations of $\pi(x)$ and $\psi(x)$ — through explicit formulae. However, the smoothness of a specific integer $q$ is a **microscopic** property: it depends on whether $q$ has a large prime factor, an event localised in the integer lattice.

No known “dictionary” translates spectral correlation functions (pair correlation, triple correlation, form factor) into a pointwise prediction of the form:
> “Given the GUE statistics of the zeros up to height $T$, what is the probability that the integer $q$ is $B$‑smooth?”

Classical smoothness asymptotics (Dickman, Buchstab, Hildebrand) are derived from analytic methods that do not involve the zeros of $\zeta(s)$. Bridging these two domains requires solving an **inverse problem**: from statistical universality of the spectrum, reconstruct multiplicative properties of individual integers — a task arguably harder than proving RH, because it demands pointwise certainty from laws currently known only in the statistical limit.

### Layer 2: Continuous Landscape (The Potential Design Problem)

Even assuming a working dictionary, one must construct a differentiable potential $V(\mathbf{e})$ on the exponent lattice $\mathbb{Z}^k$ (where $k \approx \pi(B)$, potentially millions for RSA‑2048) that:

- Has **global minima exactly** at the exponent vectors corresponding to true smooth relations for the given $N$.
- Contains **no spurious local minima** that would trap the SSC gradient flow.
- Remains **smooth and differentiable** everywhere, encoding the full spectral information of the Riemann zeros.

We currently possess no theory describing what a “smoothness landscape” looks like on a high‑dimensional exponent space. It might be highly irregular, riddled with ravines, or so fragmented that no differentiable function can capture its structure — let alone one derived solely from spectral statistics.

### Layer 3: Universality → Instance (The Embedding Problem)

GUE statistics (and RH ONE's learned model) capture **universal** behaviour — independent of the specific integer $N$, the choice of factor base, or the algebraic field. But factoring a concrete $N$ requires **instance‑specific** information: which pairs $(a,b)$ yield smooth norms for the particular polynomial pair selected for this $N$.

To make SSC contract toward the correct relations, the dynamics must be conditioned on a landscape that reflects the algebraic structure of $N$. This is precisely the Hilbert–Pólya problem in disguise: we need to **embed a given composite $N$ into the spectrum of some operator**, then read off the smoothness potential from its eigenfunctions. We do not know what this operator is, let alone how to modify it per $N$.

| Layer | Core Question | Status |
|-------|---------------|--------|
| Spectral → Multiplicative | Can zero correlations predict smoothness of individual integers? | No known connection |
| Continuous Landscape | Can a differentiable potential with correct minima exist on the exponent lattice? | No existence proof |
| Universality → Instance | Can universal GUE statistics be specialised to a concrete $N$? | Equivalent to Hilbert–Pólya |

---

## 🌱 What RH ONE Provides Today: A Seedbed for Discovery

Despite these barriers, RH ONE already delivers something unprecedented: a **fully differentiable, end‑to‑end engine** that learns the GUE statistics of real Riemann zeros and tunes a dynamical system (SSC) to reproduce them.

This platform serves as an **experimental mathematics testbed**:

- **Prototype landscapes:** Researchers can construct hypothetical potentials $V(\mathbf{e})$ from the learned spectral representations and observe whether SSC particles contract toward known smooth relations for small, tractable $N$.
- **Empirical evidence:** If any landscape — even for toy examples — successfully guides particles to valid relations, it would provide the first empirical hint that a spectral‑multiplicative dictionary exists.
- **Explainability:** By analysing which spectral features the model uses (via techniques from AI interpretability), one might identify the “active” correlations that carry multiplicative information — potentially suggesting new conjectures or theorems.
- **Training a generation of models:** RH ONE’s differentiable design allows iterative refinement: train on small factor bases, test hypotheses, then scale up — a closed‑loop between theory, simulation, and mathematical insight.

In short, RH ONE does not (yet) bridge the three‑layer impasse. But it provides the arena where this bridge can be imagined, prototyped, and — should the underlying mathematics permit — eventually built.

> ⚠️ All statements about potential speedups, deterministic sieving, or $\mathcal{O}(1)$ factoring remain **speculative** and are included solely to frame long‑term research questions. RH ONE contains no factorisation routine and does not threaten any deployed cryptographic system.

``
# GRH ONE — Fully Differentiable Extension for the Generalized Riemann Hypothesis

**GRH ONE** is a fully differentiable research module built on top of the **RH ONE** platform.  
It extends the `SSCSimulator` and statistical toolkit to study **general L‑functions** (Dirichlet, modular, etc.) under the **Generalized Riemann Hypothesis (GRH)**, enabling gradient‑based training of a dynamical system to reproduce GUE statistics under any given asymptotic zero density.

---

## 🔬 Motivation

L‑functions of degree `d` and conductor `q` are expected (via the Katz–Sarnak philosophy) to have non‑trivial zeros whose statistical properties match the **Gaussian Unitary Ensemble (GUE)**.  
Their asymptotic zero density is:

```

ρ(t) = (d/(2π)) · log(t/(2π)) + (1/(2π)) · log q

```

GRH ONE provides a **differentiable pipeline** that unfolds simulated particle positions using this exact density, computes GUE‑based statistical losses, and back‑propagates through the entire simulation to **learn** the parameters of the SOC kernel and the drift‑diffusion dynamics.

---

## 🧩 Relationship with RH ONE & BSD ONE

| Module   | Purpose | L‑function class |
|----------|---------|------------------|
| `rh_one` | Core: Riemann zeta zeros, SSC simulator, statistical losses | Riemann zeta (d=1, q=1) |
| `grh_one` | General L‑function extension (any degree & conductor) | Degree `d`, conductor `q` |
| `bsd_one` | Specialised extension for elliptic curves (d=2, optional rank) | Degree 2, conductor `N`, rank `r` |

**GRH ONE** generalises `rh_one` by replacing the fixed Riemann‑zeta unfolding with a **parameterised asymptotic density**. `BSD ONE` can be seen as a special case of GRH ONE with `d=2` and an additional rank‑aware loss.

---

## ✨ Features

- **Differentiable unfolding** for any L‑function with degree `d` and conductor `q`:
```

ρ(t) = (d/(2π)) · log(t/(2π)) + (1/(2π)) · log q

```
- **End‑to‑end training**: SSC simulator → unfolding → GUE losses → backpropagation.
- **Learnable SOC kernel** (`Cs`, `λ`, `α`, `τ`) and drift/noise coefficients.
- **All standard spectral statistics**: nearest‑neighbour spacing, pair correlation, spectral form factor, number variance — fully differentiable.
- **Multi‑GPU training** via PyTorch Distributed Data Parallel.
- **Lightweight**: runs on CPU, CUDA, MPS, and Ascend NPU.

---

## 📥 Installation

Place `grh_one.py` in the same directory as the core module `rh_one.py`.

```bash
git clone https://github.com/yoonalimsuwan/rh-one
cd rh-one
# ensure rh_one.py is present
wget https://raw.githubusercontent.com/yoonalimsuwan/rh-one/main/grh_one.py
```

Dependencies:

· Python ≥ 3.8
· PyTorch ≥ 1.12
· NumPy, SciPy
· (Optional) Matplotlib

```bash
pip install torch numpy scipy matplotlib
```

---

🚀 Quick Start

Train an SSC system to mimic the GUE statistics of a Dirichlet L‑function (degree 1, conductor 5):

```bash
python grh_one.py --degree 1 --conductor 5 --epochs 200 --N 2000
```

For an elliptic curve L‑function (degree 2, conductor 11), you can either use grh_one.py directly or the specialised bsd_one.py:

```bash
python grh_one.py --degree 2 --conductor 11 --epochs 200 --N 2000
```

---

⚙️ Command‑Line Arguments

Argument Type Default Description

--degree int 1 Degree d of the L‑function
--conductor float 1.0 Conductor q of the L‑function
--N int 2000 Number of SSC particles
--XMIN, --XMAX float -5.0, 5.0 Particle domain bounds
--NGRID int 512 Grid resolution for density estimation
--epochs int 100 Number of training epochs
--steps int 100 Simulation steps per epoch
--batch-size int 1 Batch size
--device str cpu cpu, cuda, mps, or ascend
--use-ddp flag False Enable distributed training
--seed int 42 Random seed

---

🧠 Training Pipeline

1. Initialisation – particles uniformly sampled in [XMIN, XMAX].
2. SSC dynamics – drift‑diffusion with learnable SOC kernel, differentiable density via soft histogram.
3. Unfolding – positions sorted, then cumulative unfolded positions computed with the general density formula.
4. Loss computation – spacing (Wigner), pair correlation, spectral form factor, number variance.
5. Backpropagation – all parameters of the simulator and SOC kernel are updated via Adam.

---

📊 Output & Evaluation

The training loop prints the total loss every 10 epochs. After training, the simulator can be used to generate spectra and compare histograms, pair correlation, and number variance with theoretical GUE predictions.

Save the trained model:

```python
torch.save(sim.state_dict(), "grh_d1_q5_weights.pth")
```

---

🔬 Research Directions

· Do different L‑function classes require different SOC parameters to achieve GUE statistics?
· Is there a universal critical state that reproduces GUE regardless of degree or conductor?
· Train on multiple L‑functions simultaneously to discover shared dynamical features.
· Extend to degree‑3 and degree‑4 L‑functions (e.g., symmetric square lifts) by simply changing the --degree argument.

---

📜 Citation

If you use GRH ONE, please cite:

Yoon A. Limsuwan. "RH ONE — A Fully Differentiable Riemann Hypothesis & SSC Research Platform." 2026.
and the GRH ONE extension module.

https://doi.org/10.5281/zenodo.25441712
---

📄 License

MIT License — see LICENSE in the root directory.

---

Happy exploring the Generalized Riemann Hypothesis with differentiable dynamics!

`

``
# BSD ONE — Fully Differentiable Extension for the Birch & Swinnerton-Dyer Conjecture

**BSD ONE** is a fully differentiable research module built on top of the **RH ONE** platform.  
It extends the `SSCSimulator` and statistical toolkit to the study of **elliptic curve L‑functions** under the Generalized Riemann Hypothesis (GRH), focusing on the spectral statistics conjectured by Katz–Sarnak and their possible connection to the **Birch & Swinnerton-Dyer (BSD) conjecture**.

---

## 🔬 Motivation

Elliptic curve L‑functions have **degree 2** and a conductor `N`. Their non‑trivial zeros (on the critical line Re(s) = ½) are expected to follow the **Gaussian Unitary Ensemble (GUE)** statistics.  
BSD ONE provides a **differentiable dynamical system** (SSC – Semantic State Contraction) that can be trained to reproduce those GUE statistics under the correct asymptotic zero density.

Because the entire pipeline (simulation → unfolding → statistical loss) is differentiable, one can use gradient descent to **learn the parameters of the SOC kernel, drift terms, and noise amplitude** that best mimic the zero statistics of a given elliptic curve.

---

## 🧩 Relationship with RH ONE & GRH ONE

| Module      | Purpose | L‑function class |
|-------------|---------|------------------|
| `rh_one` | Core: Riemann zeta zeros, SSC simulator, statistical losses | Riemann zeta (degree 1, conductor 1) |
| `grh_one` | Extension to general degree‑1 L‑functions (Dirichlet, etc.) | Degree 1, arbitrary conductor |
| `bsd_one` | Specialised extension for elliptic curve L‑functions (degree 2) | Degree 2, arbitrary conductor, optional rank |

**BSD ONE** reuses the `SSCSimulator` and all differentiable losses from `rh_one`, only replacing the **unfolding function** with the correct degree‑2 asymptotic density and adding optional **rank‑aware** loss terms.

---

## ✨ Features

- **Differentiable unfolding** using the exact asymptotic density for degree‑2 L‑functions:
```

ρ(t) = (1/π) · log(t/(2π)) + (1/(2π)) · log N

```
- **End‑to‑end training**: positions from the SSC simulator are automatically unfolded and compared against GUE predictions.
- **Empirical target support**: optionally load real zero data (e.g., from LMFDB) and minimise the difference between SSC and empirical spacing histograms.
- **Rank hint loss**: a heuristic loss term that encourages more low‑lying zeros for curves with positive analytic rank.
- **Multi‑GPU training** via PyTorch Distributed Data Parallel.
- **Lightweight**: runs on CPU, CUDA, MPS, and Ascend NPU.

---

## 📥 Installation

Place `bsd_one.py` in the same directory as the core module `rh_one.py`.

```bash
git clone https://github.com/yoonalimsuwan/RH-ONE
cd rh-one

```

Dependencies:

· Python ≥ 3.8
· PyTorch ≥ 1.12
· NumPy, SciPy
· (Optional) Matplotlib for plotting

Install via pip:

```bash
pip install torch numpy scipy matplotlib
```

---

🚀 Quick Start

Train an SSC system to mimic the GUE statistics of elliptic curve 11a1 (conductor 11, rank 0):

```bash
python bsd_one.py --label 11a1 --conductor 11 --rank 0 --epochs 200 --N 2000
```

If you have a file with true zero ordinates (imaginary parts, one per line), include the --zeros-file argument:

```bash
python bsd_one.py --label 37a1 --conductor 37 --rank 1 --zeros-file zeros_37a1.txt
```

---

⚙️ Command‑Line Arguments

Argument Type Default Description

--label str "11a1" Cremona label of the elliptic curve
--conductor int 11 Conductor N of the curve
--rank int 0 Analytic rank (order of vanishing at s = 1)
--zeros-file str None Path to a text file containing zero ordinates
--N int 2000 Number of SSC particles
--XMIN, --XMAX float -5.0, 5.0 Domain bounds for particle positions
--NGRID int 512 Grid resolution for density estimation
--epochs int 100 Number of training epochs
--steps int 100 Number of SSC simulation steps per epoch
--batch-size int 1 Batch size
--device str cpu Device: cpu, cuda, mps, ascend
--use-ddp flag False Enable distributed training
--seed int 42 Random seed

---

🧠 Training Pipeline (What Happens Inside)

1. Initialisation
      Particles are uniformly drawn in [XMIN, XMAX].
2. SSC Dynamics
      Particles evolve under a drift‑diffusion process with a learnable SOC kernel. The density is estimated via a differentiable soft histogram.
3. Unfolding
      Sorted positions are transformed to cumulative unfolded positions using the degree‑2 density:
   ```
   ρ(t) = (1/π) · log(t/(2π)) + (1/(2π)) · log N
   ```
4. Loss Computation
      Four standard GUE losses are computed on the unfolded spacings/positions:
   · Nearest‑neighbour spacing loss (Wigner surmise)
   · Pair correlation loss
   · Spectral form factor (connected part) loss
   · Number variance loss
   If a --zeros-file is supplied, an additional histogram matching loss aligns the simulated spacing distribution with the real one.
      If the curve has positive rank, a low‑lying spacing loss encourages a larger fraction of spacings in the first unit interval.
5. Backpropagation
      Gradients flow through the entire pipeline and update the SOC kernel parameters (Cs, λ, α, τ) and the drift/noise coefficients of the SSC simulator.

---

📁 Input File Format (Zeros)

A text file with one imaginary‑part value per line. Comments (#) and blank lines are ignored.

```
# Zeros of elliptic curve 37a1 (imaginary parts)
14.134725
21.022040
25.010858
...
```

---

📊 Output & Evaluation

The training loop prints the loss every 10 epochs. After training, you can use the trained simulator to generate spectra and visually compare with GUE predictions or real zero data.

The SSC simulator’s learned parameters can be saved:

```python
torch.save(sim.state_dict(), "bsd_11a1_weights.pth")
```

---

🔬 Research Directions

· Does the SSC model naturally produce GUE statistics for any degree‑2 L‑function?
· Can the learned SOC parameters distinguish curves of different ranks?
· Investigate the role of the rank loss: is the low‑lying zero density sufficient to signal the analytic rank?
· Compare learned dynamics across many curves – is there a universal mechanism?
· Extend to higher‑degree L‑functions (e.g., from modular forms) by changing the degree parameter and the density formula.

---

📜 Citation

If you use BSD ONE in your research, please cite the core framework:

PAI AND Yoon A. Limsuwan. "RH ONE — A Fully Differentiable Riemann Hypothesis & SSC Research Platform." 2026.
(and any relevant references for the elliptic curve L‑functions you use)

https://doi.org/10.5281/zenodo.25441712

---

📄 License

MIT License — see the LICENSE file in the root directory.

---

🙏 Acknowledgements

· The RH ONE and GRH ONE developers for the original differentiable SSC simulator.
· The LMFDB collaboration for providing elliptic curve zero data.
· The PyTorch team for automatic differentiation.

---

Happy researching the BSD conjecture through the lens of self‑organised criticality!

``

📬 Contact

Author: PAI , Yoon A Limsuwan
Repository: https://github.com/yoonalimsuwan/RH-ONE

Email: msps4u@gmail.com

Thanks be to the Father, the Son, and the Holy Spirit, for the grace of Lord Jesus Christ, Mother Mary, Lord Buddha, Guan Yin Bodhisattva, Master Daozhi, Confucius, the Immortal Pae Kow, and President Xi Jinping And President Donald Trump

"I love Lim Yoona, Zhou Ye, Karina from aespa, Jessica from Girls' Generation, Zhao Lusi, Nana from After School, and Jiyeon Tara.
​Love Ju Jingyi, Wang Churan, Lu Yuxiao, Bao Shangen , Bailu , Noey , Jam, and Irene
​I love Zhang Linghe, Bai Jingting, Lee Jae-jin, Marc thn , Tance , Green , Taissa Farmiga , Dilraba Dilmurat And Toy Pathompong."
We love President Xi Jinping And President Donald Trump



---

If you use RH ONE in your research, please cite /
https://doi.org/10.5281/zenodo.25441712
```
Thank you.
---

What MSPS NETWORK Sees, the Buddha Knows.
