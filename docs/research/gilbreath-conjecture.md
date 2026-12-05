# Gilbreath's Conjecture: Computational Verification, Independent & Formal Verification, and Proof Status

*Last updated: December 2026*

## Executive Summary

**Gilbreath's Conjecture** (historically the **Proth–Gilbreath Conjecture**) remains **strictly open** as of late 2026. No accepted proof exists for the actual sequence of prime numbers, nor is the conjecture known to follow from standard major conjectures such as the Riemann Hypothesis or Cramér's conjecture alone.

Key findings from primary sources:

1. **Origins**: First stated with a **flawed proof** by François Proth (1878) and independently rediscovered by Norman L. Gilbreath (1958).
2. **Computational Record (2025–2026)**:
   - The long-standing peer-reviewed benchmark was **Andrew M. Odlyzko (1993)** (*Math. Comp.*), verifying all primes up to $10^{13}$ ($\pi(10^{13}) = 346,065,536,839$).
   - In **October 2025**, **Simon Plouffe** (`arXiv:2510.06688`, unrefereed preprint) extended verification to $10^{14}$ ($\pi(10^{14}) = 3,204,941,750,802$). This $10^{14}$ milestone was **independently replicated** using separate code by **Jean-François Colonna** (CMAP, École Polytechnique).
   - In **early 2026**, **Jean-François Colonna** announced an extension on the CMAP/LACTAMME project website up to **$1.5 \times 10^{15}$** (with some LACTAMME pages referencing further runs up to $6.150 \times 10^{15}$). **Status**: self-reported / not yet peer-reviewed or independently replicated beyond $10^{14}$.
   - *Clarification*: Tomás Oliveira e Silva is renowned for Goldbach ($4 \times 10^{18}$) and Collatz ($\approx 5.76 \times 10^{18}$) verifications, not Gilbreath's conjecture.
3. **Formal Verification**: Formally stated as an open challenge in Lean 4 in Google DeepMind's `formal-conjectures` repository (`FormalConjectures/Wikipedia/Gilbreath.lean`, 2025). No formal proof or formally verified large-scale finite verification certificate exists in Lean 4, Coq, or Isabelle/HOL.
4. **Theoretical Progress (2023–2026)**:
   - **Zachary Chase (2023)** (*Math. Ann.*, `arXiv:2005.00530`) proved a peer-reviewed random analogue of Gilbreath's conjecture.
   - **Zachary Chase, Zach Hunter, and Terence Tao (July 2026)** (`arXiv:2607.08712`, preprint) proved the analogue for a **Cramér random model** (independent geometric gaps of logarithmic scale) and established a **deterministic inverse theorem** isolating the exact structural obstructions (long blocks of zeroes or long shallow $\{0, d\}$-valued blocks for $d \ge 2$) that prevent Cramér-type gap bounds alone from implying Gilbreath's conjecture.

---

## 1. Exact Statement and Historical Origins

### 1.1 Mathematical Formulation

Let $p_1 = 2, p_2 = 3, p_3 = 5, p_4 = 7, \dots$ denote the sequence of prime numbers. Define the iterated absolute difference array (the **Gilbreath triangle** or **Gilbreath array**, OEIS [A036262](https://oeis.org/A036262) / [A036261](https://oeis.org/A036261)) recursively by:

$$d_0(n) = p_n \quad (n \ge 1)$$

$$d_{k+1}(n) = \left| d_k(n+1) - d_k(n) \right| \quad (k \ge 0,\; n \ge 1).$$

The first several rows are:

```text
k = 0:  2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, ...
k = 1:  1, 2, 2, 4,  2,  4,  2,  4,  6,  2, ...
k = 2:  1, 0, 2, 2,  2,  2,  2,  2,  4, ...
k = 3:  1, 2, 0, 0,  0,  0,  0,  2, ...
k = 4:  1, 2, 0, 0,  0,  0,  2, ...
k = 5:  1, 2, 0, 0,  0,  2, ...
```

**Conjecture (Proth 1878; Gilbreath 1958):** For every integer $k \ge 1$,

$$d_k(1) = 1.$$

*(Equivalently, using 0-based indexing $d^0(n) = p_n$ with $p_0 = 2$ as in the Lean 4 formalization, $d^k(0) = 1$ for all $k \ge 1$.)*

### 1.2 François Proth (1878) and His Flawed Proof

Eighty years before Gilbreath, the self-taught French mathematician **François Proth** published the property in:

- F. Proth, *"Sur la série des nombres premiers"*, *Nouvelle Correspondance Mathématique*, Vol. 4 (1878), pp. 236–240.

Proth did not merely conjecture the result—he included an **attempted proof**. However, his proof was subsequently recognized to be **flawed/invalid**, leaving the statement unproven. Because of Proth's priority, many French and contemporary sources (including Plouffe and Colonna) refer to it as the **Proth–Gilbreath conjecture**.

### 1.3 Norman L. Gilbreath (1958)

In 1958, **Norman L. Gilbreath** (then a student/mathematician at UCLA) independently rediscovered the pattern while writing out prime differences on a napkin while waiting for a friend. The conjecture was brought to wide mathematical attention through:

- R. B. Killgrove and K. E. Ralston (1959), who performed the first computer verification at UCLA.
- Martin Gardner's *Mathematical Games* column in *Scientific American* (1980).
- Richard K. Guy, *Unsolved Problems in Number Theory*, Problem **A10** (*Gilbreath's Conjecture*).

---

## 2. Computational Verification and "Verification of Verification"

### 2.1 Chronology of Verification Milestones

| Year | Researcher(s) | Upper Bound ($x$) | Primes / Rows Verified ($\pi(x)$) | Max Row Depth ($K$) | Publication / Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1959** | R. B. Killgrove & K. E. Ralston | $p_{63419} = 792,721$ | $63,419$ | — | **Peer-reviewed** (*MTAC* 13, pp. 121–122); run on UCLA SWAC. |
| **1993** | Andrew M. Odlyzko | $10^{13}$ | $346,065,536,839$ | $635$ | **Peer-reviewed** (*Math. Comp.* 61, pp. 373–380). Long-standing gold standard. |
| **2025** | Simon Plouffe | $10^{14}$ | $3,204,941,750,802$ | — | **Preprint** (`arXiv:2510.06688`, Oct 2025); **independently replicated** at $10^{14}$ by J.-F. Colonna. |
| **2026** | Jean-François Colonna | $1.5 \times 10^{15}$ *(see note)* | $\approx 4.4 \times 10^{13}$ | — | **Self-reported** (CMAP / École Polytechnique LACTAMME webpage, early 2026). **Not yet peer-reviewed or independently replicated** beyond $10^{14}$. |

> **Note on Colonna's upper bound:** Primary LACTAMME/CMAP École Polytechnique pages and MathWorld citations report **$1.5 \times 10^{15}$** as Colonna's announced 2026 milestone; one LACTAMME page also references extended computation/visualization data up to **$6.150 \times 10^{15}$**. Neither figure beyond $10^{14}$ has yet appeared in a peer-reviewed journal or received independent third-party replication.

> **Note on Tomás Oliveira e Silva:** Although frequently associated with world-record number-theoretic verifications (Goldbach's conjecture to $4 \times 10^{18}$; Collatz conjecture to $\approx 5.76 \times 10^{18}$), Oliveira e Silva has **not** published a record verification for Gilbreath's conjecture.

### 2.2 Odlyzko's Algorithm: The 0–2 Barrier Reduction

A naive computation of the first $N$ rows of the Gilbreath triangle requires $O(N^2)$ arithmetic operations and $O(N)$ memory—completely infeasible for $N = \pi(10^{13}) \approx 3.46 \times 10^{11}$.

Odlyzko (1993) exploited an elementary algebraic invariant to reduce the problem from $O(N^2)$ to $O(K \cdot N)$ time and $O(K)$ memory for a tiny constant $K \ll N$:

1. **Parity Invariant**: Since $p_1 = 2$ is even and $p_n$ is odd for all $n \ge 2$, row $k = 1$ starts with an odd integer ($d_1(1) = 1$) followed solely by even integers ($d_1(n) \in 2\mathbb{Z}_{\ge 0}$ for $n \ge 2$). By induction, every row $k \ge 1$ has $d_k(1)$ odd and $d_k(n)$ even for all $n \ge 2$.
2. **The $\{0, 2\}$ Barrier Lemma ($m$-Step Reduction)**: Suppose some row $K \ge 1$ satisfies:
   - $d_K(1) = 1$, and
   - $d_K(n) \in \{0, 2\}$ for all $2 \le n \le m + 1$.

   Then in row $K + 1$:
   - $d_{K+1}(1) = |d_K(2) - 1| = 1$ (since $d_K(2) \in \{0, 2\}$), and
   - $d_{K+1}(n) = |d_K(n+1) - d_K(n)| \in \{0, 2\}$ for all $2 \le n \le m$ (since $\{0, 2\}$ is closed under $|a - b|$).

   By induction, **all $m$ subsequent rows $K+1, K+2, \dots, K+m$ are mathematically guaranteed to begin with $1$**.
3. **Streaming Verification**: To verify $d_k(1) = 1$ for all $1 \le k < N$, it suffices to choose a modest depth $K$ and verify:
   - $d_j(1) = 1$ for $1 \le j \le K$, and
   - $d_K(n) \in \{0, 2\}$ for $2 \le n \le N - K$.

   Because each entry $d_K(n)$ depends only on a sliding window of $K + 1$ consecutive primes $p_n, \dots, p_{n+K}$, the computation streams linearly over a segmented prime sieve in $O(K \cdot N)$ time and $O(K)$ working memory.
4. **Odlyzko's Result**: For all primes up to $10^{13}$ ($N = 346,065,536,839$), Odlyzko found that **$K = 635$** suffices: row 635 begins with $1$ followed solely by $0$s and $2$s across the entire range up to $10^{13}$.

### 2.3 Verification of Verification (Correctness Assurance)

Because streaming computations over $10^{12}$–$10^{13}$ primes are vulnerable to silent hardware bit-flips, sieve bugs, or off-by-one boundary errors, verification correctness relies on three layers:

1. **Prime Sieve Cross-Checks**: Comparing the exact count of sieved primes in each segment against independently established values of $\pi(x)$ (e.g., $\pi(10^{13}) = 346,065,536,839$, $\pi(10^{14}) = 3,204,941,750,802$).
2. **Internal Invariant & Prefix Checks**: Checking parity invariants ($d_k(n) \equiv 0 \pmod 2$ for $n \ge 2$) and verifying that small-range outputs match exact full-triangle calculations and OEIS reference sequences (such as [A000232](https://oeis.org/A000232), positions of terms exceeding 2).
3. **Independent Replication**: The strongest empirical safeguard is independent implementation on separate hardware.
   - Up to **$10^{13}$**: Odlyzko (1993) was peer-reviewed in *Math. Comp.* and subsequently subsumed by both Plouffe (2025) and Colonna (2025–2026).
   - Up to **$10^{14}$**: Independently verified by **Simon Plouffe** (`arXiv:2510.06688`) and **Jean-François Colonna** (CMAP, École Polytechnique) using separate programs and methods.
   - Above **$10^{14}$** (Colonna's $1.5 \times 10^{15}$): **Not yet independently replicated** and not yet published in a peer-reviewed venue.

### 2.4 Formalization in Proof Assistants (Lean 4, Coq, Isabelle/HOL)

- **Lean 4 (`google-deepmind/formal-conjectures`)**: Gilbreath's conjecture is formally stated in Lean 4 + Mathlib in `FormalConjectures/Wikipedia/Gilbreath.lean` (2025):

  ```lean
  noncomputable def d : ℕ → (ℕ → ℕ)
    | 0 => fun n ↦ n.nth Nat.Prime
    | k + 1 => fun n ↦ Int.natAbs (d k (n + 1) - d k n)

  @[category research open, AMS 11]
  theorem gilbreath_conjecture (k : ℕ+) : d k 0 = 1 := by
    sorry
  ```

- **Coq / Isabelle/HOL / Verified Finite Certificates**: As of December 2026, there is **no formalized proof** in any proof assistant, nor any formally verified finite-verification certificate (e.g., a machine-checked prime sieve + $\{0, 2\}$ barrier certificate) in Lean 4, Coq, or the Isabelle Archive of Formal Proofs (AFP) matching Odlyzko's or Plouffe's computational bounds.

---

## 3. Attempted Proofs, Partial Results, Generalizations, and Heuristics

### 3.1 Odlyzko's Heuristic and the Random 0–2 Model (1993)

In his 1993 *Mathematics of Computation* paper, Odlyzko went beyond computation to analyze *why* the conjecture appears to hold so robustly:

- He modeled the rows after large gaps as pseudorandom sequences of $0$s and $2$s and examined how isolated large prime gaps (which enter row 1 as even numbers $2g \gg 2$) decay under iterated absolute differencing.
- Under the heuristic assumption that the surrounding entries behave like independent random $0$s and $2$s, a large entry decays roughly linearly with row depth, so the row depth $K(x)$ required to extinguish all entries $> 2$ up to $x$ grows very slowly (roughly on the order of the maximum prime gap $\sim (\log x)^2$).
- This heuristic makes a counterexample astronomically unlikely, while simultaneously highlighting that proving the conjecture requires ruling out rare, correlated "non-decaying" patterns in prime gaps.

### 3.2 Generalized Gilbreath Conjecture (Hallard Croft)

**Hallard Croft** (popularized by Martin Gardner in *Scientific American*, 1980) proposed that Gilbreath's property has little to do with primality per se: it should hold for any strictly increasing sequence starting with $2$ followed by odd integers whose consecutive gaps do not grow too rapidly and are sufficiently "well-behaved."

However, as later deterministic analyses confirmed, **gap-size bounds alone are insufficient**: one can construct deterministic sequences with small gaps that violate the Gilbreath property by embedding periodic or structured blocks.

### 3.3 Random Analogues and Deterministic Inverse Theory (2020–2026)

#### Zachary Chase (2023, Peer-Reviewed)

- **Citation**: Zachary Chase, *"A random analogue of Gilbreath's conjecture"*, `arXiv:2005.00530` (2020; revised through 2022), published in ***Mathematische Annalen***, Vol. 388, pp. 2611–2625 (2023).
- **Result**: Provided the first rigorous proof of a probabilistic analogue of Gilbreath's conjecture, showing that if the initial sequence is generated by an appropriate random model with controlled gaps and pseudorandomness, the iterated absolute difference triangle collapses to a left diagonal of $1$s with high probability / almost surely.

#### Zachary Chase, Zach Hunter, and Terence Tao (July 2026, Preprint)

- **Citation**: Zachary Chase, Zach Hunter, and Terence Tao, *"Gilbreath's conjecture: a Cramér random model and a deterministic analysis"*, `arXiv:2607.08712 [math.CO]` (July 2026); accompanied by expository posts on Terence Tao's blog *What's new* (July 2026, including *"Visualizing the Gilbreath expectation sequence"*).
- **Status**: High-trust research preprint on arXiv (not yet journal-published as of December 2026).
- **Main Contributions**:
  1. **Cramér Random Model**: Proves that the analogue of Gilbreath's conjecture holds almost surely when normalized prime gaps are replaced by independent random variables with geometric distributions of logarithmic scale (a faithful Cramér-type random model of the primes).
  2. **Continuous Probabilistic Model**: Initiates analysis of a continuous limiting model ("Gilbreath expectation sequence") governing the decay of the array.
  3. **Deterministic Inverse Theorem**: Assuming a Cramér-type upper bound on initial gaps, establishes a deterministic structural inverse theorem that isolates the **exact obstructions** that could prevent the Gilbreath array from collapsing to $\{0, 2\}$ and violating $d_k(1) = 1$:
     - **Long blocks of zeroes**, or
     - **Very long, shallow $\{0, d\}$-valued blocks** for some integer $d \ge 2$ (which are dangerous because $\{0, d\}$ is closed under $|x - y|$ and propagates downward without amplitude decay).

### 3.4 Conditional Results: Why Cramér's Conjecture Alone Does Not Imply Gilbreath's Conjecture

A frequent question in number theory is whether strong prime-gap bounds—such as **Cramér's conjecture**, $p_{n+1} - p_n = O((\log p_n)^2)$—imply Gilbreath's conjecture.

**Current answer: No—Cramér's conjecture alone is not known to imply Gilbreath's conjecture.**

- **Why**: Cramér's conjecture bounds only the *maximum amplitude* of individual gaps $d_1(n) = p_{n+1} - p_n$. It imposes no control over *multi-term correlations* between consecutive gaps.
- As formalized by Chase, Hunter, and Tao (`arXiv:2607.08712`, 2026), even under a Cramér-type bound on the initial row, deterministic sequences can avoid collapsing to $\{0, 2\}$ if they generate long blocks of $0$s or long shallow $\{0, d\}$-valued blocks ($d \ge 2$) at intermediate depths.
- Ruling out such configurations for the actual primes requires deep control over higher-order prime-gap correlations (akin to quantitative Hardy–Littlewood prime $k$-tuples conjectures or pseudorandomness of prime gaps at multiple scales), far beyond current analytic number theory.

### 3.5 Notable Flawed, Unrefereed, and Unverified Proof Claims

| Year | Author(s) | Work / Identifier | Status & Assessment |
| :--- | :--- | :--- | :--- |
| **1878** | François Proth | *"Sur la série des nombres premiers"*, *Nouv. Corresp. Math.* 4, pp. 236–240 | **Flawed / Refuted**. Contains the first statement of the conjecture along with an invalid proof attempt. |
| **2021** | Theophilus Agama | *"On the Gap sequence and the Gilbreath conjecture"*, `arXiv:2104.05258` | **Unrefereed preprint**. Proposes a gap-sequence / trace formalism; not peer-reviewed or accepted as a proof by the mathematical community. |
| **2026** | Vincent Granville | *"Piercing Gilbreath's Conjecture: From Deep Number Theory Insights to Fintech and Cybersecurity"*, `arXiv:2607.04166 [cs.CR]` | **Unrefereed preprint** (July 2026). Explores sieving/"reverse sieving", cellular automata, and applied heuristics; not a peer-reviewed proof. |

---

## 4. Consensus Status

As of December 2026, **Gilbreath's Conjecture is strictly open**:

- **Empirically**: Verified without exception up to $10^{14}$ with independent replication (Plouffe 2025; Colonna 2025–2026), and self-reported up to $1.5 \times 10^{15}$ (Colonna 2026).
- **Probabilistically**: Strongly supported—now rigorously proved in realistic Cramér-type random models (Chase 2023; Chase–Hunter–Tao 2026).
- **Deterministically**: Completely open for the actual primes, with the Chase–Hunter–Tao (2026) inverse theorem clarifying that resolving it requires ruling out long zero blocks and shallow $\{0, d\}$-valued blocks in the prime difference triangle.

---

## 5. Primary Sources and References

1. **Proth, F. (1878).** *"Sur la série des nombres premiers."* *Nouvelle Correspondance Mathématique*, Vol. 4, pp. 236–240.
2. **Killgrove, R. B., & Ralston, K. E. (1959).** *"On a Conjecture Concerning the Primes."* *Mathematical Tables and Other Aids to Computation* (MTAC), Vol. 13, No. 66 (April 1959), pp. 121–122.
3. **Odlyzko, A. M. (1993).** *"Iterated absolute values of differences of consecutive primes."* *Mathematics of Computation*, Vol. 61, No. 203 (July 1993), pp. 373–380. DOI: [10.1090/S0025-5718-1993-1182247-7](https://doi.org/10.1090/S0025-5718-1993-1182247-7) (MR93k:11119).
4. **Guy, R. K. (2004).** *Unsolved Problems in Number Theory* (3rd ed.), Springer, Section A10 (*Gilbreath's Conjecture*).
5. **OEIS Foundation.** Sequences [A036262](https://oeis.org/A036262) (Gilbreath's array), [A036261](https://oeis.org/A036261) (iterated absolute differences of primes), and [A000232](https://oeis.org/A000232).
6. **Chase, Z. (2023).** *"A random analogue of Gilbreath's conjecture."* *Mathematische Annalen*, Vol. 388, pp. 2611–2625. Preprint: [arXiv:2005.00530](https://arxiv.org/abs/2005.00530).
7. **Formal Conjectures Authors (Google DeepMind) (2025).** `FormalConjectures/Wikipedia/Gilbreath.lean`, Lean 4 formalization of Gilbreath's conjecture in the *Formal Conjectures* repository.
8. **Plouffe, S. (2025).** *"Verification of Gilbraith's conjecture up to $10^{14}$"* (also *"Verification of the Proth-Gilbraith conjecture up to $\pi(10^{14})$ and methods for anticipating and minimizing verification results"*). Preprint: [arXiv:2510.06688](https://arxiv.org/abs/2510.06688) [math.NT], October 2025. *(Unrefereed; independently replicated at $10^{14}$ by J.-F. Colonna.)*
9. **Colonna, J.-F. (2025–2026).** *Proth–Gilbreath Conjecture* computational verification and visualization pages, LACTAMME / Centre de Mathématiques Appliquées (CMAP), École Polytechnique (in collaboration with J.-P. Delahaye). *(Independent replication at $10^{14}$; self-reported extension to $1.5 \times 10^{15}$ in early 2026.)*
10. **Chase, Z., Hunter, Z., & Tao, T. (2026).** *"Gilbreath's conjecture: a Cramér random model and a deterministic analysis."* Preprint: [arXiv:2607.08712](https://arxiv.org/abs/2607.08712) [math.CO], July 2026; see also T. Tao, *What's new* blog (July 2026), *"Visualizing the Gilbreath expectation sequence"*.
11. **Agama, T. (2021).** *"On the Gap sequence and the Gilbreath conjecture."* Preprint: [arXiv:2104.05258](https://arxiv.org/abs/2104.05258). *(Unrefereed.)*
12. **Granville, V. (2026).** *"Piercing Gilbreath's Conjecture: From Deep Number Theory Insights to Fintech and Cybersecurity."* Preprint: [arXiv:2607.04166](https://arxiv.org/abs/2607.04166) [cs.CR], July 2026. *(Unrefereed.)*
