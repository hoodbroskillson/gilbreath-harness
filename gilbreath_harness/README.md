# Gilbreath's Conjecture 4-Track Verification & Research Harness

A modular, multi-track computational and formal verification harness for **Gilbreath's Conjecture** (Proth 1878; Gilbreath 1958), grounded in Odlyzko's $\{0, 2\}$-barrier reduction (1993) and the Chase–Hunter–Tao deterministic inverse theorem & Cramér random model (`arXiv:2607.08712`, July 2026).

See [`docs/research/gilbreath-conjecture.md`](../docs/research/gilbreath-conjecture.md) for mathematical background and primary references.

---

## 4-Track Architecture

| Track | Directory | Focus | Key Artifacts |
| :--- | :--- | :--- | :--- |
| **Track 1: Adversarial & Lyapunov** | `gilbreath_harness/adversarial/` | Z3/SAT synthesis of Gilbreath counterexamples and $\{0, d\}$-delay gadgets under Cramér-type gap bounds; Lyapunov potential-functional certifier; SHA-256 obstruction ledger. | `oracle.py`, `lyapunov.py`, `ledger.py` |
| **Track 2: Continuous & Cramér** | `gilbreath_harness/continuous/` | Rigorous outward-rounded interval arithmetic for the continuous limiting model & Gilbreath expectation sequence; seeded Cramér random-model simulator and finite-sample tail bounds. | `interval_model.py`, `cramer_model.py`, `report.py` |
| **Track 3: Formal & Streaming Verifier** | `gilbreath_harness/lean/`, `gilbreath_harness/rust_verifier/` | Zero-`sorry` Lean 4 proof of Odlyzko's $\{0, 2\}$-barrier lemma and finite certificates; fast streaming prime-difference verifier. | `OdlyzkoBarrier.lean`, `cert_exporter.py`, `rust_verifier/` |
| **Track 4: HL1 Bridge & CLI** | `gilbreath_harness/hl1_bridge/`, `gilbreath_harness/cli.py` | Fast segmented-sieve prime obstruction scanner (Odlyzko collapse depth $K(x)$, zero runs, shallow $\{0, d\}$-blocks at depths $1 \dots 10$) and HL1 admissible $k$-tuple $\to$ Gilbreath obstruction bridge. | `obstruction_scanner.py`, `ktuple_bridge.py`, `cli.py` |

An independent zero-shared-code audit script lives at `gilbreath_harness/scripts/cold_start_referee.py`.

---

## Quickstart & Reproduction Commands

All Python commands run via the workspace `uv` environment from the repository root:

### 1. Prime-Difference Obstruction Scan (Track 4)

Scan all primes up to $x = 10^6$ (or $2 \times 10^6$) for Odlyzko $\{0, 2\}$-collapse depth $K(x)$ vs. $\max g_n$, longest zero runs, and longest shallow $\{0, d\}$-blocks ($d \ge 4$) at depths $k = 1 \dots 10$:

```powershell
uv run python -m gilbreath_harness.cli scan-primes --limit 1000000
uv run python -m gilbreath_harness.cli scan-primes --limit 2000000 --json
```

### 2. HL1 Admissible $k$-Tuple $\to$ Gilbreath Bridge (Track 4)

Check admissibility of an arbitrary $k$-tuple (with optional prime realization search):

```powershell
uv run python -m gilbreath_harness.cli check-ktuple --offsets 0,2,6,8 --find-primes
uv run python -m gilbreath_harness.cli check-ktuple --offsets 0,2,4
```

Test or synthesize HL1-admissible $k$-tuple witnesses for Chase–Hunter–Tao obstructions at depths $k \in \{1, 2, 3\}$:

```powershell
# Depth 1 {0, 4}-block of length 3 (AP of 4 primes, step 4 -> blocked by p = 3)
uv run python -m gilbreath_harness.cli check-ktuple --depth 1 --kind 0d_block --length 3 --step 4

# Depth 2 {0, 4}-block of length 6 (always HL1-admissible via CRT alternating gaps)
uv run python -m gilbreath_harness.cli check-ktuple --depth 2 --kind 0d_block --length 6 --step 4

# Depth 3 {0, 6}-block of length 6 (always HL1-admissible via period-6 gap pattern)
uv run python -m gilbreath_harness.cli check-ktuple --depth 3 --kind 0d_block --length 6 --step 6
```

### 3. Track 1–3 CLI Hooks

```powershell
uv run python -m gilbreath_harness.cli adversarial
uv run python -m gilbreath_harness.cli continuous
uv run python -m gilbreath_harness.cli verify
```

### 4. Running the Test Suites

```powershell
# Track 4 (HL1 bridge + obstruction scanner + CLI)
uv run pytest gilbreath_harness/tests/test_hl1_bridge.py -v

# All Gilbreath harness tests
uv run pytest gilbreath_harness/tests -v
```
