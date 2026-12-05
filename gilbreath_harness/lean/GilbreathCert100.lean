/-
  Auto-generated Core Lean 4 Gilbreath Finite Verification Certificate (N = 100)
  Primes: p_0 = 2 .. p_99 = 541
  Odlyzko {0, 2} Barrier Depth: K = 11, Barrier Length: m = 88
  Certified Rows: 1 <= k <= 99 (= N - 1)
  Zero Mathlib dependencies, zero `sorry`.
-/

/-
  OdlyzkoBarrier.lean
  Zero-Mathlib Core Lean 4 formalization of:
    (a) The Gilbreath iterated absolute difference function `d : Nat -> (Nat -> Nat)`
        matching Google DeepMind's `FormalConjectures/Wikipedia/Gilbreath.lean` convention;
    (b) The Parity Invariant for sequences starting with an even number followed by odd numbers;
    (c) Odlyzko's {0, 2} Barrier Lemma (1993, Math. Comp. 61, pp. 373-380);
    (d) A sound, computable O(K * N) finite certificate checker `verifyOdlyzkoCert`
        for verifying finite prefixes of Gilbreath's conjecture via `decide` / `native_decide`.

  Requires only Core Lean 4 (`Init`), zero Mathlib dependencies, zero `sorry`.
-/

namespace Gilbreath

/-- Absolute difference on `Nat`, matching `Int.natAbs ((a : Int) - (b : Int))`. -/
def absDiff (a b : Nat) : Nat :=
  if a ≥ b then a - b else b - a

theorem absDiff_eq_intNatAbs (a b : Nat) :
    absDiff a b = Int.natAbs ((a : Int) - (b : Int)) := by
  unfold absDiff
  split <;> omega

/-- (a) The Gilbreath iterated absolute difference function `d seq : Nat → (Nat → Nat)`.
    Matches DeepMind's `FormalConjectures/Wikipedia/Gilbreath.lean` 0-based convention:
    `d seq 0 n = seq n` and `d seq (k + 1) n = |d seq k (n + 1) - d seq k n|`. -/
def d (seq : Nat → Nat) : Nat → (Nat → Nat)
  | 0 => seq
  | k + 1 => fun n => absDiff (d seq k (n + 1)) (d seq k n)

theorem d_zero (seq : Nat → Nat) (n : Nat) : d seq 0 n = seq n := rfl

theorem d_succ (seq : Nat → Nat) (k n : Nat) :
    d seq (k + 1) n = absDiff (d seq k (n + 1)) (d seq k n) := rfl

theorem d_succ_intNatAbs (seq : Nat → Nat) (k n : Nat) :
    d seq (k + 1) n = Int.natAbs ((d seq k (n + 1) : Int) - (d seq k n : Int)) := by
  rw [d_succ, absDiff_eq_intNatAbs]

/-! ### (b) Parity Invariant -/

theorem absDiff_mod_two_odd_even (a b : Nat) (ha : a % 2 = 1) (hb : b % 2 = 0) :
    absDiff a b % 2 = 1 := by
  unfold absDiff
  split <;> omega

theorem absDiff_mod_two_even_odd (a b : Nat) (ha : a % 2 = 0) (hb : b % 2 = 1) :
    absDiff a b % 2 = 1 := by
  unfold absDiff
  split <;> omega

theorem absDiff_mod_two_same (a b : Nat) (h : a % 2 = b % 2) :
    absDiff a b % 2 = 0 := by
  unfold absDiff
  split <;> omega

theorem parity_invariant_succ (seq : Nat → Nat)
    (h0 : d seq 0 0 % 2 = 0)
    (hodd : ∀ n, d seq 0 (n + 1) % 2 = 1) :
    ∀ m, d seq (m + 1) 0 % 2 = 1 ∧ ∀ n, d seq (m + 1) (n + 1) % 2 = 0 := by
  intro m
  induction m with
  | zero =>
    constructor
    · rw [d_succ]
      exact absDiff_mod_two_odd_even _ _ (hodd 0) h0
    · intro n
      rw [d_succ]
      exact absDiff_mod_two_same _ _ (by rw [hodd (n + 1), hodd n])
  | succ m ih =>
    constructor
    · rw [d_succ]
      exact absDiff_mod_two_even_odd _ _ (ih.2 0) ih.1
    · intro n
      rw [d_succ]
      exact absDiff_mod_two_same _ _ (by rw [ih.2 (n + 1), ih.2 n])

/-- **Parity Invariant**:
    If `d seq 0 0` is even (e.g., `p_0 = 2`) and `d seq 0 (n + 1)` is odd for all `n`,
    then for every `k ≥ 1`, `d seq k 0` is odd and `d seq k (n + 1)` is even for all `n`. -/
theorem parity_invariant (seq : Nat → Nat)
    (h0 : d seq 0 0 % 2 = 0)
    (hodd : ∀ n, d seq 0 (n + 1) % 2 = 1) :
    ∀ k, k ≥ 1 → d seq k 0 % 2 = 1 ∧ ∀ n, d seq k (n + 1) % 2 = 0 := by
  intro k hk
  cases k with
  | zero => omega
  | succ m => exact parity_invariant_succ seq h0 hodd m

/-! ### (c) Odlyzko's {0, 2} Barrier Lemma -/

theorem absDiff_zero_two_one (a : Nat) (ha : a = 0 ∨ a = 2) : absDiff a 1 = 1 := by
  cases ha with
  | inl h => subst h; rfl
  | inr h => subst h; rfl

theorem absDiff_zero_two_closed (a b : Nat) (ha : a = 0 ∨ a = 2) (hb : b = 0 ∨ b = 2) :
    absDiff a b = 0 ∨ absDiff a b = 2 := by
  cases ha with
  | inl ha0 =>
    cases hb with
    | inl hb0 => subst ha0; subst hb0; left; rfl
    | inr hb2 => subst ha0; subst hb2; right; rfl
  | inr ha2 =>
    cases hb with
    | inl hb0 => subst ha2; subst hb0; right; rfl
    | inr hb2 => subst ha2; subst hb2; left; rfl

theorem odlyzko_barrier_step (seq : Nat → Nat) (K m : Nat)
    (h0 : d seq K 0 = 1)
    (hbar : ∀ n, 1 ≤ n → n ≤ m + 1 → d seq K n = 0 ∨ d seq K n = 2) :
    d seq (K + 1) 0 = 1 ∧
      (∀ n, 1 ≤ n → n ≤ m → d seq (K + 1) n = 0 ∨ d seq (K + 1) n = 2) := by
  constructor
  · rw [d_succ, h0]
    exact absDiff_zero_two_one _ (hbar 1 (by omega) (by omega))
  · intro n hn1 hnm
    rw [d_succ]
    exact absDiff_zero_two_closed _ _
      (hbar (n + 1) (by omega) (by omega))
      (hbar n hn1 (by omega))

theorem odlyzko_barrier_propagate (seq : Nat → Nat) (K : Nat) :
    ∀ j m, j ≤ m →
    d seq K 0 = 1 →
    (∀ n, 1 ≤ n → n ≤ m → d seq K n = 0 ∨ d seq K n = 2) →
    d seq (K + j) 0 = 1 ∧
      (∀ n, 1 ≤ n → n ≤ m - j → d seq (K + j) n = 0 ∨ d seq (K + j) n = 2) := by
  intro j
  induction j with
  | zero =>
    intro m _ h0 hbar
    exact ⟨h0, hbar⟩
  | succ j ih =>
    intro m hjm h0 hbar
    have hprev := ih m (by omega) h0 hbar
    exact odlyzko_barrier_step seq (K + j) (m - (j + 1)) hprev.1 (by
      intro n hn1 hnm
      exact hprev.2 n hn1 (by omega))

/-- **Odlyzko's {0, 2} Barrier Lemma (1993)**:
    If `d seq K 0 = 1` and for all `1 ≤ n ≤ m`, `d seq K n = 0 ∨ d seq K n = 2`,
    then for all `j ≤ m`, `d seq (K + j) 0 = 1`. -/
theorem odlyzko_barrier (seq : Nat → Nat) (K m : Nat)
    (h0 : d seq K 0 = 1)
    (hbar : ∀ n, 1 ≤ n → n ≤ m → d seq K n = 0 ∨ d seq K n = 2) :
    ∀ j, j ≤ m → d seq (K + j) 0 = 1 := by
  intro j hj
  exact (odlyzko_barrier_propagate seq K j m hj h0 hbar).1

/-- Combined prefix + barrier theorem for finite range certification. -/
theorem gilbreath_prefix_and_barrier (seq : Nat → Nat) (K m : Nat)
    (hK : 1 ≤ K)
    (hprefix : ∀ k, 1 ≤ k → k ≤ K → d seq k 0 = 1)
    (hbar : ∀ n, 1 ≤ n → n ≤ m → d seq K n = 0 ∨ d seq K n = 2) :
    ∀ k, 1 ≤ k → k ≤ K + m → d seq k 0 = 1 := by
  intro k hk1 hkm
  if hle : k ≤ K then
    exact hprefix k hk1 hle
  else
    have hK0 : d seq K 0 = 1 := hprefix K hK (Nat.le_refl K)
    have hres := odlyzko_barrier seq K m hK0 hbar (k - K) (by omega)
    have heq : K + (k - K) = k := by omega
    rw [heq] at hres
    exact hres

/-! ### (d) Computable Finite-List Verification Kernel -/

/-- Version-independent 0-based list lookup with default `0`. -/
def listGet : List Nat → Nat → Nat
  | [], _ => 0
  | a :: _, 0 => a
  | _ :: rest, n + 1 => listGet rest n

/-- Compute one row of absolute differences on a finite list. -/
def nextRow : List Nat → List Nat
  | [] => []
  | [_] => []
  | a :: b :: rest => absDiff b a :: nextRow (b :: rest)

/-- Compute the `k`-th difference row of a finite list in O(k * N) time. -/
def iterRow : Nat → List Nat → List Nat
  | 0, xs => xs
  | k + 1, xs => nextRow (iterRow k xs)

theorem nextRow_length (xs : List Nat) : (nextRow xs).length = xs.length - 1 := by
  match xs with
  | [] => rfl
  | [_] => rfl
  | _ :: b :: rest =>
    simp [nextRow, nextRow_length (b :: rest)]

theorem iterRow_length (k : Nat) (xs : List Nat) :
    (iterRow k xs).length = xs.length - k := by
  induction k with
  | zero => simp [iterRow]
  | succ k ih =>
    rw [iterRow, nextRow_length, ih]
    omega

theorem nextRow_listGet (xs : List Nat) (n : Nat) (h : n + 1 < xs.length) :
    listGet (nextRow xs) n = absDiff (listGet xs (n + 1)) (listGet xs n) := by
  match xs, n with
  | [], _ => simp at h
  | [_], _ => simp at h
  | a :: b :: rest, 0 => rfl
  | _ :: b :: rest, n + 1 =>
    simp only [nextRow, listGet]
    exact nextRow_listGet (b :: rest) n (by simp at h; simp; omega)

theorem iterRow_listGet (xs : List Nat) (k n : Nat) (h : k + n < xs.length) :
    listGet (iterRow k xs) n = d (listGet xs) k n := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih =>
    rw [iterRow, nextRow_listGet]
    · rw [d_succ, ih (n + 1) (by omega), ih n (by omega)]
    · rw [iterRow_length]; omega

/-- Boolean check that an entry is `0` or `2`. -/
def isZeroOrTwo (x : Nat) : Bool :=
  (x == 0) || (x == 2)

/-- Boolean check that the first `m` elements of a list lie in `{0, 2}`. -/
def checkRowZeroTwo : List Nat → Nat → Bool
  | _, 0 => true
  | [], _ + 1 => false
  | x :: rest, m + 1 => isZeroOrTwo x && checkRowZeroTwo rest m

theorem checkRowZeroTwo_sound (row : List Nat) (m : Nat)
    (h : checkRowZeroTwo row m = true) :
    ∀ n, n < m → listGet row n = 0 ∨ listGet row n = 2 := by
  induction m generalizing row with
  | zero =>
    intro n hn
    omega
  | succ m ih =>
    cases row with
    | nil => simp [checkRowZeroTwo] at h
    | cons x rest =>
      simp only [checkRowZeroTwo, Bool.and_eq_true] at h
      intro n hn
      cases n with
      | zero =>
        simp only [listGet]
        simp only [isZeroOrTwo, Bool.or_eq_true, beq_iff_eq] at h
        exact h.1
      | succ n' =>
        simp only [listGet]
        exact ih rest h.2 n' (by omega)

/-- Check that `listGet (iterRow k xs) 0 == 1` for all `1 ≤ k ≤ K`. -/
def checkPrefixHeads (xs : List Nat) : Nat → Bool
  | 0 => true
  | k + 1 => (listGet (iterRow (k + 1) xs) 0 == 1) && checkPrefixHeads xs k

theorem checkPrefixHeads_sound (xs : List Nat) (K : Nat)
    (hlen : K < xs.length)
    (h : checkPrefixHeads xs K = true) :
    ∀ k, 1 ≤ k → k ≤ K → d (listGet xs) k 0 = 1 := by
  induction K with
  | zero =>
    intro k hk1 hk0
    omega
  | succ K ih =>
    simp only [checkPrefixHeads, Bool.and_eq_true, beq_iff_eq] at h
    intro k hk1 hkS
    if heq : k = K + 1 then
      subst heq
      rw [← iterRow_listGet xs (K + 1) 0 (by omega)]
      exact h.1
    else
      exact ih (by omega) h.2 k hk1 (by omega)

/-- Sound O(K * N) boolean certificate checker combining prefix check and Odlyzko's {0, 2} barrier. -/
def verifyOdlyzkoCert (xs : List Nat) (K m : Nat) : Bool :=
  decide (1 ≤ K) &&
  decide (K + m < xs.length) &&
  checkPrefixHeads xs K &&
  match iterRow K xs with
  | [] => false
  | _ :: tail => checkRowZeroTwo tail m

/-- Soundness of `verifyOdlyzkoCert`:
    A single `by decide` (or `by native_decide`) proof of `verifyOdlyzkoCert xs K m = true`
    formally certifies `d (listGet xs) k 0 = 1` for all `1 ≤ k ≤ K + m`. -/
theorem verifyOdlyzkoCert_sound (xs : List Nat) (K m : Nat)
    (h : verifyOdlyzkoCert xs K m = true) :
    ∀ k, 1 ≤ k → k ≤ K + m → d (listGet xs) k 0 = 1 := by
  unfold verifyOdlyzkoCert at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  have hK : 1 ≤ K := h.1.1.1
  have hlen : K + m < xs.length := h.1.1.2
  have hpref_bool : checkPrefixHeads xs K = true := h.1.2
  have hpref : ∀ k, 1 ≤ k → k ≤ K → d (listGet xs) k 0 = 1 :=
    checkPrefixHeads_sound xs K (by omega) hpref_bool
  have hbar : ∀ n, 1 ≤ n → n ≤ m → d (listGet xs) K n = 0 ∨ d (listGet xs) K n = 2 := by
    cases hrow : iterRow K xs with
    | nil =>
      rw [hrow] at h
      simp at h
    | cons head tail =>
      rw [hrow] at h
      have htail := checkRowZeroTwo_sound tail m h.2
      intro n hn1 hnm
      have hget : listGet (iterRow K xs) n = d (listGet xs) K n :=
        iterRow_listGet xs K n (by omega)
      rw [← hget, hrow]
      cases n with
      | zero => omega
      | succ n' =>
        simp only [listGet]
        exact htail n' (by omega)
  exact gilbreath_prefix_and_barrier (listGet xs) K m hK hpref hbar

end Gilbreath


namespace GilbreathCert
open Gilbreath

/-- The first 100 prime numbers (0-indexed: `p_0 = 2`, ..., `p_99 = 541`). -/
def primes_100 : List Nat := [
  2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
  31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
  73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
  179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
  233, 239, 241, 251, 257, 263, 269, 271, 277, 281,
  283, 293, 307, 311, 313, 317, 331, 337, 347, 349,
  353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
  419, 421, 431, 433, 439, 443, 449, 457, 461, 463,
  467, 479, 487, 491, 499, 503, 509, 521, 523, 541
]

/-- Computable certificate check via Odlyzko's {0, 2} Barrier at row `K = 11`. -/
theorem primes_100_cert_ok :
    verifyOdlyzkoCert primes_100 11 88 = true := by
  decide

/-- Machine-checked finite verification of Gilbreath's Conjecture for the first 100 primes:
    for every `1 ≤ k ≤ 99`, `d (listGet primes_100) k 0 = 1`. -/
theorem gilbreath_verified_100 :
    ∀ k, 1 ≤ k → k ≤ 99 → d (listGet primes_100) k 0 = 1 := by
  exact verifyOdlyzkoCert_sound primes_100 11 88 primes_100_cert_ok

end GilbreathCert
