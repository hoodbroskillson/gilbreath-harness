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

/-! ### (e) Tail-Recursive O(K * N) Fast Kernel for Large Certificates (N = 10,000+) -/

/-- Tail-recursive helper computing `(nextRow xs).reverse ++ acc`. -/
def nextRowTRGo (acc : List Nat) : List Nat → List Nat
  | [] => acc
  | [_] => acc
  | a :: b :: rest => nextRowTRGo (absDiff b a :: acc) (b :: rest)

/-- Tail-recursive O(N) single difference row step (stack-safe for N = 10,000+ under `native_decide`). -/
def nextRowTR (xs : List Nat) : List Nat :=
  (nextRowTRGo [] xs).reverse

theorem nextRowTRGo_eq (acc xs : List Nat) :
    nextRowTRGo acc xs = (nextRow xs).reverse ++ acc := by
  match xs with
  | [] => simp [nextRowTRGo, nextRow]
  | [_] => simp [nextRowTRGo, nextRow]
  | a :: b :: rest =>
    simp only [nextRowTRGo, nextRow, List.reverse_cons, List.append_assoc, List.cons_append, List.nil_append]
    exact nextRowTRGo_eq (absDiff b a :: acc) (b :: rest)

theorem nextRowTR_eq (xs : List Nat) : nextRowTR xs = nextRow xs := by
  unfold nextRowTR
  rw [nextRowTRGo_eq]
  simp

theorem d_nextRow_listGet (xs : List Nat) (k n : Nat) (h : k + n + 1 < xs.length) :
    d (listGet (nextRow xs)) k n = d (listGet xs) (k + 1) n := by
  induction k generalizing n with
  | zero =>
    rw [d_zero, d_succ, d_zero, d_zero]
    exact nextRow_listGet xs n (by omega)
  | succ k ih =>
    rw [d_succ, d_succ]
    rw [ih (n + 1) (by omega), ih n (by omega)]

/-- Single-pass O(K * N) checker: advances `K` rows via `nextRowTR`, verifying `head == 1` at each
    step `1 .. K`, then verifies the first `m` tail entries of row `K` lie in `{0, 2}`. -/
def checkPrefixAndBarrierFast (row : List Nat) : Nat → Nat → Bool
  | 0, m =>
    match row with
    | [] => false
    | _ :: tail => checkRowZeroTwo tail m
  | k + 1, m =>
    let nxt := nextRowTR row
    match nxt with
    | [] => false
    | h :: _ => (h == 1) && checkPrefixAndBarrierFast nxt k m

theorem checkPrefixAndBarrierFast_sound (row : List Nat) (K m : Nat)
    (hlen : K + m < row.length)
    (h : checkPrefixAndBarrierFast row K m = true) :
    (∀ k, 1 ≤ k → k ≤ K → d (listGet row) k 0 = 1) ∧
    (∀ n, 1 ≤ n → n ≤ m → d (listGet row) K n = 0 ∨ d (listGet row) K n = 2) := by
  induction K generalizing row with
  | zero =>
    constructor
    · intro k hk1 hk0
      omega
    · cases row with
      | nil => simp [checkPrefixAndBarrierFast] at h
      | cons head tail =>
        simp only [checkPrefixAndBarrierFast] at h
        have htail := checkRowZeroTwo_sound tail m h
        intro n hn1 hnm
        cases n with
        | zero => omega
        | succ n' =>
          rw [d_zero]
          simp only [listGet]
          exact htail n' (by omega)
  | succ K ih =>
    simp only [checkPrefixAndBarrierFast] at h
    rw [nextRowTR_eq] at h
    cases hnxt : nextRow row with
    | nil =>
      rw [hnxt] at h
      simp at h
    | cons hd tl =>
      rw [hnxt] at h
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      have hlen_nxt : K + m < (hd :: tl).length := by
        rw [← hnxt, nextRow_length]
        omega
      have hih := ih (hd :: tl) hlen_nxt h.2
      have hhead1 : d (listGet row) 1 0 = 1 := by
        have hget := nextRow_listGet row 0 (by omega)
        rw [hnxt] at hget
        simp only [listGet] at hget
        rw [d_succ, d_zero, d_zero, ← hget]
        exact h.1
      constructor
      · intro k hk1 hkS
        cases k with
        | zero => omega
        | succ k' =>
          cases k' with
          | zero => exact hhead1
          | succ k'' =>
            have hstep := hih.1 (k'' + 1) (by omega) (by omega)
            rw [← hnxt] at hstep
            rw [d_nextRow_listGet row (k'' + 1) 0 (by omega)] at hstep
            exact hstep
      · intro n hn1 hnm
        have hbar := hih.2 n hn1 hnm
        rw [← hnxt] at hbar
        rw [d_nextRow_listGet row K n (by omega)] at hbar
        exact hbar

/-- Fast O(K * N) tail-recursive Odlyzko barrier certificate checker. -/
def verifyOdlyzkoCertFast (xs : List Nat) (K m : Nat) : Bool :=
  decide (1 ≤ K) &&
  decide (K + m < xs.length) &&
  checkPrefixAndBarrierFast xs K m

/-- Soundness of `verifyOdlyzkoCertFast`:
    A single `by native_decide` (or `by decide`) proof of `verifyOdlyzkoCertFast xs K m = true`
    formally certifies `d (listGet xs) k 0 = 1` for all `1 ≤ k ≤ K + m` in O(K * N) time. -/
theorem verifyOdlyzkoCertFast_sound (xs : List Nat) (K m : Nat)
    (h : verifyOdlyzkoCertFast xs K m = true) :
    ∀ k, 1 ≤ k → k ≤ K + m → d (listGet xs) k 0 = 1 := by
  unfold verifyOdlyzkoCertFast at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  have hK : 1 ≤ K := h.1.1
  have hlen : K + m < xs.length := h.1.2
  have hres := checkPrefixAndBarrierFast_sound xs K m hlen h.2
  exact gilbreath_prefix_and_barrier (listGet xs) K m hK hres.1 hres.2

/-! ### (f) Google DeepMind `FormalConjectures/Wikipedia/Gilbreath.lean` Compatibility -/

/-- Iterated absolute difference defined directly via `Int.natAbs` on `Int` subtraction,
    matching Google DeepMind's `FormalConjectures/Wikipedia/Gilbreath.lean` convention. -/
def dFormalConjectures (seq : Nat → Nat) : Nat → (Nat → Nat)
  | 0 => seq
  | k + 1 => fun n =>
      Int.natAbs ((dFormalConjectures seq k (n + 1) : Int) - (dFormalConjectures seq k n : Int))

/-- Exact equivalence between `d` and `dFormalConjectures` for all sequences, depths, and columns. -/
theorem d_eq_dFormalConjectures (seq : Nat → Nat) (k n : Nat) :
    d seq k n = dFormalConjectures seq k n := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih =>
    rw [d_succ_intNatAbs, dFormalConjectures, ih (n + 1), ih n]

/-- Finite-prefix agreement: `d f k n` depends only on `f 0, ..., f (k + n)`. -/
theorem d_agree_on_prefix (f g : Nat → Nat) (N : Nat)
    (hagree : ∀ i, i ≤ N → f i = g i) :
    ∀ k n, k + n ≤ N → d f k n = d g k n := by
  intro k
  induction k with
  | zero =>
    intro n hn
    exact hagree n (by omega)
  | succ k ih =>
    intro n hn
    rw [d_succ, d_succ, ih (n + 1) (by omega), ih n (by omega)]

/-- Finite Gilbreath property in the DeepMind `FormalConjectures` convention. -/
def GilbreathPrefixHolds (seq : Nat → Nat) (N : Nat) : Prop :=
  ∀ k, 1 ≤ k → k ≤ N → dFormalConjectures seq k 0 = 1

/-- Compatibility theorem: any `verifyOdlyzkoCertFast` certificate for a finite list `xs`
    immediately proves `GilbreathPrefixHolds p (K + m)` for ANY infinite sequence `p : Nat → Nat`
    (such as Mathlib's `Nat.nth Nat.Prime`) that agrees with `xs` on indices `< xs.length`. -/
theorem verifyOdlyzkoCertFast_sound_formal_conjectures
    (p : Nat → Nat) (xs : List Nat) (K m : Nat)
    (hcert : verifyOdlyzkoCertFast xs K m = true)
    (hagree : ∀ n, n < xs.length → p n = listGet xs n) :
    GilbreathPrefixHolds p (K + m) := by
  have hcert_copy := hcert
  unfold verifyOdlyzkoCertFast at hcert_copy
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert_copy
  have hlen : K + m < xs.length := hcert_copy.1.2
  have hlist := verifyOdlyzkoCertFast_sound xs K m hcert
  intro k hk1 hkm
  rw [← d_eq_dFormalConjectures]
  have heq := d_agree_on_prefix p (listGet xs) (K + m)
    (fun i hi => hagree i (by omega)) k 0 (by omega)
  rw [heq]
  exact hlist k hk1 hkm

end Gilbreath
