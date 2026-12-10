/-
  WarpArgmaxEquiv.lean
  Formal Lean 4 proof (zero sorry, stdlib-only, verified on Lean 4.36.0) that a
  32-lane CUDA warp-shuffle (`__shfl_down_sync`) tree reduction with deterministic
  tie-breaking is bit-for-bit identical to the sequential backward loop in minimap2's
  `mg_lchain_dp` (`lchain.c` lines 174–187) under exact window DP (`max_skip >= max_iter`).

  Key subtlety caught by inspecting `lchain.c`:
  In `mg_lchain_dp`, the inner loop runs BACKWARD:
      int64_t max_j = -1;
      int32_t max_f = init_sc;
      for (j = i - 1; j >= st; --j) {
          if (valid(j) && sc(j) > max_f) { max_f = sc(j); max_j = j; }
      }
  Because `sc > max_f` is strict and `j` decreases from `i - 1` down to `st`:
    1. Higher score wins.
    2. On a score tie with `init_sc`, the sentinel `j = -1` wins over any `j >= 0`.
    3. On a score tie between two valid predecessors `j1, j2 >= 0`, the LARGER `j`
       (i.e. smaller distance `i - j`, or smaller `-j`) wins.

  In 32-bit two's-complement / unsigned packing, `(uint32_t)(-1) = 0xFFFFFFFF`
  is strictly larger than every non-negative `int32_t` index `0 <= j < 2^31`,
  so packing `((uint32_t)score ^ 0x80000000) << 32 | (uint32_t)j` lets a single
  64-bit unsigned `max` enforce all three rules simultaneously!
-/

namespace Minimap2.WarpEquiv

/-- A DP candidate `(score, idx)`. `idx = -1` is the no-predecessor sentinel;
    valid anchor indices satisfy `idx ≥ 0`. -/
structure Cand where
  score : Int
  idx   : Int
  deriving DecidableEq, Repr

/-- Validity predicate for candidates: either sentinel (`-1`) or non-negative anchor index. -/
def Cand.Valid (c : Cand) : Prop := c.idx ≥ -1

/-- Tie-breaking order on indices matching the backward loop `for (j = i - 1; j >= st; --j)`:
    sentinel (`-1`) beats every `j ≥ 0`; among `j ≥ 0`, larger `j` (smaller `-j`) wins. -/
def tieLt (j1 j2 : Int) : Bool :=
  if j1 < 0 then false
  else if j2 < 0 then true
  else decide (j1 < j2)

/-- Strict lexicographic order on `(score, tieKey(idx))`. -/
def candLt (a b : Cand) : Bool :=
  decide (a.score < b.score) || (decide (a.score = b.score) && tieLt a.idx b.idx)

/-- Associative, commutative, idempotent reduction operator used by each warp shuffle stage. -/
def merge (a b : Cand) : Cand :=
  if candLt a b then b else a

/-! ### Part 1: Algebraic laws of `tieLt`, `candLt`, and `merge` -/

theorem tieLt_irrefl (j : Int) : tieLt j j = false := by
  unfold tieLt
  by_cases h : j < 0 <;> simp [h]

theorem tieLt_asymm {a b : Int} (h : tieLt a b = true) : tieLt b a = false := by
  unfold tieLt at *
  by_cases ha : a < 0 <;> by_cases hb : b < 0 <;> simp [ha, hb] at h ⊢ <;> omega

theorem tieLt_trans {a b c : Int} (h1 : tieLt a b = true) (h2 : tieLt b c = true) :
    tieLt a c = true := by
  unfold tieLt at *
  by_cases ha : a < 0 <;> by_cases hb : b < 0 <;> by_cases hc : c < 0 <;>
    simp [ha, hb, hc] at h1 h2 ⊢ <;> omega

theorem tieLt_total {a b : Int} (ha : a ≥ -1) (hb : b ≥ -1) (hne : a ≠ b) :
    tieLt a b = true ∨ tieLt b a = true := by
  unfold tieLt
  by_cases ha0 : a < 0 <;> by_cases hb0 : b < 0 <;> simp [ha0, hb0] <;> omega

theorem candLt_irrefl (a : Cand) : candLt a a = false := by
  unfold candLt
  simp [tieLt_irrefl]

theorem candLt_asymm {a b : Cand} (h : candLt a b = true) : candLt b a = false := by
  unfold candLt at *
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  simp only [Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not]
  rcases h with hlt | ⟨heq, htie⟩
  · exact ⟨by omega, Or.inl (by omega)⟩
  · exact ⟨by omega, Or.inr (tieLt_asymm htie)⟩

theorem candLt_trans {a b c : Cand} (h1 : candLt a b = true) (h2 : candLt b c = true) :
    candLt a c = true := by
  unfold candLt at *
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at *
  rcases h1 with h1lt | ⟨h1eq, h1tie⟩ <;> rcases h2 with h2lt | ⟨h2eq, h2tie⟩
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inr ⟨by omega, tieLt_trans h1tie h2tie⟩

theorem candLt_total {a b : Cand} (ha : a.Valid) (hb : b.Valid) (hne : a ≠ b) :
    candLt a b = true ∨ candLt b a = true := by
  unfold candLt
  by_cases hlt : a.score < b.score
  · left; simp [hlt]
  · by_cases hgt : b.score < a.score
    · right; simp [hgt]
    · have hseq : a.score = b.score := by omega
      have hine : a.idx ≠ b.idx := by
        intro hi
        apply hne
        cases a; cases b; simp_all
      rcases tieLt_total ha hb hine with ht | ht
      · left; simp [hseq, ht]
      · right; simp [hseq, ht]

theorem merge_valid {a b : Cand} (ha : a.Valid) (hb : b.Valid) : (merge a b).Valid := by
  unfold merge
  by_cases h : candLt a b = true <;> simp [h, ha, hb]

theorem merge_idem (a : Cand) : merge a a = a := by
  unfold merge
  simp [candLt_irrefl]

theorem merge_comm {a b : Cand} (ha : a.Valid) (hb : b.Valid) : merge a b = merge b a := by
  by_cases h : a = b
  · subst h; rfl
  · rcases candLt_total ha hb h with hab | hba
    · simp [merge, hab, candLt_asymm hab]
    · simp [merge, hba, candLt_asymm hba]

theorem merge_assoc {a b c : Cand} (ha : a.Valid) (hb : b.Valid) (_hc : c.Valid) :
    merge (merge a b) c = merge a (merge b c) := by
  unfold merge
  cases hab : candLt a b <;> cases hbc : candLt b c
  · -- candLt a b = false, candLt b c = false => candLt a c = false
    have hac : candLt a c = false := by
      cases h : candLt a c
      · rfl
      · exfalso
        by_cases heq : a = b
        · subst heq; rw [h] at hbc; exact Bool.noConfusion hbc
        · rcases candLt_total ha hb heq with h1 | h2
          · rw [h1] at hab; exact Bool.noConfusion hab
          · have hbc' := candLt_trans h2 h
            rw [hbc'] at hbc; exact Bool.noConfusion hbc
    simp [hab, hac]
  · cases hac : candLt a c
    · simp [hac]
    · simp [hac]
  · simp [hab, hbc]
  · have hac := candLt_trans hab hbc
    simp [hbc, hac]

/-! ### Part 2: Exact equivalence between `mg_lchain_dp`'s backward loop and `merge` fold -/

/-- Exact sequential step of `mg_lchain_dp`'s inner loop (`lchain.c` lines 176–180):
    given candidate score `some sc` (or `none` when `comput_sc == INT32_MIN`),
    update `(max_f, max_j)` strictly when `sc > max_f`. -/
def seqStep (acc : Cand) (j : Nat) (candSc : Option Int) : Cand :=
  match candSc with
  | none    => acc
  | some sc => if sc > acc.score then ⟨sc, (j : Int)⟩ else acc

/-- Exact sequential backward loop `for (j = i - 1; j >= st; --j)`. -/
def seqBackward (eval : Nat → Option Int) (acc : Cand) : List Nat → Cand
  | []      => acc
  | j :: js => seqBackward eval (seqStep acc j (eval j)) js

/-- Equivalent `merge`-based step: maps `none` to `acc` and `some sc` to `merge acc ⟨sc, j⟩`. -/
def mergeStep (acc : Cand) (j : Nat) (candSc : Option Int) : Cand :=
  match candSc with
  | none    => acc
  | some sc => merge acc ⟨sc, (j : Int)⟩

def mergeFold (eval : Nat → Option Int) (acc : Cand) : List Nat → Cand
  | []      => acc
  | j :: js => mergeFold eval (mergeStep acc j (eval j)) js

/-- Predicate: `acc` is either the sentinel (`-1`) or has an index strictly greater than `j`. -/
def AccAbove (acc : Cand) (j : Nat) : Prop :=
  acc.idx = -1 ∨ acc.idx > (j : Int)

theorem seqStep_eq_mergeStep {acc : Cand} {j : Nat} (h : AccAbove acc j) (candSc : Option Int) :
    seqStep acc j candSc = mergeStep acc j candSc := by
  cases candSc with
  | none => rfl
  | some sc =>
    unfold seqStep mergeStep merge candLt tieLt
    rcases h with hsent | hgt
    · have h1 : acc.idx < 0 := by omega
      by_cases hlt : acc.score < sc <;> simp [h1, hlt]
    · have h1 : ¬ (acc.idx < 0) := by omega
      have h2 : ¬ ((j : Int) < 0) := by omega
      have h3 : ¬ (acc.idx < (j : Int)) := by omega
      by_cases hlt : acc.score < sc <;> simp [h1, h2, h3, hlt]

/-- A list of indices is strictly descending. -/
def StrictlyDesc : List Nat → Prop
  | []             => True
  | [_]            => True
  | j1 :: j2 :: js => j1 > j2 ∧ StrictlyDesc (j2 :: js)

theorem accAbove_mono {acc : Cand} {j1 j2 : Nat} (h : AccAbove acc j1) (hgt : j1 > j2) :
    AccAbove acc j2 := by
  rcases h with hsent | hacc
  · exact Or.inl hsent
  · exact Or.inr (by omega)

theorem seqStep_preserves_accAbove {acc : Cand} {j1 j2 : Nat}
    (h : AccAbove acc j1) (hgt : j1 > j2) (candSc : Option Int) :
    AccAbove (seqStep acc j1 candSc) j2 := by
  cases candSc with
  | none => exact accAbove_mono h hgt
  | some sc =>
    unfold seqStep
    by_cases hsc : sc > acc.score
    · simp only [hsc, ↓reduceIte]
      exact Or.inr (by simp; omega)
    · simp only [hsc, ↓reduceIte]
      exact accAbove_mono h hgt

/-- Main sequential-to-monoid theorem:
    On any strictly descending index sequence (such as `i-1, i-2, ..., st`),
    starting from `(init_sc, -1)`, `mg_lchain_dp`'s sequential backward loop
    produces the EXACT same `(score, idx)` as `mergeFold`. -/
theorem seqBackward_eq_mergeFold (eval : Nat → Option Int) :
    ∀ (js : List Nat) (acc : Cand),
      StrictlyDesc js →
      (∀ j, js.head? = some j → AccAbove acc j) →
      seqBackward eval acc js = mergeFold eval acc js
  | [], acc, _, _ => rfl
  | [j], acc, _, habove => by
    unfold seqBackward mergeFold
    rw [seqStep_eq_mergeStep (habove j rfl)]
    rfl
  | j1 :: j2 :: js, acc, ⟨hgt, hdesc⟩, habove => by
    unfold seqBackward mergeFold
    have h1 := habove j1 rfl
    have hnext : AccAbove (seqStep acc j1 (eval j1)) j2 :=
      seqStep_preserves_accAbove h1 hgt (eval j1)
    rw [seqStep_eq_mergeStep h1] at hnext ⊢
    exact seqBackward_eq_mergeFold eval (j2 :: js) (mergeStep acc j1 (eval j1)) hdesc
      (fun j hj => by simp at hj; subst hj; exact hnext)

/-- Concrete descending window `[hi, hi-1, ..., hi - len + 1]`. -/
def descRange : Nat → Nat → List Nat
  | _, 0      => []
  | hi, k + 1 => hi :: descRange (hi - 1) k

theorem descRange_strictlyDesc : ∀ (k hi : Nat), k ≤ hi + 1 → StrictlyDesc (descRange hi k)
  | 0, _, _ => trivial
  | 1, _, _ => trivial
  | k + 2, hi, hle => by
    simp only [descRange, StrictlyDesc]
    exact ⟨by omega, descRange_strictlyDesc (k + 1) (hi - 1) (by omega)⟩

/-! ### Part 3: 32-lane warp-shuffle (`__shfl_down_sync`) tree reduction -/

/-- One butterfly / shuffle-down stage with stride `offset`:
    lane `l` merges its value with lane `l + offset`. -/
def shflDownStage (offset : Nat) (v : Nat → Cand) : Nat → Cand :=
  fun lane => merge (v lane) (v (lane + offset))

/-- Exact 5-stage CUDA warp reduction (`offset = 16, 8, 4, 2, 1`), returning lane 0. -/
def warpReduce32 (v : Nat → Cand) : Cand :=
  shflDownStage 1
    (shflDownStage 2
      (shflDownStage 4
        (shflDownStage 8
          (shflDownStage 16 v)))) 0

/-- Flat left-fold over `v[base], v[base+1], ..., v[base+n-1]` (for `n ≥ 1`). -/
def flatRangeMerge (v : Nat → Cand) (base : Nat) : Nat → Cand
  | 0     => v base
  | 1     => v base
  | n + 1 => merge (flatRangeMerge v base n) (v (base + n))

theorem flatRangeMerge_valid (v : Nat → Cand) (hv : ∀ i, (v i).Valid) :
    ∀ (base n : Nat), (flatRangeMerge v base n).Valid
  | base, 0 => hv base
  | base, 1 => hv base
  | base, n + 2 => merge_valid (flatRangeMerge_valid v hv base (n + 1)) (hv (base + (n + 1)))

/-- Splitting a flat fold of length `a + b` (`a ≥ 1, b ≥ 1`) into two halves. -/
theorem flatRangeMerge_split (v : Nat → Cand) (hv : ∀ i, (v i).Valid) (base a : Nat) (ha : a ≥ 1) :
    ∀ (b : Nat), b ≥ 1 →
      flatRangeMerge v base (a + b) =
        merge (flatRangeMerge v base a) (flatRangeMerge v (base + a) b)
  | 0, hb => by omega
  | 1, _ => by
    cases a with
    | zero => omega
    | succ a' => rfl
  | b + 2, _ => by
    have ih := flatRangeMerge_split v hv base a ha (b + 1) (by omega)
    have hsum : a + (b + 2) = (a + (b + 1)) + 1 := by omega
    rw [hsum]
    cases hab : a + (b + 1) with
    | zero => omega
    | succ m =>
      simp only [flatRangeMerge]
      rw [← hab, ih]
      rw [merge_assoc
        (flatRangeMerge_valid v hv base a)
        (flatRangeMerge_valid v hv (base + a) (b + 1))
        (hv (base + (a + (b + 1))))]
      have hidx : base + (a + (b + 1)) = base + a + (b + 1) := by omega
      rw [hidx]

/-- Helper: one `shflDownStage off` reduces a `2*off`-wide range to an `off`-wide range. -/
theorem flatRangeMerge_shflDown (off : Nat) (hoff : off ≥ 1)
    (f : Nat → Cand) (hf : ∀ i, (f i).Valid) (b : Nat) :
    flatRangeMerge (shflDownStage off f) b off =
      merge (flatRangeMerge f b off) (flatRangeMerge f (b + off) off) := by
  have hgen : ∀ (n : Nat), n ≥ 1 →
      flatRangeMerge (shflDownStage off f) b n =
        merge (flatRangeMerge f b n) (flatRangeMerge f (b + off) n) := by
    intro n hn
    induction n with
    | zero => omega
    | succ n' ih =>
      cases n' with
      | zero => rfl
      | succ m =>
        have ih' := ih (by omega)
        simp only [flatRangeMerge, shflDownStage]
        rw [ih']
        have hv1 := flatRangeMerge_valid f hf b (m + 1)
        have hv2 := flatRangeMerge_valid f hf (b + off) (m + 1)
        have hv3 := hf (b + (m + 1))
        have hv4 := hf (b + (m + 1) + off)
        have hidx : b + off + (m + 1) = b + (m + 1) + off := by omega
        rw [hidx]
        rw [merge_assoc hv1 hv2 (merge_valid hv3 hv4)]
        rw [← merge_assoc hv2 hv3 hv4]
        rw [merge_comm hv2 hv3]
        rw [merge_assoc hv3 hv2 hv4]
        rw [← merge_assoc hv1 hv3 (merge_valid hv2 hv4)]
  exact hgen off hoff

/-- Exact 5-stage warp shuffle tree reduction equals the flat fold over lanes `0..31`. -/
theorem warpReduce32_eq_flat (v : Nat → Cand) (hv : ∀ i, (v i).Valid) :
    warpReduce32 v = flatRangeMerge v 0 32 := by
  have hs1 : ∀ i, (shflDownStage 16 v i).Valid := fun i => merge_valid (hv i) (hv (i + 16))
  have hs2 : ∀ i, (shflDownStage 8 (shflDownStage 16 v) i).Valid := fun i => merge_valid (hs1 i) (hs1 (i + 8))
  have hs3 : ∀ i, (shflDownStage 4 (shflDownStage 8 (shflDownStage 16 v)) i).Valid := fun i => merge_valid (hs2 i) (hs2 (i + 4))
  have hs4 : ∀ i, (shflDownStage 2 (shflDownStage 4 (shflDownStage 8 (shflDownStage 16 v))) i).Valid := fun i => merge_valid (hs3 i) (hs3 (i + 2))
  have h1 : warpReduce32 v =
      flatRangeMerge (shflDownStage 2 (shflDownStage 4 (shflDownStage 8 (shflDownStage 16 v)))) 0 2 := rfl
  rw [h1]
  rw [flatRangeMerge_shflDown 2 (by omega) _ hs3 0]
  rw [← flatRangeMerge_split _ hs3 0 2 (by omega) 2 (by omega)]
  rw [flatRangeMerge_shflDown 4 (by omega) _ hs2 0]
  rw [← flatRangeMerge_split _ hs2 0 4 (by omega) 4 (by omega)]
  rw [flatRangeMerge_shflDown 8 (by omega) _ hs1 0]
  rw [← flatRangeMerge_split _ hs1 0 8 (by omega) 8 (by omega)]
  rw [flatRangeMerge_shflDown 16 (by omega) _ hv 0]
  rw [← flatRangeMerge_split _ hv 0 16 (by omega) 16 (by omega)]

/-! ### Part 4: Strided 32-lane partition equivalence -/

theorem mergeFold_valid (eval : Nat → Option Int) :
    ∀ (js : List Nat) (acc : Cand), acc.Valid → (mergeFold eval acc js).Valid
  | [], acc, h => h
  | j :: js, acc, h => by
    unfold mergeFold
    apply mergeFold_valid
    unfold mergeStep
    cases eval j with
    | none => exact h
    | some sc => exact merge_valid h (by simp [Cand.Valid])

theorem mergeFold_merge_left (eval : Nat → Option Int) :
    ∀ (js : List Nat) (a b : Cand), a.Valid → b.Valid →
      mergeFold eval (merge a b) js = merge a (mergeFold eval b js)
  | [], _, _, _, _ => rfl
  | j :: js, a, b, ha, hb => by
    unfold mergeFold
    cases eval j with
    | none =>
      simp only [mergeStep]
      exact mergeFold_merge_left eval js a b ha hb
    | some sc =>
      simp only [mergeStep]
      have hc : (Cand.mk sc (j : Int)).Valid := by simp [Cand.Valid]
      rw [merge_assoc ha hb hc]
      exact mergeFold_merge_left eval js a (merge b ⟨sc, (j : Int)⟩) ha (merge_valid hb hc)

/-- Pulls the head element `x` out of `mergeFold eval init (x :: xs)`. -/
theorem mergeFold_cons_eq (eval : Nat → Option Int) (init : Cand) (hinit : init.Valid)
    (x : Nat) (xs : List Nat) :
    mergeFold eval init (x :: xs) =
      merge (mergeStep init x (eval x)) (mergeFold eval init xs) := by
  change mergeFold eval (mergeStep init x (eval x)) xs =
    merge (mergeStep init x (eval x)) (mergeFold eval init xs)
  cases eval x with
  | none =>
    simp only [mergeStep]
    rw [← mergeFold_merge_left eval xs init init hinit hinit, merge_idem]
  | some sc =>
    simp only [mergeStep]
    have hx : (Cand.mk sc (x : Int)).Valid := by simp [Cand.Valid]
    calc mergeFold eval (merge init ⟨sc, (x : Int)⟩) xs
        = mergeFold eval (merge (merge init ⟨sc, (x : Int)⟩) init) xs := by
            rw [merge_assoc hinit hx hinit, merge_comm hx hinit, ← merge_assoc hinit hinit hx, merge_idem]
      _ = merge (merge init ⟨sc, (x : Int)⟩) (mergeFold eval init xs) :=
            mergeFold_merge_left eval xs (merge init ⟨sc, (x : Int)⟩) init (merge_valid hinit hx) hinit

/-- Strided filter: keep elements at positions `pos % 32 == lane`. -/
def laneSlice (lane : Nat) : Nat → List Nat → List Nat
  | _, []        => []
  | pos, x :: xs =>
    if pos % 32 = lane then x :: laneSlice lane (pos + 1) xs
    else laneSlice lane (pos + 1) xs

/-- Per-lane local accumulation starting from `init = ⟨init_sc, -1⟩`. -/
def laneAccum (eval : Nat → Option Int) (init : Cand) (js : List Nat) (lane : Nat) : Cand :=
  mergeFold eval init (laneSlice lane 0 js)

/-- Full GPU warp-level DP step: 32 lanes accumulate strided slices, then `warpReduce32`. -/
def gpuWarpArgmax (eval : Nat → Option Int) (init : Cand) (js : List Nat) : Cand :=
  warpReduce32 (laneAccum eval init js)

/-- Updating a single lane `k` in `flatRangeMerge` by `merge c ·` pulls `merge c` out. -/
theorem flatRangeMerge_point_update
    (f g : Nat → Cand) (hf : ∀ i, (f i).Valid)
    (c : Cand) (hc : c.Valid) (k : Nat)
    (hfg : ∀ i, g i = if i = k then merge c (f i) else f i) :
    ∀ (base n : Nat), n ≥ 1 →
      flatRangeMerge g base n =
        if base ≤ k ∧ k < base + n then merge c (flatRangeMerge f base n)
        else flatRangeMerge f base n := by
  intro base n hn
  induction n with
  | zero => omega
  | succ n' ih =>
    cases n' with
    | zero =>
      change g base = if base ≤ k ∧ k < base + 1 then merge c (f base) else f base
      rw [hfg base]
      by_cases hbk : base = k
      · subst hbk
        have hcond : base ≤ base ∧ base < base + 1 := by omega
        rw [ite_eq_left_iff.mpr (fun h => absurd rfl h)]
        rw [ite_eq_left_iff.mpr (fun h => absurd hcond h)]
      · have hcond : ¬ (base ≤ k ∧ k < base + 1) := by omega
        rw [ite_eq_right_iff.mpr (fun h => absurd h hbk)]
        rw [ite_eq_right_iff.mpr (fun h => absurd h hcond)]
    | succ m =>
      have ih' := ih (by omega)
      simp only [flatRangeMerge]
      rw [ih', hfg (base + (m + 1))]
      have hfv := flatRangeMerge_valid f hf base (m + 1)
      have hfm := hf (base + (m + 1))
      by_cases h1 : base ≤ k ∧ k < base + (m + 1)
      · have hneq : base + (m + 1) ≠ k := by omega
        have h2 : base ≤ k ∧ k < base + (m + 2) := by omega
        rw [ite_eq_left_iff.mpr (fun h => absurd h1 h)]
        rw [ite_eq_right_iff.mpr (fun h => absurd h hneq)]
        rw [ite_eq_left_iff.mpr (fun h => absurd h2 h)]
        exact merge_assoc hc hfv hfm
      · by_cases hEq : base + (m + 1) = k
        · have h2 : base ≤ k ∧ k < base + (m + 2) := by omega
          rw [ite_eq_right_iff.mpr (fun h => absurd h h1)]
          rw [ite_eq_left_iff.mpr (fun h => absurd hEq h)]
          rw [ite_eq_left_iff.mpr (fun h => absurd h2 h)]
          rw [← merge_assoc hfv hc hfm, merge_comm hfv hc, merge_assoc hc hfv hfm]
        · have h2 : ¬ (base ≤ k ∧ k < base + (m + 2)) := by omega
          rw [ite_eq_right_iff.mpr (fun h => absurd h h1)]
          rw [ite_eq_right_iff.mpr (fun h => absurd h hEq)]
          rw [ite_eq_right_iff.mpr (fun h => absurd h h2)]

/-- Key invariant: folding `init` over `js` equals merging the 32 strided lane folds. -/
theorem flatRangeMerge_laneSlice (eval : Nat → Option Int) (init : Cand) (hinit : init.Valid) :
    ∀ (js : List Nat) (pos : Nat),
      flatRangeMerge (fun l => mergeFold eval init (laneSlice l pos js)) 0 32 =
        mergeFold eval init js
  | [], _ => by
    have hconst : ∀ (n : Nat), flatRangeMerge (fun _ => init) 0 n = init := by
      intro n
      induction n with
      | zero => rfl
      | succ n' ih =>
        cases n' with
        | zero => rfl
        | succ m => simp only [flatRangeMerge, ih, merge_idem]
    exact hconst 32
  | x :: xs, pos => by
    let k := pos % 32
    let f : Nat → Cand := fun l => mergeFold eval init (laneSlice l (pos + 1) xs)
    let g : Nat → Cand := fun l => mergeFold eval init (laneSlice l pos (x :: xs))
    let c : Cand := mergeStep init x (eval x)
    have hf : ∀ i, (f i).Valid := fun i => mergeFold_valid eval _ init hinit
    have hc : c.Valid := by
      unfold c mergeStep
      cases eval x with
      | none => exact hinit
      | some sc => exact merge_valid hinit (by simp [Cand.Valid])
    have hfg : ∀ i, g i = if i = k then merge c (f i) else f i := by
      intro i
      change mergeFold eval init (laneSlice i pos (x :: xs)) =
        if i = pos % 32 then merge c (mergeFold eval init (laneSlice i (pos + 1) xs))
        else mergeFold eval init (laneSlice i (pos + 1) xs)
      by_cases hik : i = pos % 32
      · have hcond : pos % 32 = i := hik.symm
        rw [ite_eq_left_iff.mpr (fun h => absurd hik h)]
        have hls : laneSlice i pos (x :: xs) = x :: laneSlice i (pos + 1) xs := by
          simp [laneSlice, hcond]
        rw [hls]
        exact mergeFold_cons_eq eval init hinit x (laneSlice i (pos + 1) xs)
      · have hcond : ¬ (pos % 32 = i) := fun h => hik h.symm
        rw [ite_eq_right_iff.mpr (fun h => absurd h hik)]
        have hls : laneSlice i pos (x :: xs) = laneSlice i (pos + 1) xs := by
          simp [laneSlice, hcond]
        rw [hls]
    have hres := flatRangeMerge_point_update f g hf c hc k hfg 0 32 (by omega)
    have hklt : 0 ≤ k ∧ k < 0 + 32 := ⟨Nat.zero_le _, Nat.mod_lt pos (by omega)⟩
    rw [ite_eq_left_iff.mpr (fun h => absurd hklt h)] at hres
    change flatRangeMerge g 0 32 = mergeFold eval init (x :: xs)
    rw [hres, mergeFold_cons_eq eval init hinit x xs]
    rw [flatRangeMerge_laneSlice eval init hinit xs (pos + 1)]

/-! ### Part 5: End-to-End Equivalence Theorem -/

/-- **Main Theorem (`gpu_warp_equiv_seq_lchain`)**:
    For ANY scoring function `eval : Nat → Option Int` (e.g., `comput_sc + f[j]`),
    ANY initial anchor score `init_sc`, and ANY window `hi, len` (`len ≤ hi + 1`),
    the 32-lane CUDA warp-shuffle reduction `gpuWarpArgmax` produces the EXACT
    bit-for-bit same `(max_f, max_j)` as `mg_lchain_dp`'s sequential backward loop
    `for (j = i - 1; j >= st; --j)`. -/
theorem gpu_warp_equiv_seq_lchain
    (eval : Nat → Option Int) (init_sc : Int) (hi len : Nat) (hlen : len ≤ hi + 1) :
    gpuWarpArgmax eval ⟨init_sc, -1⟩ (descRange hi len) =
      seqBackward eval ⟨init_sc, -1⟩ (descRange hi len) := by
  have hinit : (Cand.mk init_sc (-1)).Valid := by simp [Cand.Valid]
  unfold gpuWarpArgmax laneAccum
  rw [warpReduce32_eq_flat _ (fun i => mergeFold_valid eval _ _ hinit)]
  rw [flatRangeMerge_laneSlice eval ⟨init_sc, -1⟩ hinit (descRange hi len) 0]
  symm
  exact seqBackward_eq_mergeFold eval (descRange hi len) ⟨init_sc, -1⟩
    (descRange_strictlyDesc len hi hlen)
    (fun _ _ => Or.inl rfl)

/-! ### Part 6: 64-bit Unsigned Key Packing Theorem (PTX `max.u64` / SASS `ISETP+SEL`) -/

/-- Unsigned 32-bit key for `j ∈ [-1, 2^31 - 1]`:
    sentinel `-1` maps to `2^32 - 1` (`0xFFFFFFFF`), non-negative `j` maps to `j`. -/
def packIdx (j : Int) : Nat :=
  if j < 0 then 0xFFFFFFFF else j.toNat

/-- Order-preserving 64-bit unsigned key for `(score, idx)` with
    `-2^31 ≤ score < 2^31` and `-1 ≤ idx < 2^31`. -/
def packKey (c : Cand) : Nat :=
  (c.score + 0x80000000).toNat * 0x100000000 + packIdx c.idx

/-- `packKey` strictly preserves `candLt`: a single unsigned 64-bit `max`
    implements `merge` with zero branching on tie-breaking! -/
theorem packKey_lt_iff {a b : Cand}
    (ha_s : -0x80000000 ≤ a.score ∧ a.score < 0x80000000)
    (hb_s : -0x80000000 ≤ b.score ∧ b.score < 0x80000000)
    (ha_i : -1 ≤ a.idx ∧ a.idx < 0x80000000)
    (hb_i : -1 ≤ b.idx ∧ b.idx < 0x80000000) :
    packKey a < packKey b ↔ candLt a b = true := by
  unfold packKey packIdx candLt tieLt
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  have has : (a.score + 0x80000000 : Int) ≥ 0 := by omega
  have hbs : (b.score + 0x80000000 : Int) ≥ 0 := by omega
  by_cases hai : a.idx < 0 <;> by_cases hbi : b.idx < 0 <;> simp [hai, hbi] <;> omega

end Minimap2.WarpEquiv
