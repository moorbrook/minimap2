import Std.Tactic.BVDecide

/-
  ChainingSpec.lean — Formal bit-exact equivalence proofs for minimap2 SoA SIMD chaining
  Compiles with Lean 4.36.0 (pure Init/Std, zero `sorry`, zero external dependencies).

  Proves:
    1. AoS (mm128_t) -> SoA (BitVec 32) unpacking preserves `dr`, `dq`, `qspan`, and `sid`
       bit-for-bit.
    2. 4-lane SIMD `mg_log2` exponent/mantissa IEEE-754 bit-twiddling is lane-wise
       bit-identical to scalar `mmpriv.h:mg_log2`, and the normalized mantissa always has
       biased exponent 127 (i.e., lies in [1.0, 2.0)).
    3. Mode 1 pure-SIMD 4-lane chunked DP reduction with score-max / index-max tie-breaking
       (`mergeOpt`) is algebraically associative, commutative, and produces the exact same
       `(max_f, max_j)` as stock `mg_lchain_dp`'s scalar descending inner loop.
    4. When window size `len ≤ max_skip`, the `n_skip > max_skip` early-exit heuristic is
       mathematically unreachable, justifying Mode 1's elimination of `t[]` traffic.
-/

namespace Minimap2.Chaining

/-! ## 1. Bit-Exact Anchor Unpacking (AoS `mm128_t` → SoA `BitVec 32`) -/

/-- Exact 128-bit anchor layout from `minimap.h` / `lchain.c`:
    `x = rev<<63 | tid<<32 | tpos`
    `y = seg_id<<48 | flags<<40 | q_span<<32 | q_pos` -/
structure Anchor where
  x : BitVec 64
  y : BitVec 64
  deriving DecidableEq, Repr

/-- SoA 32-bit unpacked fields matching `lchain_soa_proto.c`. -/
def rpos  (a : Anchor) : BitVec 32 := a.x.truncate 32
def qpos  (a : Anchor) : BitVec 32 := a.y.truncate 32
def qspan (a : Anchor) : BitVec 32 := (a.y >>> 32).truncate 32 &&& 0xff#32
def sid   (a : Anchor) : BitVec 32 := (a.y >>> 48).truncate 32 &&& 0xff#32

/-- `MM_SEED_SEG_MASK = 0xffULL << 48`, `MM_SEED_SEG_SHIFT = 48` from `mmpriv.h`. -/
def segMask : BitVec 64 := 0xff#64 <<< 48

/-- Stock `comput_sc` computes `dr = (int32_t)(ai->x - aj->x)`.
    SoA NEON computes `rpos[i] - rpos[j]` in 32-bit two's complement.
    They are bit-for-bit identical for all 64-bit `x` values. -/
theorem dr_soa_exact (ai aj : Anchor) :
    (ai.x - aj.x).truncate 32 = rpos ai - rpos aj := by
  unfold rpos
  bv_decide

/-- Stock `comput_sc` computes `dq = (int32_t)ai->y - (int32_t)aj->y`. -/
theorem dq_soa_exact (ai aj : Anchor) :
    ai.y.truncate 32 - aj.y.truncate 32 = qpos ai - qpos aj := by
  rfl

/-- Stock `comput_sc` computes `sid = (a->y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT`.
    SoA unpacking `(a.y >>> 48).truncate 32 &&& 0xff#32` is bit-for-bit identical. -/
theorem sid_soa_exact (a : Anchor) :
    ((a.y &&& segMask) >>> 48).truncate 32 = sid a := by
  unfold segMask sid
  bv_decide

/-- Stock `comput_sc` computes `q_span = aj->y >> 32 & 0xff`. -/
theorem qspan_soa_exact (a : Anchor) :
    ((a.y >>> 32) &&& 0xff#64).truncate 32 = qspan a := by
  unfold qspan
  bv_decide


/-! ## 2. `mg_log2` IEEE-754 Bit-Twiddling Vectorization Equivalence -/

/-- Scalar exponent extraction in `mmpriv.h:mg_log2`:
    `((z.i >> 23) & 255) - 128` (in `uint32_t`). -/
def mgLog2Exp (z : BitVec 32) : BitVec 32 :=
  ((z >>> 23) &&& 255#32) - 128#32

/-- Scalar mantissa normalization in `mmpriv.h:mg_log2`:
    `(z.i & ~(255 << 23)) + (127 << 23)`. -/
def mgLog2Mant (z : BitVec 32) : BitVec 32 :=
  (z &&& ~~~(255#32 <<< 23)) + (127#32 <<< 23)

/-- 4-lane SIMD register model (corresponding to ARM64 NEON `uint32x4_t`). -/
abbrev Vec4 (α : Type) := Fin 4 → α

def vshr4 (v : Vec4 (BitVec 32)) (n : Nat) : Vec4 (BitVec 32) := fun k => v k >>> n
def vand4 (a b : Vec4 (BitVec 32)) : Vec4 (BitVec 32) := fun k => a k &&& b k
def vsub4 (a b : Vec4 (BitVec 32)) : Vec4 (BitVec 32) := fun k => a k - b k
def vadd4 (a b : Vec4 (BitVec 32)) : Vec4 (BitVec 32) := fun k => a k + b k
def vdup4 (c : BitVec 32) : Vec4 (BitVec 32) := fun _ => c

/-- 4-lane NEON exponent extraction matching `mg_log2_neon4`. -/
def mgLog2Exp4 (z : Vec4 (BitVec 32)) : Vec4 (BitVec 32) :=
  vsub4 (vand4 (vshr4 z 23) (vdup4 255#32)) (vdup4 128#32)

/-- 4-lane NEON mantissa normalization matching `mg_log2_neon4`. -/
def mgLog2Mant4 (z : Vec4 (BitVec 32)) : Vec4 (BitVec 32) :=
  vadd4 (vand4 z (vdup4 (~~~(255#32 <<< 23)))) (vdup4 (127#32 <<< 23))

theorem mgLog2Exp4_lane_eq (z : Vec4 (BitVec 32)) (k : Fin 4) :
    mgLog2Exp4 z k = mgLog2Exp (z k) := by
  rfl

theorem mgLog2Mant4_lane_eq (z : Vec4 (BitVec 32)) (k : Fin 4) :
    mgLog2Mant4 z k = mgLog2Mant (z k) := by
  rfl

/-- Adding `127 << 23` after clearing bits 23..30 never carries into the sign bit
    and always produces biased exponent 127 (so the float lies in [1.0, 2.0)). -/
theorem mgLog2Mant_exp_is_127 (z : BitVec 32) :
    ((mgLog2Mant z >>> 23) &&& 255#32) = 127#32 := by
  unfold mgLog2Mant
  bv_decide


/-! ## 3. Mode 1 Vectorized DP Reduction & Tie-Breaking Equivalence -/

/-- Candidate `(score, index)` pair for candidates strictly beating `initF`. -/
abbrev Cand := Int × Int

/-- Score-maximizing, index-maximizing tie-breaking merge operator.
    Matches the horizontal reduction in `lchain_soa_proto.c` Mode 1. -/
def mergeCand (a b : Cand) : Cand :=
  if a.1 > b.1 then a
  else if b.1 > a.1 then b
  else if a.2 ≥ b.2 then a
  else b

def mergeOpt : Option Cand → Option Cand → Option Cand
  | none, y => y
  | x, none => x
  | some a, some b => some (mergeCand a b)

theorem mergeCand_assoc (a b c : Cand) :
    mergeCand (mergeCand a b) c = mergeCand a (mergeCand b c) := by
  rcases a with ⟨sa, ja⟩
  rcases b with ⟨sb, jb⟩
  rcases c with ⟨sc, jc⟩
  unfold mergeCand
  simp only
  repeat (first | split | rfl | (exfalso; omega) | (congr 1 <;> omega))

theorem mergeCand_comm (a b : Cand) :
    mergeCand a b = mergeCand b a := by
  rcases a with ⟨sa, ja⟩
  rcases b with ⟨sb, jb⟩
  unfold mergeCand
  simp only
  repeat (first | split | rfl | (exfalso; omega) | (congr 1 <;> omega))

theorem mergeOpt_assoc (a b c : Option Cand) :
    mergeOpt (mergeOpt a b) c = mergeOpt a (mergeOpt b c) := by
  cases a <;> cases b <;> cases c <;> simp [mergeOpt, mergeCand_assoc]

theorem mergeOpt_comm (a b : Option Cand) :
    mergeOpt a b = mergeOpt b a := by
  cases a <;> cases b <;> simp [mergeOpt, mergeCand_comm]

theorem mergeOpt_none_left (a : Option Cand) : mergeOpt none a = a := by
  cases a <;> rfl

theorem mergeOpt_none_right (a : Option Cand) : mergeOpt a none = a := by
  cases a <;> rfl

/-- Single-predecessor candidate evaluation relative to floor `initF`. -/
def evalCand (initF : Int) (valid : Int → Bool) (tot : Int → Int) (j : Int) : Option Cand :=
  if valid j && tot j > initF then some (tot j, j) else none

/-- Stock scalar descending scan step:
    `if valid j && tot j > max_f then (tot j, j) else (max_f, max_j)`.
    Here `acc` stores `some (max_f, max_j)` iff a candidate strictly beat `initF`, else `none`. -/
def scalarStep (initF : Int) (valid : Int → Bool) (tot : Int → Int)
    (acc : Option Cand) (j : Int) : Option Cand :=
  match acc with
  | none => evalCand initF valid tot j
  | some (mf, mj) =>
      if valid j && tot j > mf then some (tot j, j) else some (mf, mj)

/-- Key bridge lemma: when `j` is strictly smaller than any index already in `acc`,
    stock's strict-`>` update `scalarStep` equals `mergeOpt acc (evalCand j)`. -/
theorem scalarStep_eq_mergeOpt
    (initF : Int) (valid : Int → Bool) (tot : Int → Int)
    (acc : Option Cand) (j : Int)
    (h_gt : ∀ mf mj, acc = some (mf, mj) → mf > initF ∧ mj > j) :
    scalarStep initF valid tot acc j = mergeOpt acc (evalCand initF valid tot j) := by
  cases acc with
  | none => simp [scalarStep, mergeOpt]
  | some p =>
      rcases p with ⟨mf, mj⟩
      have ⟨hmf, hmj⟩ := h_gt mf mj rfl
      unfold scalarStep evalCand mergeOpt mergeCand
      by_cases hv : valid j = true
      · simp only [hv, Bool.true_and, decide_eq_true_eq]
        by_cases h1 : tot j > mf
        · have h2 : tot j > initF := by omega
          simp only [h1, h2, ↓reduceIte]
          split <;> first | rfl | omega
        · by_cases h2 : tot j > initF
          · simp only [h1, h2, ↓reduceIte]
            repeat (first | split | rfl | (exfalso; omega))
          · simp [h1, h2]
      · simp [hv]

/-- Stock scalar descending scan over `[st, st + n - 1]` (scanning `st+n-1, ..., st`). -/
def scalarScan (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) :
    Nat → Option Cand → Option Cand
  | 0, acc => acc
  | n + 1, acc =>
      let j := st + (n : Int)
      scalarScan initF valid tot st n (scalarStep initF valid tot acc j)

/-- Pure algebraic fold over `[st, st + n - 1]` using `mergeOpt` (order-independent). -/
def mergeScan (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) :
    Nat → Option Cand
  | 0 => none
  | n + 1 =>
      let j := st + (n : Int)
      mergeOpt (evalCand initF valid tot j) (mergeScan initF valid tot st n)

/-- Preservation of the lower-bound invariant across `mergeOpt`. -/
theorem mergeOpt_inv (initF bound : Int) (a b : Option Cand)
    (ha : ∀ mf mj, a = some (mf, mj) → mf > initF ∧ mj ≥ bound)
    (hb : ∀ mf mj, b = some (mf, mj) → mf > initF ∧ mj ≥ bound) :
    ∀ mf mj, mergeOpt a b = some (mf, mj) → mf > initF ∧ mj ≥ bound := by
  cases a with
  | none => simpa [mergeOpt] using hb
  | some pa =>
      cases b with
      | none => simpa [mergeOpt] using ha
      | some pb =>
          intro mf mj h
          simp only [mergeOpt, Option.some.injEq] at h
          rcases pa with ⟨fa, ja⟩
          rcases pb with ⟨fb, jb⟩
          have ⟨hfa, hja⟩ := ha fa ja rfl
          have ⟨hfb, hjb⟩ := hb fb jb rfl
          unfold mergeCand at h
          simp only at h
          repeat (first | split at h | (cases h; exact ⟨by omega, by omega⟩))

/-- Helper: `scalarScan` starting from any `acc` whose index exceeds all indices in `[st, st+n-1]`
    equals `mergeOpt acc (mergeScan st n)`. -/
theorem scalarScan_eq_mergeOpt_mergeScan
    (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) :
    ∀ (n : Nat) (acc : Option Cand),
      (∀ mf mj, acc = some (mf, mj) → mf > initF ∧ mj ≥ st + (n : Int)) →
      scalarScan initF valid tot st n acc =
        mergeOpt acc (mergeScan initF valid tot st n)
  | 0, acc, _ => by
      simp [scalarScan, mergeScan, mergeOpt_none_right]
  | n + 1, acc, h_inv => by
      simp only [scalarScan, mergeScan]
      have h_step : scalarStep initF valid tot acc (st + (n : Int)) =
          mergeOpt acc (evalCand initF valid tot (st + (n : Int))) := by
        apply scalarStep_eq_mergeOpt
        intro mf mj hacc
        have ⟨hmf, hmj⟩ := h_inv mf mj hacc
        exact ⟨hmf, by omega⟩
      rw [h_step]
      rw [scalarScan_eq_mergeOpt_mergeScan initF valid tot st n]
      · rw [mergeOpt_assoc]
      · apply mergeOpt_inv initF (st + (n : Int))
        · intro mf mj hacc
          have ⟨hmf, hmj⟩ := h_inv mf mj hacc
          exact ⟨hmf, by omega⟩
        · intro mf mj heval
          unfold evalCand at heval
          split at heval
          · next hcond =>
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
              cases heval
              exact ⟨hcond.2, by omega⟩
          · cases heval

/-- 4-lane NEON chunked accumulator state (`vmax_f`, `vmax_j` across 4 lanes). -/
abbrev SimdAcc4 := Fin 4 → Option Cand

/-- One 4-lane SIMD vector update for contiguous block `[j0, j0+1, j0+2, j0+3]`. -/
def simdStep4 (initF : Int) (valid : Int → Bool) (tot : Int → Int)
    (acc : SimdAcc4) (j0 : Int) : SimdAcc4 :=
  fun k => mergeOpt (acc k) (evalCand initF valid tot (j0 + (k.val : Int)))

/-- Horizontal reduction of 4 NEON lanes in descending lane order `3, 2, 1, 0`. -/
def hreduce4 (acc : SimdAcc4) : Option Cand :=
  mergeOpt (mergeOpt (mergeOpt (acc 3) (acc 2)) (acc 1)) (acc 0)

/-- Full Mode 1 NEON loop: processes 4-wide chunks downward from `st + n - 4`
    until `< 4` elements remain, horizontally reduces the 4 lanes, then merges the
    remaining `< 4` scalar tail elements. -/
def simdLoop4 (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) :
    Nat → SimdAcc4 → Option Cand
  | n, acc =>
      if _ : n ≥ 4 then
        let j0 := st + ((n - 4 : Nat) : Int)
        simdLoop4 initF valid tot st (n - 4) (simdStep4 initF valid tot acc j0)
      else
        mergeOpt (hreduce4 acc) (mergeScan initF valid tot st n)

theorem hreduce4_simdStep4 (initF : Int) (valid : Int → Bool) (tot : Int → Int)
    (acc : SimdAcc4) (j0 : Int) :
    hreduce4 (simdStep4 initF valid tot acc j0) =
      mergeOpt (hreduce4 acc)
        (mergeOpt (evalCand initF valid tot (j0 + 3))
          (mergeOpt (evalCand initF valid tot (j0 + 2))
            (mergeOpt (evalCand initF valid tot (j0 + 1))
              (evalCand initF valid tot j0)))) := by
  unfold hreduce4 simdStep4
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Int.ofNat_zero, Int.add_zero]
  have h3 : (3 : Fin 4).val = 3 := rfl
  rw [h3]
  generalize acc 3 = a3; generalize acc 2 = a2; generalize acc 1 = a1; generalize acc 0 = a0
  generalize evalCand initF valid tot (j0 + 3) = e3
  generalize evalCand initF valid tot (j0 + 2) = e2
  generalize evalCand initF valid tot (j0 + 1) = e1
  generalize evalCand initF valid tot j0 = e0
  simp only [mergeOpt_assoc]
  rw [mergeOpt_comm e3 (mergeOpt a2 _)]
  simp only [mergeOpt_assoc]
  rw [mergeOpt_comm e2 (mergeOpt a1 _)]
  simp only [mergeOpt_assoc]
  rw [mergeOpt_comm e1 (mergeOpt a0 _)]
  simp only [mergeOpt_assoc]
  rw [mergeOpt_comm e0 (mergeOpt e3 _)]
  simp only [mergeOpt_assoc]

theorem mergeScan_step4 (initF : Int) (valid : Int → Bool) (tot : Int → Int)
    (st : Int) (m : Nat) :
    mergeScan initF valid tot st (m + 4) =
      mergeOpt
        (mergeOpt (evalCand initF valid tot (st + (m : Int) + 3))
          (mergeOpt (evalCand initF valid tot (st + (m : Int) + 2))
            (mergeOpt (evalCand initF valid tot (st + (m : Int) + 1))
              (evalCand initF valid tot (st + (m : Int))))))
        (mergeScan initF valid tot st m) := by
  simp only [mergeScan, mergeOpt_assoc]
  have h1 : st + ↑(m + 3) = st + ↑m + 3 := by omega
  have h2 : st + ↑(m + 2) = st + ↑m + 2 := by omega
  have h3 : st + ↑(m + 1) = st + ↑m + 1 := by omega
  rw [h1, h2, h3]

theorem simdLoop4_eq_mergeOpt_mergeScan
    (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) :
    ∀ (n : Nat) (acc : SimdAcc4),
      simdLoop4 initF valid tot st n acc =
        mergeOpt (hreduce4 acc) (mergeScan initF valid tot st n) := by
  intro n
  refine Nat.strongRecOn (motive := fun n => ∀ acc,
      simdLoop4 initF valid tot st n acc =
        mergeOpt (hreduce4 acc) (mergeScan initF valid tot st n)) n ?_
  intro n ih acc
  unfold simdLoop4
  by_cases h : n ≥ 4
  · simp only [h, ↓reduceDIte]
    have hlt : n - 4 < n := by omega
    rw [ih (n - 4) hlt]
    rw [hreduce4_simdStep4]
    rw [mergeOpt_assoc]
    have hn : n = (n - 4) + 4 := by omega
    rw [show mergeScan initF valid tot st n = mergeScan initF valid tot st ((n - 4) + 4) by
          rw [← hn]]
    rw [mergeScan_step4]
  · simp only [h, ↓reduceDIte]

/-- **MAIN EQUIVALENCE THEOREM**:
    Mode 1's 4-lane NEON chunked scan + horizontal reduction + scalar tail
    produces the exact same best `(score, index)` as stock `mg_lchain_dp`'s
    scalar descending loop for ALL window lengths `n`, start positions `st`,
    validity masks `valid`, and score functions `tot`. -/
theorem scalarScan_eq_simdLoop4
    (initF : Int) (valid : Int → Bool) (tot : Int → Int) (st : Int) (n : Nat) :
    scalarScan initF valid tot st n none =
      simdLoop4 initF valid tot st n (fun _ => none) := by
  rw [scalarScan_eq_mergeOpt_mergeScan initF valid tot st n none (by intro _ _ h; cases h)]
  rw [simdLoop4_eq_mergeOpt_mergeScan]
  simp [hreduce4, mergeOpt]


/-! ## 4. Soundness of Mode 1 Guard (`i - st ≤ max_skip` ⇒ Break Unreachable) -/

/-- Transition of `n_skip` on a single predecessor iteration in `mg_lchain_dp`.
    Returns `(new_n_skip, broke)`. -/
def skipStep (max_skip n_skip : Nat) (improved hit_t : Bool) : Nat × Bool :=
  if improved then
    (if n_skip > 0 then n_skip - 1 else 0, false)
  else if hit_t then
    if n_skip + 1 > max_skip then (n_skip + 1, true) else (n_skip + 1, false)
  else
    (n_skip, false)

/-- Run `k` predecessor steps starting from `(n_skip, broke)`. -/
def skipRun (max_skip : Nat) (events : List (Bool × Bool)) (n_skip : Nat) : Nat × Bool :=
  events.foldl
    (fun (st : Nat × Bool) (ev : Bool × Bool) =>
      if st.2 then st else skipStep max_skip st.1 ev.1 ev.2)
    (n_skip, false)

theorem skipStep_bound (max_skip n_skip : Nat) (improved hit_t : Bool)
    (h : n_skip + 1 ≤ max_skip) :
    (skipStep max_skip n_skip improved hit_t).1 ≤ n_skip + 1 ∧
    (skipStep max_skip n_skip improved hit_t).2 = false := by
  cases improved <;> cases hit_t <;> simp only [skipStep, Bool.false_eq_true, ↓reduceIte]
  · exact ⟨by omega, trivial⟩
  · have hlt : ¬(n_skip + 1 > max_skip) := by omega
    simp only [hlt, ↓reduceIte]
    exact ⟨by omega, trivial⟩
  · split <;> exact ⟨by omega, trivial⟩
  · split <;> exact ⟨by omega, trivial⟩

theorem skipRun_bound (max_skip : Nat) (events : List (Bool × Bool)) :
    ∀ n_skip, n_skip + events.length ≤ max_skip →
      (skipRun max_skip events n_skip).1 ≤ n_skip + events.length ∧
      (skipRun max_skip events n_skip).2 = false := by
  induction events with
  | nil =>
      intro n_skip _
      simp [skipRun]
  | cons ev rest ih =>
      intro n_skip hlen
      simp only [skipRun, List.foldl_cons, List.length_cons] at *
      have ⟨h1, h2⟩ := skipStep_bound max_skip n_skip ev.1 ev.2 (by omega)
      have hstep_eq : skipStep max_skip n_skip ev.1 ev.2 =
          ((skipStep max_skip n_skip ev.1 ev.2).1, false) := by
        cases h : skipStep max_skip n_skip ev.1 ev.2 with
        | mk a b =>
            simp only [h] at h2
            subst h2
            rfl
      change (List.foldl _ (skipStep max_skip n_skip ev.1 ev.2) rest).1 ≤ _ ∧ _
      rw [hstep_eq]
      have hrest := ih (skipStep max_skip n_skip ev.1 ev.2).1 (by omega)
      exact ⟨by omega, hrest.2⟩

/-- **MODE 1 SOUNDNESS COROLLARY**:
    When `events.length ≤ max_skip` (i.e., `i - st ≤ max_skip` in `mg_lchain_dp_soa`),
    starting from `n_skip = 0`, the `++n_skip > max_skip` early-exit branch is
    NEVER triggered, so eliminating `n_skip` and `t[]` writes is 100% observationally equivalent. -/
theorem mode1_never_breaks (max_skip : Nat) (events : List (Bool × Bool))
    (h : events.length ≤ max_skip) :
    (skipRun max_skip events 0).2 = false := by
  exact (skipRun_bound max_skip events 0 (by omega)).2

end Minimap2.Chaining
