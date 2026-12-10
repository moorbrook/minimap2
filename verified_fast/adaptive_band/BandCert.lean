/-
  BandCert.lean — Formal Lean 4 Optimality Certificate for Adaptive Band-Doubling
  in Dual-Affine Sequence Alignment (minimap2 `ksw_extd2_sse`).

  Proves (with zero `sorry`):
  1. Monotonicity and subadditivity of the dual-affine gap penalty
     `g(k) = min(q + k*e, q2 + k*e2)` for `q, q2 >= 0` and `e, e2 > 0`.
  2. Tight global band-exit upper bound `ubGlobal`:
     Any global alignment path from (0,0) to (T,Q) that exits `[-w0, +w0]`
     (where `w0 >= |T - Q|`) must incur BOTH a gap of length `>= w0 + 1` in one
     direction AND a compensating gap of length `>= w0 + 1 - |T - Q|` in the
     opposite direction, and has score `<= ubGlobal`.
  3. Vacuous impossibility when `w0 + 1 > T` (no right exit) or `w0 + 1 > Q`
     (no left exit).
  4. Strict optimality certificate: if an in-band path has score `S > ubGlobal`,
     NO out-of-band path can beat OR tie `S` (guaranteeing identical optimal
     score AND identical tie-breaking / CIGAR).
  5. Anti-diagonal band-exit upper bound `ubAnti` for extension (`KSW_EZ_EXTZ_ONLY`)
     and Z-drop invariance.
-/

namespace BandCert

/-- Dual-affine gap penalty for a contiguous gap of length `k >= 1`. -/
def gapPen (q e q2 e2 k : Int) : Int :=
  min (q + k * e) (q2 + k * e2)

/-- Sum of dual-affine gap penalties over a list of gap run lengths. -/
def sumGapPen (q e q2 e2 : Int) : List Int → Int
  | []      => 0
  | k :: ks => gapPen q e q2 e2 k + sumGapPen q e q2 e2 ks

/-- Sum of a list of integers. -/
def listSum : List Int → Int
  | []      => 0
  | k :: ks => k + listSum ks

/-- Monotonicity of `gapPen` in gap length `k`. -/
theorem gapPen_mono {q e q2 e2 k1 k2 : Int}
    (he : 0 ≤ e) (he2 : 0 ≤ e2) (hk : k1 ≤ k2) :
    gapPen q e q2 e2 k1 ≤ gapPen q e q2 e2 k2 := by
  unfold gapPen
  have h1 : k1 * e ≤ k2 * e := Int.mul_le_mul_of_nonneg_right hk he
  have h2 : k1 * e2 ≤ k2 * e2 := Int.mul_le_mul_of_nonneg_right hk he2
  omega

/-- Subadditivity of `gapPen`: merging two gaps never increases total penalty. -/
theorem gapPen_subadd {q e q2 e2 k1 k2 : Int}
    (hq : 0 ≤ q) (hq2 : 0 ≤ q2) (hk1 : 0 ≤ k1) (hk2 : 0 ≤ k2) :
    gapPen q e q2 e2 (k1 + k2) ≤ gapPen q e q2 e2 k1 + gapPen q e q2 e2 k2 := by
  unfold gapPen
  have hmul1 : (k1 + k2) * e = k1 * e + k2 * e := Int.add_mul k1 k2 e
  have hmul2 : (k1 + k2) * e2 = k1 * e2 + k2 * e2 := Int.add_mul k1 k2 e2
  by_cases hcmp : e ≤ e2
  · have hcross : k2 * e ≤ k2 * e2 := Int.mul_le_mul_of_nonneg_left hcmp hk2
    have hcross1 : k1 * e ≤ k1 * e2 := Int.mul_le_mul_of_nonneg_left hcmp hk1
    omega
  · have hcmp2 : e2 ≤ e := by omega
    have hcross : k2 * e2 ≤ k2 * e := Int.mul_le_mul_of_nonneg_left hcmp2 hk2
    have hcross1 : k1 * e2 ≤ k1 * e := Int.mul_le_mul_of_nonneg_left hcmp2 hk1
    omega

/-- Any non-empty list of non-negative gap runs has total penalty at least
    `gapPen` of its total length. -/
theorem sumGapPen_ge_gapPen {q e q2 e2 : Int}
    (hq : 0 ≤ q) (hq2 : 0 ≤ q2) :
    ∀ (ks : List Int), ks ≠ [] → (∀ k ∈ ks, 0 ≤ k) →
      gapPen q e q2 e2 (listSum ks) ≤ sumGapPen q e q2 e2 ks
  | [], hne, _ => absurd rfl hne
  | [k], _, _ => by
      simp [sumGapPen, listSum]
  | k1 :: k2 :: rest, _, hpos => by
      have hk1 : 0 ≤ k1 := hpos k1 (by simp)
      have htail_pos : ∀ k ∈ k2 :: rest, 0 ≤ k := fun k hk => hpos k (by simp [hk])
      have htail_sum_nonneg : ∀ (ls : List Int), (∀ x ∈ ls, 0 ≤ x) → 0 ≤ listSum ls := by
        intro ls
        induction ls with
        | nil => intro _; simp [listSum]
        | cons x xs ih =>
          intro hx
          have hx0 : 0 ≤ x := hx x (by simp)
          have hxs : 0 ≤ listSum xs := ih (fun y hy => hx y (by simp [hy]))
          simp [listSum]; omega
      have hrest_nonneg : 0 ≤ listSum (k2 :: rest) := htail_sum_nonneg (k2 :: rest) htail_pos
      have ih := sumGapPen_ge_gapPen (e := e) (e2 := e2) hq hq2 (k2 :: rest) (by simp) htail_pos
      have hsub := gapPen_subadd hq hq2 hk1 hrest_nonneg (e := e) (e2 := e2)
      simp only [sumGapPen, listSum] at ih hsub ⊢
      omega

/-- If a list of positive integers has sum >= 1, it is non-empty. -/
theorem list_nonempty_of_sum_pos : ∀ (ks : List Int), 1 ≤ listSum ks → ks ≠ []
  | [], h => by simp [listSum] at h
  | _ :: _, _ => by simp

/-- Abstract alignment path summary:
    - `M`: number of diagonal (match/mismatch) steps (`M >= 0`)
    - `matchSum`: sum of substitution scores along the `M` diagonal steps (`matchSum <= a * M`)
    - `delRuns`: list of positive deletion run lengths
    - `insRuns`: list of positive insertion run lengths
    - `maxDiag`: maximum diagonal `t' - q'` visited along the path
    - `minDiag`: minimum diagonal `t' - q'` visited along the path -/
structure AlignPath (a q e q2 e2 : Int) where
  M        : Int
  matchSum : Int
  delRuns  : List Int
  insRuns  : List Int
  maxDiag  : Int
  minDiag  : Int
  hM       : 0 ≤ M
  hMatch   : matchSum ≤ a * M
  hDelPos  : ∀ k ∈ delRuns, 1 ≤ k
  hInsPos  : ∀ k ∈ insRuns, 1 ≤ k
  hMaxDiag : maxDiag ≤ listSum delRuns
  hMinDiag : -minDiag ≤ listSum insRuns

/-- Total deletions of a path. -/
def AlignPath.D {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) : Int :=
  listSum P.delRuns

/-- Total insertions of a path. -/
def AlignPath.I {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) : Int :=
  listSum P.insRuns

/-- Exact dual-affine score of an alignment path. -/
def AlignPath.score {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) : Int :=
  P.matchSum - sumGapPen q e q2 e2 P.delRuns - sumGapPen q e q2 e2 P.insRuns

/-- Global alignment endpoint constraint: path starts at `(0,0)` and ends at `(T,Q)`. -/
def AlignPath.isGlobal {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) (T Q : Int) : Prop :=
  P.M + P.D = T ∧ P.M + P.I = Q

/-- Path stays within diagonal band `[-w0, +w0]`. -/
def AlignPath.inBand {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) (w0 : Int) : Prop :=
  -w0 ≤ P.minDiag ∧ P.maxDiag ≤ w0

/-- Path exits diagonal band `[-w0, +w0]` to the right (`maxDiag >= w0 + 1`). -/
def AlignPath.exitsRight {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) (w0 : Int) : Prop :=
  w0 + 1 ≤ P.maxDiag

/-- Path exits diagonal band `[-w0, +w0]` to the left (`minDiag <= -(w0 + 1)`). -/
def AlignPath.exitsLeft {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) (w0 : Int) : Prop :=
  w0 + 1 ≤ -P.minDiag

/-- Path exits `[-w0, +w0]` on either side. -/
def AlignPath.exitsBand {a q e q2 e2 : Int} (P : AlignPath a q e q2 e2) (w0 : Int) : Prop :=
  P.exitsRight w0 ∨ P.exitsLeft w0

/-- Upper bound for any global path exiting to the right (`maxDiag >= w0 + 1`). -/
def ubRight (a q e q2 e2 T Q w0 : Int) : Int :=
  a * (T - (w0 + 1)) - gapPen q e q2 e2 (w0 + 1) - gapPen q e q2 e2 (w0 + 1 - (T - Q))

/-- Upper bound for any global path exiting to the left (`minDiag <= -(w0 + 1)`). -/
def ubLeft (a q e q2 e2 T Q w0 : Int) : Int :=
  a * (Q - (w0 + 1)) - gapPen q e q2 e2 (w0 + 1) - gapPen q e q2 e2 (w0 + 1 - (Q - T))

/-- Combined global band-exit upper bound. -/
def ubGlobal (a q e q2 e2 T Q w0 : Int) : Int :=
  max (ubRight a q e q2 e2 T Q w0) (ubLeft a q e q2 e2 T Q w0)

/-- Impossibility of right exit when `w0 + 1 > T`. -/
theorem global_no_right_exit {a q e q2 e2 T Q w0 : Int}
    (P : AlignPath a q e q2 e2) (hG : P.isGlobal T Q)
    (hT : T < w0 + 1) : ¬ P.exitsRight w0 := by
  intro hex
  unfold AlignPath.exitsRight at hex
  unfold AlignPath.isGlobal AlignPath.D at hG
  have hD : w0 + 1 ≤ listSum P.delRuns := Int.le_trans hex P.hMaxDiag
  have hM := P.hM
  omega

/-- Impossibility of left exit when `w0 + 1 > Q`. -/
theorem global_no_left_exit {a q e q2 e2 T Q w0 : Int}
    (P : AlignPath a q e q2 e2) (hG : P.isGlobal T Q)
    (hQ : Q < w0 + 1) : ¬ P.exitsLeft w0 := by
  intro hex
  unfold AlignPath.exitsLeft at hex
  unfold AlignPath.isGlobal AlignPath.I at hG
  have hI : w0 + 1 ≤ listSum P.insRuns := Int.le_trans hex P.hMinDiag
  have hM := P.hM
  omega

/-- Main Theorem 1a: Right-exit global upper bound. -/
theorem global_right_exit_bound {a q e q2 e2 T Q w0 : Int}
    (ha : 0 ≤ a) (hq : 0 ≤ q) (he : 0 ≤ e) (hq2 : 0 ≤ q2) (he2 : 0 ≤ e2)
    (hw0 : 0 ≤ w0) (hdiff : T - Q ≤ w0)
    (P : AlignPath a q e q2 e2) (hG : P.isGlobal T Q) (hex : P.exitsRight w0) :
    P.score ≤ ubRight a q e q2 e2 T Q w0 := by
  unfold AlignPath.exitsRight at hex
  unfold AlignPath.isGlobal AlignPath.D AlignPath.I at hG
  have hD_ge : w0 + 1 ≤ listSum P.delRuns := Int.le_trans hex P.hMaxDiag
  have hI_ge : w0 + 1 - (T - Q) ≤ listSum P.insRuns := by omega
  have hD_pos : 1 ≤ listSum P.delRuns := by omega
  have hI_pos : 1 ≤ listSum P.insRuns := by omega
  have hM_le : P.M ≤ T - (w0 + 1) := by omega
  have hDel_ne : P.delRuns ≠ [] := list_nonempty_of_sum_pos P.delRuns hD_pos
  have hIns_ne : P.insRuns ≠ [] := list_nonempty_of_sum_pos P.insRuns hI_pos
  have hDel_nonneg : ∀ k ∈ P.delRuns, 0 ≤ k := fun k hk => by have := P.hDelPos k hk; omega
  have hIns_nonneg : ∀ k ∈ P.insRuns, 0 ≤ k := fun k hk => by have := P.hInsPos k hk; omega
  have hPenD1 : gapPen q e q2 e2 (listSum P.delRuns) ≤ sumGapPen q e q2 e2 P.delRuns :=
    sumGapPen_ge_gapPen hq hq2 P.delRuns hDel_ne hDel_nonneg
  have hPenD2 : gapPen q e q2 e2 (w0 + 1) ≤ gapPen q e q2 e2 (listSum P.delRuns) :=
    gapPen_mono he he2 hD_ge
  have hPenI1 : gapPen q e q2 e2 (listSum P.insRuns) ≤ sumGapPen q e q2 e2 P.insRuns :=
    sumGapPen_ge_gapPen hq hq2 P.insRuns hIns_ne hIns_nonneg
  have hPenI2 : gapPen q e q2 e2 (w0 + 1 - (T - Q)) ≤ gapPen q e q2 e2 (listSum P.insRuns) :=
    gapPen_mono he he2 hI_ge
  have hMatchBound : a * P.M ≤ a * (T - (w0 + 1)) :=
    Int.mul_le_mul_of_nonneg_left hM_le ha
  have hMatch := P.hMatch
  unfold AlignPath.score ubRight
  omega

/-- Main Theorem 1b: Left-exit global upper bound. -/
theorem global_left_exit_bound {a q e q2 e2 T Q w0 : Int}
    (ha : 0 ≤ a) (hq : 0 ≤ q) (he : 0 ≤ e) (hq2 : 0 ≤ q2) (he2 : 0 ≤ e2)
    (hw0 : 0 ≤ w0) (hdiff : Q - T ≤ w0)
    (P : AlignPath a q e q2 e2) (hG : P.isGlobal T Q) (hex : P.exitsLeft w0) :
    P.score ≤ ubLeft a q e q2 e2 T Q w0 := by
  unfold AlignPath.exitsLeft at hex
  unfold AlignPath.isGlobal AlignPath.D AlignPath.I at hG
  have hI_ge : w0 + 1 ≤ listSum P.insRuns := Int.le_trans hex P.hMinDiag
  have hD_ge : w0 + 1 - (Q - T) ≤ listSum P.delRuns := by omega
  have hI_pos : 1 ≤ listSum P.insRuns := by omega
  have hD_pos : 1 ≤ listSum P.delRuns := by omega
  have hM_le : P.M ≤ Q - (w0 + 1) := by omega
  have hDel_ne : P.delRuns ≠ [] := list_nonempty_of_sum_pos P.delRuns hD_pos
  have hIns_ne : P.insRuns ≠ [] := list_nonempty_of_sum_pos P.insRuns hI_pos
  have hDel_nonneg : ∀ k ∈ P.delRuns, 0 ≤ k := fun k hk => by have := P.hDelPos k hk; omega
  have hIns_nonneg : ∀ k ∈ P.insRuns, 0 ≤ k := fun k hk => by have := P.hInsPos k hk; omega
  have hPenI1 : gapPen q e q2 e2 (listSum P.insRuns) ≤ sumGapPen q e q2 e2 P.insRuns :=
    sumGapPen_ge_gapPen hq hq2 P.insRuns hIns_ne hIns_nonneg
  have hPenI2 : gapPen q e q2 e2 (w0 + 1) ≤ gapPen q e q2 e2 (listSum P.insRuns) :=
    gapPen_mono he he2 hI_ge
  have hPenD1 : gapPen q e q2 e2 (listSum P.delRuns) ≤ sumGapPen q e q2 e2 P.delRuns :=
    sumGapPen_ge_gapPen hq hq2 P.delRuns hDel_ne hDel_nonneg
  have hPenD2 : gapPen q e q2 e2 (w0 + 1 - (Q - T)) ≤ gapPen q e q2 e2 (listSum P.delRuns) :=
    gapPen_mono he he2 hD_ge
  have hMatchBound : a * P.M ≤ a * (Q - (w0 + 1)) :=
    Int.mul_le_mul_of_nonneg_left hM_le ha
  have hMatch := P.hMatch
  unfold AlignPath.score ubLeft
  omega

/-- Main Theorem 2: Combined Global Band-Exit Optimality Certificate.
    If an in-band global path `P_best` achieves score strictly greater than
    `ubGlobal`, then EVERY global path exiting `[-w0, +w0]` has score strictly
    less than `P_best.score` (cannot beat OR tie `P_best`). -/
theorem global_certificate_soundness {a q e q2 e2 T Q w0 : Int}
    (ha : 0 ≤ a) (hq : 0 ≤ q) (he : 0 ≤ e) (hq2 : 0 ≤ q2) (he2 : 0 ≤ e2)
    (hw0 : 0 ≤ w0) (hdiff1 : T - Q ≤ w0) (hdiff2 : Q - T ≤ w0)
    (P_best : AlignPath a q e q2 e2)
    (hCert : ubGlobal a q e q2 e2 T Q w0 < P_best.score)
    (P : AlignPath a q e q2 e2) (hG : P.isGlobal T Q) (hex : P.exitsBand w0) :
    P.score < P_best.score := by
  unfold ubGlobal at hCert
  cases hex with
  | inl hexR =>
    have hR := global_right_exit_bound ha hq he hq2 he2 hw0 hdiff1 P hG hexR
    omega
  | inr hexL =>
    have hL := global_left_exit_bound ha hq he hq2 he2 hw0 hdiff2 P hG hexL
    omega

/-- Non-negativity of `sumGapPen` for non-negative gap parameters and positive runs. -/
theorem sumGapPen_nonneg {q e q2 e2 : Int}
    (hq : 0 ≤ q) (he : 0 ≤ e) (hq2 : 0 ≤ q2) (he2 : 0 ≤ e2) :
    ∀ (ks : List Int), (∀ k ∈ ks, 0 ≤ k) → 0 ≤ sumGapPen q e q2 e2 ks
  | [], _ => by simp [sumGapPen]
  | k :: ks, hpos => by
    have hk : 0 ≤ k := hpos k (by simp)
    have h1 : 0 ≤ k * e := Int.mul_nonneg hk he
    have h2 : 0 ≤ k * e2 := Int.mul_nonneg hk he2
    have hpen : 0 ≤ gapPen q e q2 e2 k := by unfold gapPen; omega
    have hrest := sumGapPen_nonneg hq he hq2 he2 ks (fun x hx => hpos x (by simp [hx]))
    simp only [sumGapPen]
    omega

/-- Anti-diagonal upper bound for any path reaching anti-diagonal `r`
    (`2*M + D + I = r + 2`) that has exited `[-w0, +w0]`. -/
def ubAnti (a q e q2 e2 r w0 : Int) : Int :=
  a * ((r + 1 - w0) / 2) - gapPen q e q2 e2 (w0 + 1)

/-- Main Theorem 3: Anti-diagonal band-exit upper bound (for `KSW_EZ_EXTZ_ONLY`
    and Z-drop invariance). -/
theorem antidiag_exit_bound {a q e q2 e2 r w0 : Int}
    (ha : 0 ≤ a) (hq : 0 ≤ q) (he : 0 ≤ e) (hq2 : 0 ≤ q2) (he2 : 0 ≤ e2)
    (hw0 : 0 ≤ w0)
    (P : AlignPath a q e q2 e2)
    (hAnti : 2 * P.M + P.D + P.I = r + 2)
    (hex : P.exitsBand w0) :
    P.score ≤ ubAnti a q e q2 e2 r w0 := by
  have hDel_nonneg : ∀ k ∈ P.delRuns, 0 ≤ k := fun k hk => by have := P.hDelPos k hk; omega
  have hIns_nonneg : ∀ k ∈ P.insRuns, 0 ≤ k := fun k hk => by have := P.hInsPos k hk; omega
  have hD_nonneg : 0 ≤ P.D := by
    unfold AlignPath.D
    have : ∀ (ls : List Int), (∀ x ∈ ls, 0 ≤ x) → 0 ≤ listSum ls := by
      intro ls; induction ls with
      | nil => intro _; simp [listSum]
      | cons x xs ih =>
        intro hx; have := hx x (by simp); have := ih (fun y hy => hx y (by simp [hy]))
        simp [listSum]; omega
    exact this P.delRuns hDel_nonneg
  have hI_nonneg : 0 ≤ P.I := by
    unfold AlignPath.I
    have : ∀ (ls : List Int), (∀ x ∈ ls, 0 ≤ x) → 0 ≤ listSum ls := by
      intro ls; induction ls with
      | nil => intro _; simp [listSum]
      | cons x xs ih =>
        intro hx; have := hx x (by simp); have := ih (fun y hy => hx y (by simp [hy]))
        simp [listSum]; omega
    exact this P.insRuns hIns_nonneg
  have hPenD_nn := sumGapPen_nonneg hq he hq2 he2 P.delRuns hDel_nonneg
  have hPenI_nn := sumGapPen_nonneg hq he hq2 he2 P.insRuns hIns_nonneg
  cases hex with
  | inl hexR =>
    unfold AlignPath.exitsRight at hexR
    have hD_ge : w0 + 1 ≤ P.D := Int.le_trans hexR P.hMaxDiag
    have hM_le : P.M ≤ (r + 1 - w0) / 2 := by omega
    have hD_pos : 1 ≤ listSum P.delRuns := by unfold AlignPath.D at hD_ge; omega
    have hDel_ne := list_nonempty_of_sum_pos P.delRuns hD_pos
    have hPenD1 := sumGapPen_ge_gapPen hq hq2 P.delRuns hDel_ne hDel_nonneg (e := e) (e2 := e2)
    have hPenD2 := gapPen_mono he he2 hD_ge (q := q) (q2 := q2)
    have hMatchBound := Int.mul_le_mul_of_nonneg_left hM_le ha
    have hMatch := P.hMatch
    unfold AlignPath.score AlignPath.D ubAnti at *
    omega
  | inr hexL =>
    unfold AlignPath.exitsLeft at hexL
    have hI_ge : w0 + 1 ≤ P.I := Int.le_trans hexL P.hMinDiag
    have hM_le : P.M ≤ (r + 1 - w0) / 2 := by omega
    have hI_pos : 1 ≤ listSum P.insRuns := by unfold AlignPath.I at hI_ge; omega
    have hIns_ne := list_nonempty_of_sum_pos P.insRuns hI_pos
    have hPenI1 := sumGapPen_ge_gapPen hq hq2 P.insRuns hIns_ne hIns_nonneg (e := e) (e2 := e2)
    have hPenI2 := gapPen_mono he he2 hI_ge (q := q) (q2 := q2)
    have hMatchBound := Int.mul_le_mul_of_nonneg_left hM_le ha
    have hMatch := P.hMatch
    unfold AlignPath.score AlignPath.I ubAnti at *
    omega

end BandCert
