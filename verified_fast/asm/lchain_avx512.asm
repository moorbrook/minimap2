; =============================================================================
; lchain_avx512.asm — Formally Verified AVX-512F Chaining Score Kernel (16-wide)
; =============================================================================
; Target: x86-64 System V AMD64 ABI (Linux ELF64 / macOS Mach-O64)
; ISA:    AVX-512F + AVX-512DQ
; Proof:  arena_artifact/lean/EquivProof.lean
;         - Theorem 3: comput_sc_int_core_avx512_equiv
;
; Matches minimap2 2.31-r1302 `lchain.c` lines 113-138 (`comput_sc`) and
; `mmpriv.h` lines 139-147 (`mg_log2`) for the dominant single-segment,
; non-cDNA case (`n_seg == 1 && !is_cdna`).
;
; CRITICAL BIT-EXACTNESS INVARIANT:
;   Stock C (`-O2`, no `-ffast-math`, no FMA) evaluates `mg_log2` and `lin_pen`
;   using separate IEEE-754 float32 multiply and add instructions. Therefore
;   this kernel strictly uses `vmulps` + `vaddps` (NEVER `vfmadd213ps`) and
;   `vcvttps2dq` (truncate-toward-zero, matching C `(int)` cast).
; =============================================================================

bits 64
default rel

%ifdef __OUTPUT_FORMAT__
  %ifidn __OUTPUT_FORMAT__, macho64
    %define SYM(name) _ %+ name
  %else
    %define SYM(name) name
  %endif
%else
  %define SYM(name) name
%endif

; -----------------------------------------------------------------------------
; struct mm_lchain_score16_args_t (must match arena_artifact/c/verified_kernels.h)
; -----------------------------------------------------------------------------
struc lchain_args
    .aj_tpos:       resq 1   ; +0   const int32_t *aj_tpos  (16 contiguous anchors)
    .aj_qpos:       resq 1   ; +8   const int32_t *aj_qpos
    .aj_qspan:      resq 1   ; +16  const int32_t *aj_qspan
    .aj_f:          resq 1   ; +24  const int32_t *aj_f
    .ai_tpos:       resd 1   ; +32  int32_t (int32_t)ai->x
    .ai_qpos:       resd 1   ; +36  int32_t (int32_t)ai->y
    .max_dist_x:    resd 1   ; +40  int32_t
    .max_dist_y:    resd 1   ; +44  int32_t
    .bw:            resd 1   ; +48  int32_t
    .chn_pen_gap:   resd 1   ; +52  float
    .chn_pen_skip:  resd 1   ; +56  float
    ._pad:          resd 1   ; +60
endstruc

section .rodata
align 64
; Exact IEEE-754 single-precision constants from mmpriv.h:145 & lchain.c:135
c_log2_a:    dd -0.34484843      ; -0.34484843f
c_log2_b:    dd  2.02466578      ;  2.02466578f
c_log2_c:    dd -0.67487759      ; -0.67487759f
c_half:      dd  0.5             ;  0.5f
c_mant_mask: dd  0x007fffff      ; ~(255 << 23) & 0x7fffffff (positive float)
c_exp_127:   dd  0x3f800000      ; 127 << 23
c_exp_bias:  dd  128
c_one_i32:   dd  1
c_int32_min: dd  0x80000000      ; INT32_MIN

section .text
align 64

; =============================================================================
; void mg_lchain_dp_score16_avx512(const mm_lchain_score16_args_t *args,
;                                  int32_t *out_sc)
;   rdi = args
;   rsi = out_sc (16 x int32_t: valid lanes hold `comput_sc + f[j]`,
;                 invalid lanes hold `INT32_MIN`)
;
; The C caller can then:
;   (a) Run a 16-element branchless/scalar prefix scan for exact `n_skip`/`t[p[j]]`
;       parity with stock minimap2 at any `--max-chain-skip`, OR
;   (b) Feed `out_sc` straight into `vpmaxsd` for mm2-fast mode when
;       `max_skip >= max_iter`.
; =============================================================================
global SYM(mg_lchain_dp_score16_avx512)
SYM(mg_lchain_dp_score16_avx512):
    mov     rax, [rdi + lchain_args.aj_tpos]
    mov     rcx, [rdi + lchain_args.aj_qpos]
    mov     rdx, [rdi + lchain_args.aj_qspan]
    mov     r8,  [rdi + lchain_args.aj_f]

    ; --- 1. Integer core (verified by Theorem 3: comput_sc_int_core_avx512_equiv) ---
    vpbroadcastd zmm0, [rdi + lchain_args.ai_tpos]
    vpbroadcastd zmm1, [rdi + lchain_args.ai_qpos]
    vpsubd       zmm2, zmm0, [rax]         ; dr = ai_tpos - aj_tpos[0..15]
    vpsubd       zmm3, zmm1, [rcx]         ; dq = ai_qpos - aj_qpos[0..15]

    vpsubd       zmm4, zmm2, zmm3          ; dr - dq
    vpabsd       zmm4, zmm4                ; dd = |dr - dq|
    vpminsd      zmm5, zmm2, zmm3          ; dg = min(dr, dq)

    vmovdqu32    zmm6, [rdx]               ; q_span[0..15]
    vpminsd      zmm7, zmm6, zmm5          ; base_sc = min(q_span, dg)

    ; Build validity opmask k1:
    ;   dq > 0 && dq <= max_dist_x && dr != 0 && dq <= max_dist_y && dd <= bw
    vpxord       zmm8, zmm8, zmm8          ; 0
    vpcmpgtd     k1, zmm3, zmm8            ; dq > 0
    vpbroadcastd zmm9, [rdi + lchain_args.max_dist_x]
    vpcmpled     k2, zmm3, zmm9            ; dq <= max_dist_x
    kandw        k1, k1, k2
    vpcmpneqd    k2, zmm2, zmm8            ; dr != 0
    kandw        k1, k1, k2
    vpbroadcastd zmm9, [rdi + lchain_args.max_dist_y]
    vpcmpled     k2, zmm3, zmm9            ; dq <= max_dist_y
    kandw        k1, k1, k2
    vpbroadcastd zmm9, [rdi + lchain_args.bw]
    vpcmpled     k2, zmm4, zmm9            ; dd <= bw
    kandw        k1, k1, k2

    ; Fast exit if no lane in this 16-anchor block is valid
    kortestw     k1, k1
    jz           .all_invalid

    ; Penalty mask k3 = k1 & (dd != 0 || dg > q_span)  [lchain.c:127]
    vpcmpneqd    k3, zmm4, zmm8            ; dd != 0
    vpcmpgtd     k4, zmm5, zmm6            ; dg > q_span
    korw         k3, k3, k4
    kandw        k3, k3, k1

    ; --- 2. Floating-point penalty (bit-exact IEEE-754 mul/add, NO FMA) ---
    ; lin_pen = chn_pen_gap * (float)dd + chn_pen_skip * (float)dg
    vcvtdq2ps    zmm10, zmm4               ; (float)dd
    vcvtdq2ps    zmm11, zmm5               ; (float)dg
    vbroadcastss zmm12, [rdi + lchain_args.chn_pen_gap]
    vbroadcastss zmm13, [rdi + lchain_args.chn_pen_skip]
    vmulps       zmm10, zmm10, zmm12       ; chn_pen_gap * (float)dd
    vmulps       zmm11, zmm11, zmm13       ; chn_pen_skip * (float)dg
    vaddps       zmm10, zmm10, zmm11       ; lin_pen

    ; log_pen = (dd >= 1) ? mg_log2((float)(dd + 1)) : 0.0f  [mmpriv.h:139-147]
    vpaddd       zmm14, zmm4, [c_one_i32]{1to16}  ; dd + 1
    vcvtdq2ps    zmm14, zmm14              ; z.f = (float)(dd + 1)
    vpsrld       zmm15, zmm14, 23          ; (z.i >> 23) (positive => & 255 is no-op)
    vpsubd       zmm15, zmm15, [c_exp_bias]{1to16} ; ((z.i >> 23) & 255) - 128
    vcvtdq2ps    zmm15, zmm15              ; log_2 = (float)(exp - 128)

    ; Normalize mantissa into [1.0, 2.0): z.i = (z.i & 0x007fffff) | 0x3f800000
    vpandd       zmm14, zmm14, [c_mant_mask]{1to16}
    vpord        zmm14, zmm14, [c_exp_127]{1to16}

    ; poly = (-0.34484843f * z.f + 2.02466578f) * z.f - 0.67487759f (separate mul/add!)
    vmulps       zmm16, zmm14, [c_log2_a]{1to16}
    vaddps       zmm16, zmm16, [c_log2_b]{1to16}
    vmulps       zmm16, zmm16, zmm14
    vaddps       zmm16, zmm16, [c_log2_c]{1to16}
    vaddps       zmm15, zmm15, zmm16       ; log_2 += poly

    ; Zero log_pen where dd < 1 (i.e. dd == 0)
    vpcmpgtd     k4, zmm4, zmm8            ; dd >= 1 (since dd >= 0)
    vmovaps      zmm15{k4}{z}, zmm15

    ; sc -= (int)(lin_pen + 0.5f * log_pen)  [lchain.c:135]
    vmulps       zmm15, zmm15, [c_half]{1to16}
    vaddps       zmm10, zmm10, zmm15
    vcvttps2dq   zmm10, zmm10              ; truncate toward zero == C (int)
    vpsubd       zmm7{k3}, zmm7, zmm10     ; apply penalty only where k3 is set

    ; Add f[j] and write INT32_MIN to invalid lanes (~k1)
    vpaddd       zmm7, zmm7, [r8]          ; sc += f[j]
    vpbroadcastd zmm17, [c_int32_min]
    vmovdqa32    zmm17{k1}, zmm7           ; merge valid scores over INT32_MIN
    vmovdqu32    [rsi], zmm17
    vzeroupper
    ret

.all_invalid:
    vpbroadcastd zmm17, [c_int32_min]
    vmovdqu32    [rsi], zmm17
    vzeroupper
    ret
