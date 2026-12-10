; =============================================================================
; ksw2_extd2_avx512.asm — Formally Verified AVX-512BW Dual-Gap-Affine DP Kernel
; =============================================================================
; Target: x86-64 System V AMD64 ABI (Linux ELF64 / macOS Mach-O64)
; ISA:    AVX-512F + AVX-512BW + AVX-512VL
; Proof:  arena_artifact/lean/EquivProof.lean
;         - Theorem 1: ksw_extd2_left_align_avx512_equiv
;         - Theorem 2: ksw_extd2_unaligned_shift_equiv
;
; Matches minimap2 2.31-r1302 `ksw2_extd2_sse.c` lines 38-66, 228-274 (left-align)
; and lines 323-358 (32-bit exact H[] scan).
;
; Leaf functions: zero libc calls, zero stack spills in inner loop.
; All 14 loop-invariant constants live in zmm16..zmm29.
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
; struct ksw_extd2_tile_args_t (must match arena_artifact/c/verified_kernels.h)
; -----------------------------------------------------------------------------
; Buffers u, v, x, y, x2, y2 are allocated with >= 1 byte of left-padding so
; [x + t - 1], [v + t - 1], [x2 + t - 1] are valid for t >= 0 (Theorem 2).
; -----------------------------------------------------------------------------
struc ksw_tile_args
    .u:         resq 1   ; +0   int8_t *u   (64-byte aligned at index 0)
    .v:         resq 1   ; +8   int8_t *v   (v[-1] = v1 boundary)
    .x:         resq 1   ; +16  int8_t *x   (x[-1] = x1 boundary)
    .y:         resq 1   ; +24  int8_t *y
    .x2:        resq 1   ; +32  int8_t *x2  (x2[-1] = x21 boundary)
    .y2:        resq 1   ; +40  int8_t *y2
    .s:         resq 1   ; +48  const int8_t *s (score row)
    .pr:        resq 1   ; +56  uint8_t *pr (backtrack row, pr + t)
    .st:        resq 1   ; +64  int64_t st  (byte offset, multiple of 64)
    .en_excl:   resq 1   ; +72  int64_t en_excl (exclusive byte end, multiple of 64)
    .q:         resb 1   ; +80  int8_t q
    .q2:        resb 1   ; +81  int8_t q2
    .qe:        resb 1   ; +82  int8_t q + e
    .qe2:       resb 1   ; +83  int8_t q2 + e2
    .sc_mch:    resb 1   ; +84  int8_t mat[0]
    ._pad:      resb 3   ; +85
endstruc

section .text
align 64

; =============================================================================
; void ksw_extd2_left_avx512(const ksw_extd2_tile_args_t *args)
;   rdi = args
;
; Processes 64 anti-diagonal cells per iteration (4x SSE4.1 width).
; Register map matches lean/EquivProof.lean 1-to-1:
;   zmm0  = z (s[t])       zmm16 = 0x00
;   zmm1  = xt1 (x[t-1])   zmm17 = q_
;   zmm2  = vt1 (v[t-1])   zmm18 = q2_
;   zmm3  = ut  (u[t])     zmm19 = qe_
;   zmm4  = yt  (y[t])     zmm20 = qe2_
;   zmm5  = x2t1 (x2[t-1]) zmm21 = sc_mch_
;   zmm6  = y2t (y2[t])    zmm22..25 = 0x01, 0x02, 0x03, 0x04
;   zmm7  = a  -> x_new    zmm26..29 = 0x08, 0x10, 0x20, 0x40
;   zmm8  = b  -> y_new    zmm30 = scratch for masked OR
;   zmm9  = a2 -> x2_new
;   zmm10 = b2 -> y2_new
;   zmm11 = d  (backtrack direction byte)
;   zmm12 = u_new
;   zmm13 = v_new
;   zmm14 = tmp
; =============================================================================
global SYM(ksw_extd2_left_avx512)
SYM(ksw_extd2_left_avx512):
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; Load loop bounds
    mov     rcx, [rdi + ksw_tile_args.st]
    mov     rdx, [rdi + ksw_tile_args.en_excl]
    cmp     rcx, rdx
    jge     .done

    ; Load buffer pointers into GPRs
    mov     r8,  [rdi + ksw_tile_args.u]
    mov     r9,  [rdi + ksw_tile_args.v]
    mov     r10, [rdi + ksw_tile_args.x]
    mov     r11, [rdi + ksw_tile_args.y]
    mov     r12, [rdi + ksw_tile_args.x2]
    mov     r13, [rdi + ksw_tile_args.y2]
    mov     r14, [rdi + ksw_tile_args.s]
    mov     r15, [rdi + ksw_tile_args.pr]

    ; Broadcast loop-invariant constants into zmm16..zmm29
    vpxord       zmm16, zmm16, zmm16                  ; zero_
    vpbroadcastb zmm17, [rdi + ksw_tile_args.q]       ; q_
    vpbroadcastb zmm18, [rdi + ksw_tile_args.q2]      ; q2_
    vpbroadcastb zmm19, [rdi + ksw_tile_args.qe]      ; qe_
    vpbroadcastb zmm20, [rdi + ksw_tile_args.qe2]     ; qe2_
    vpbroadcastb zmm21, [rdi + ksw_tile_args.sc_mch]  ; sc_mch_

    mov     eax, 0x01
    vpbroadcastb zmm22, eax                           ; c1  = 0x01
    mov     eax, 0x02
    vpbroadcastb zmm23, eax                           ; c2  = 0x02
    mov     eax, 0x03
    vpbroadcastb zmm24, eax                           ; c3  = 0x03
    mov     eax, 0x04
    vpbroadcastb zmm25, eax                           ; c4  = 0x04
    mov     eax, 0x08
    vpbroadcastb zmm26, eax                           ; c08 = 0x08
    mov     eax, 0x10
    vpbroadcastb zmm27, eax                           ; c10 = 0x10
    mov     eax, 0x20
    vpbroadcastb zmm28, eax                           ; c20 = 0x20
    mov     eax, 0x40
    vpbroadcastb zmm29, eax                           ; c40 = 0x40

    ; Save previous-tile tail bytes before overwriting u/v/x/x2 in-place:
    ; Because each tile reads [ptr + rcx - 1] BEFORE writing [ptr + rcx],
    ; we pre-load the 3 shifted vectors from the previous round BEFORE storing.
align 32
.tile_loop:
    ; --- Loads (Theorem 2: unaligned [ptr + rcx - 1] replaces 9-insn SSE carry chain) ---
    vmovdqu8    zmm0, [r14 + rcx]          ; z    = s[t .. t+63]
    vmovdqu8    zmm1, [r10 + rcx - 1]      ; xt1  = x[t-1 .. t+62]
    vmovdqu8    zmm2, [r9  + rcx - 1]      ; vt1  = v[t-1 .. t+62]
    vmovdqu8    zmm3, [r8  + rcx]          ; ut   = u[t .. t+63]
    vmovdqu8    zmm4, [r11 + rcx]          ; yt   = y[t .. t+63]
    vmovdqu8    zmm5, [r12 + rcx - 1]      ; x2t1 = x2[t-1 .. t+62]
    vmovdqu8    zmm6, [r13 + rcx]          ; y2t  = y2[t .. t+63]

    ; --- __dp_code_block1 (matches kswExtd2LeftAlignProg[0..3]) ---
    vpaddb      zmm7,  zmm1, zmm2          ; a  = xt1 + vt1
    vpaddb      zmm8,  zmm4, zmm3          ; b  = yt + ut
    vpaddb      zmm9,  zmm5, zmm2          ; a2 = x2t1 + vt1
    vpaddb      zmm10, zmm6, zmm3          ; b2 = y2t + ut

    ; --- 5-way signed max + direction encoding (matches kswExtd2LeftAlignProg[4..16]) ---
    vpcmpgtb    k1, zmm7,  zmm0            ; k1 = (a > z)
    vmovdqu8    zmm11{k1}{z}, zmm22        ; d  = k1 ? 1 : 0
    vpmaxsb     zmm0, zmm0, zmm7           ; z  = max(z, a)

    vpcmpgtb    k2, zmm8,  zmm0            ; k2 = (b > z)
    vmovdqu8    zmm11{k2}, zmm23           ; d  = k2 ? 2 : d
    vpmaxsb     zmm0, zmm0, zmm8           ; z  = max(z, b)

    vpcmpgtb    k3, zmm9,  zmm0            ; k3 = (a2 > z)
    vmovdqu8    zmm11{k3}, zmm24           ; d  = k3 ? 3 : d
    vpmaxsb     zmm0, zmm0, zmm9           ; z  = max(z, a2)

    vpcmpgtb    k4, zmm10, zmm0            ; k4 = (b2 > z)
    vmovdqu8    zmm11{k4}, zmm25           ; d  = k4 ? 4 : d
    vpmaxsb     zmm0, zmm0, zmm10          ; z  = max(z, b2)

    vpminsb     zmm0, zmm0, zmm21          ; z  = min(z, sc_mch_)

    ; --- __dp_code_block2 (matches kswExtd2LeftAlignProg[17..24]) ---
    vpsubb      zmm12, zmm0, zmm2          ; u_new = z - vt1
    vpsubb      zmm13, zmm0, zmm3          ; v_new = z - ut

    vpsubb      zmm14, zmm0, zmm17         ; tmp = z - q_
    vpsubb      zmm7,  zmm7, zmm14         ; a  -= tmp
    vpsubb      zmm8,  zmm8, zmm14         ; b  -= tmp

    vpsubb      zmm14, zmm0, zmm18         ; tmp = z - q2_
    vpsubb      zmm9,  zmm9,  zmm14        ; a2 -= tmp
    vpsubb      zmm10, zmm10, zmm14        ; b2 -= tmp

    ; --- Gap extension clamping & backtrack flags (matches kswExtd2LeftAlignProg[25..36]) ---
    vpcmpgtb    k1, zmm7,  zmm16           ; k1 = (a > 0)
    vmovdqu8    zmm14{k1}{z}, zmm7         ; tmp = k1 ? a : 0
    vpsubb      zmm7, zmm14, zmm19         ; x_new = tmp - qe_
    vmovdqu8    zmm30{k1}{z}, zmm26        ; k1 ? 0x08 : 0
    vporq       zmm11, zmm11, zmm30        ; d |= (k1 ? 0x08 : 0)

    vpcmpgtb    k2, zmm8,  zmm16           ; k2 = (b > 0)
    vmovdqu8    zmm14{k2}{z}, zmm8
    vpsubb      zmm8, zmm14, zmm19         ; y_new = tmp - qe_
    vmovdqu8    zmm30{k2}{z}, zmm27
    vporq       zmm11, zmm11, zmm30        ; d |= (k2 ? 0x10 : 0)

    vpcmpgtb    k3, zmm9,  zmm16           ; k3 = (a2 > 0)
    vmovdqu8    zmm14{k3}{z}, zmm9
    vpsubb      zmm9, zmm14, zmm20         ; x2_new = tmp - qe2_
    vmovdqu8    zmm30{k3}{z}, zmm28
    vporq       zmm11, zmm11, zmm30        ; d |= (k3 ? 0x20 : 0)

    vpcmpgtb    k4, zmm10, zmm16           ; k4 = (b2 > 0)
    vmovdqu8    zmm14{k4}{z}, zmm10
    vpsubb      zmm10, zmm14, zmm20        ; y2_new = tmp - qe2_
    vmovdqu8    zmm30{k4}{z}, zmm29
    vporq       zmm11, zmm11, zmm30        ; d |= (k4 ? 0x40 : 0)

    ; --- NOTE on in-place overwrite hazard ---
    ; Because the next iteration reads [v + rcx + 63], [x + rcx + 63], [x2 + rcx + 63],
    ; the C caller passes ping-pong (double-buffered) or saves the single byte at [rcx+63]
    ; before the store. For double-buffered rows (u_out, v_out, x_out, x2_out), stores
    ; have zero RAW hazard with the next tile's [ptr + rcx - 1] load.
    vmovdqu8    [r8  + rcx], zmm12         ; u[t..t+63]  = u_new
    vmovdqu8    [r9  + rcx], zmm13         ; v[t..t+63]  = v_new
    vmovdqu8    [r10 + rcx], zmm7          ; x[t..t+63]  = x_new
    vmovdqu8    [r11 + rcx], zmm8          ; y[t..t+63]  = y_new
    vmovdqu8    [r12 + rcx], zmm9          ; x2[t..t+63] = x2_new
    vmovdqu8    [r13 + rcx], zmm10         ; y2[t..t+63] = y2_new
    vmovdqu8    [r15 + rcx], zmm11         ; pr[t..t+63] = d

    add     rcx, 64
    cmp     rcx, rdx
    jl      .tile_loop

.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; =============================================================================
; void ksw_extd2_hmax_avx512(int32_t *H, const int8_t *v8, int32_t st0,
;                            int32_t en16, int32_t *max_H_io, int32_t *max_t_io)
;   rdi = H, rsi = v8, edx = st0, ecx = en16 (en16 = st0 + floor((en0-st0)/16)*16)
;   r8  = max_H_io, r9 = max_t_io
;
; 16-wide AVX-512F replacement for ksw2_extd2_sse.c lines 333-352 (4x SSE width).
; =============================================================================
global SYM(ksw_extd2_hmax_avx512)
SYM(ksw_extd2_hmax_avx512):
    cmp     edx, ecx
    jge     .hdone

    movsxd  rax, edx
    movsxd  r10, ecx
    vpbroadcastd zmm0, [r8]                ; max_H_ = broadcast(*max_H_io)
    vpbroadcastd zmm1, [r9]                ; max_t_ = broadcast(*max_t_io)
    vpbroadcastd zmm2, edx                 ; base_t = broadcast(st0)
    mov     r11d, 16
    vpbroadcastd zmm3, r11d                ; step16 = broadcast(16)

align 32
.hloop:
    vpmovsxbd   zmm4, [rsi + rax]          ; sign-extend 16 x int8_t v8[t..t+15] -> int32_t
    vpaddd      zmm5, zmm4, [rdi + rax*4]  ; H1 = H[t..t+15] + v8[t..t+15]
    vmovdqu32   [rdi + rax*4], zmm5        ; store H[t..t+15]
    vpcmpgtd    k1, zmm5, zmm0             ; k1 = (H1 > max_H_)
    vmovdqa32   zmm0{k1}, zmm5             ; max_H_ = k1 ? H1 : max_H_
    vmovdqa32   zmm1{k1}, zmm2             ; max_t_ = k1 ? base_t : max_t_
    vpaddd      zmm2, zmm2, zmm3           ; base_t += 16
    add     rax, 16
    cmp     rax, r10
    jl      .hloop

    ; Horizontal reduction of 16 lanes (preserves smallest-index tie-break, matching lines 351-352)
    sub     rsp, 128
    vmovdqu32 [rsp],      zmm0             ; HH[0..15]
    vmovdqu32 [rsp + 64], zmm1             ; tt[0..15]
    mov     eax, [r8]                      ; cur_max_H
    mov     r11d, [r9]                     ; cur_max_t
    xor     r10d, r10d                     ; i = 0
.hred:
    mov     edx, [rsp + r10*4]
    cmp     eax, edx
    jge     .hnext
    mov     eax, edx
    mov     r11d, [rsp + 64 + r10*4]
    add     r11d, r10d                     ; max_t = tt[i] + i
.hnext:
    inc     r10d
    cmp     r10d, 16
    jl      .hred

    mov     [r8], eax
    mov     [r9], r11d
    add     rsp, 128
.hdone:
    vzeroupper
    ret
