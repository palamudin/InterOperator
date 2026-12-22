/* x86-64 System V ABI, single-thread K=1024 matrix-vector kernels.
   rdi = row data, rsi = input, rdx = results, ecx = positive row count.
   All arrays are 64-byte aligned. The caller pads the matrix for lookahead. */
.intel_syntax noprefix
.text
.macro start name
    .p2align 6
    .globl \name
    .type \name, @function
\name:
.endm
.macro finish name
    vzeroupper
    ret
    .size \name, .-\name
.endm
.macro clear
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    xor eax, eax
.endm
/* Keep this identical in both versions, including the adds of zero in
   the one-chain control. Only the destination registers of the FMAs change. */
.macro store_sum
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm4, ymm0, 1
    vaddps xmm0, xmm0, xmm4
    vshufps xmm4, xmm0, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm4
    vshufps xmm4, xmm0, xmm0, 0xb1
    vaddss xmm0, xmm0, xmm4
    vmovss DWORD PTR [rdx], xmm0
    add rdx, 4
.endm

/* Plain FP32 baseline. The four products have independent inputs. */
.macro fp_kernel name, b, c, d
    start \name
.Lrow\@:
    clear
    .p2align 5
.Lwork\@:
    vmovaps ymm4, [rsi+rax]
    vmovaps ymm5, [rsi+rax+32]
    vmovaps ymm6, [rsi+rax+64]
    vmovaps ymm7, [rsi+rax+96]
    vfmadd231ps ymm0, ymm4, [rdi+rax]
    vfmadd231ps \b,   ymm5, [rdi+rax+32]
    vfmadd231ps \c,   ymm6, [rdi+rax+64]
    vfmadd231ps \d,   ymm7, [rdi+rax+96]
    add eax, 128
    cmp eax, 4096
    jne .Lwork\@
    store_sum
    add rdi, 4096
    dec ecx
    jnz .Lrow\@
    finish \name
.endm
fp_kernel fp1, ymm0, ymm0, ymm0
fp_kernel fp4, ymm1, ymm2, ymm3

/* Signed 8-bit dot product with per-block scales. weights exclude -128.
   Use abs(x) * sign(x,w) to feed AVX2's unsigned-by-signed byte multiply.
   With |w| <= 127 and |x| <= 127, no pair reaches saturation. */
.macro block off, lane, dst
    vmovdqa ymm5, [rsi+rax+\off]
    vmovdqa ymm6, [rdi+rax+\off]
    vpabsb ymm7, ymm5
    vpsignb ymm6, ymm6, ymm5
    vpmaddubsw ymm7, ymm7, ymm6
    vpmaddwd ymm7, ymm7, ymm15
    vcvtdq2ps ymm7, ymm7
    vpermilps ymm9, ymm8, \lane
    vfmadd231ps \dst, ymm7, ymm9
.endm
.macro q_kernel name, b, c, d, ahead
    start \name
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
.Lrow\@:
    clear
    xor r8d, r8d
    .if \ahead < 0
       /* Negative parameters give the number of rows of scale lookahead. */
       prefetcht0 [rdi+1024-(1088*\ahead)]
    .endif
    .p2align 5
.Lwork\@:
    .if \ahead > 0
       prefetcht0 [rdi+rax+\ahead]
       prefetcht0 [rdi+rax+\ahead+64]
    .endif
    vcvtph2ps xmm8, QWORD PTR [rdi+r8+1024]
    vmulps xmm8, xmm8, [rsi+r8*2+1024]
    vinsertf128 ymm8, ymm8, xmm8, 1
    block 0,    0, ymm0
    block 32,  85, \b
    block 64, 170, \c
    block 96, 255, \d
    add r8d, 8
    add eax, 128
    cmp eax, 1024
    jne .Lwork\@
    store_sum
    add rdi, 1088
    dec ecx
    jnz .Lrow\@
    finish \name
.endm
q_kernel q1,  ymm0, ymm0, ymm0,    0
q_kernel q4,  ymm1, ymm2, ymm3,    0
q_kernel q1p, ymm0, ymm0, ymm0, 1024
q_kernel q4p, ymm1, ymm2, ymm3, 1024
#ifdef TUNE
q_kernel q4d256,  ymm1, ymm2, ymm3,  256
q_kernel q4d512,  ymm1, ymm2, ymm3,  512
q_kernel q4d1088, ymm1, ymm2, ymm3, 1088
q_kernel q4d2048, ymm1, ymm2, ymm3, 2048
q_kernel q4d4096, ymm1, ymm2, ymm3, 4096
q_kernel q4d8192, ymm1, ymm2, ymm3, 8192
q_kernel q4s1, ymm1, ymm2, ymm3, -1
q_kernel q4s2, ymm1, ymm2, ymm3, -2
q_kernel q4s4, ymm1, ymm2, ymm3, -4
q_kernel q4s8, ymm1, ymm2, ymm3, -8
#endif

.section .note.GNU-stack,"",@progbits
