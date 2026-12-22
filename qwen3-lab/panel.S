/* Single-token, 32-output Q8 microkernel. System V AMD64, Intel syntax.
   rdi panels, rsi activation X, rdx output, ecx blocks per output tile,
   r8d tiles in this shard, r9 options {lead_bytes, add, continuation}.
   Each 1,088-byte panel is one scale line followed by 8 x 128 B groups.
   Four FP32 sums and four INT32 sums stay resident in vector registers. */
.intel_syntax noprefix
.text

/* One dword of signed activation codes, replicated to eight SIMD lanes. */
.macro group j, kind
    vpbroadcastd ymm8, DWORD PTR [rsi + rax*8 + 4*\j]
    vpabsb ymm9, ymm8
    .if \kind == 1
        prefetcht0 [r12 + 64  + 128*\j]
        prefetcht0 [r12 + 128 + 128*\j]
    .elseif \kind == 2
        prefetcht1 [r12 + 64  + 128*\j]
        prefetcht1 [r12 + 128 + 128*\j]
    .elseif \kind == 3
        prefetchnta [r12 + 64  + 128*\j]
        prefetchnta [r12 + 128 + 128*\j]
    .endif
    vmovdqa ymm10, [rdi+64 +128*\j]
    vmovdqa ymm11, [rdi+96 +128*\j]
    vmovdqa ymm12, [rdi+128+128*\j]
    vmovdqa ymm13, [rdi+160+128*\j]
    .irp v,10,11,12,13
        vpsignb ymm\v, ymm\v, ymm8
    .endr
    .irp v,10,11,12,13
        vpmaddubsw ymm\v, ymm9, ymm\v
    .endr
    .irp v,10,11,12,13
        vpmaddwd ymm\v, ymm\v, ymm15
    .endr
    .if \j == 0
        vmovdqa ymm4, ymm10
        vmovdqa ymm5, ymm11
        vmovdqa ymm6, ymm12
        vmovdqa ymm7, ymm13
    .else
        vpaddd ymm4, ymm4, ymm10
        vpaddd ymm5, ymm5, ymm11
        vpaddd ymm6, ymm6, ymm12
        vpaddd ymm7, ymm7, ymm13
    .endif
.endm

.macro generate name, kind
.p2align 6
.globl \name
.type \name,@function
\name:
    test r8d, r8d
    jz .Lempty\@
    push rbx
    push r12
    push r13
    mov r13d, [r9 + 4]
    .if \kind
        /* Reach the end of the shard, then transfer the outstanding
           lookahead to its successor or to the current panel. */
        mov ebx, [r9]
        mov r10d, ecx
        imul r10d, r8d
        imul r10, r10, 1088
        add r10, rdi
        mov r11, [r9+8]
        test r11, r11
        jnz .Lcarry\@
        mov r11, r10
        sub r11, rbx
.Lcarry\@:
        sub r11, r10
    .endif
    shl ecx,2
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
.Ltile\@:
    xor eax,eax
    test r13d,r13d
    jnz .Lresume\@
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    jmp .Lpanel\@
.Lresume\@:
    vmovups ymm0, [rdx]
    vmovups ymm1, [rdx+32]
    vmovups ymm2, [rdx+64]
    vmovups ymm3, [rdx+96]
.p2align 5
.Lpanel\@:
    .if \kind
        lea r12, [rdi+rbx]
        lea r9, [r12+r11]
        cmp r12,r10
        cmovae r12,r9
        prefetcht0 [r12]
    .endif
    .irp j,0,1,2,3,4,5,6,7
        group \j,\kind
    .endr
    vbroadcastss ymm14, DWORD PTR [rsi+rax+3072]
    vcvtph2ps ymm10, [rdi]
    vcvtph2ps ymm11, [rdi+16]
    vcvtph2ps ymm12, [rdi+32]
    vcvtph2ps ymm13, [rdi+48]
    .irp v,4,5,6,7
        vcvtdq2ps ymm\v, ymm\v
    .endr
    .irp v,10,11,12,13
        vmulps ymm\v, ymm\v, ymm14
    .endr
    vfmadd231ps ymm0, ymm4, ymm10
    vfmadd231ps ymm1, ymm5, ymm11
    vfmadd231ps ymm2, ymm6, ymm12
    vfmadd231ps ymm3, ymm7, ymm13
    add rdi,1088
    add eax,4
    cmp eax,ecx
    jb .Lpanel\@
    vmovups [rdx], ymm0
    vmovups [rdx+32], ymm1
    vmovups [rdx+64], ymm2
    vmovups [rdx+96], ymm3
    add rdx,128
    dec r8d
    jnz .Ltile\@
    vzeroupper
    pop r13
    pop r12
    pop rbx
.Lempty\@:
    ret
.size \name,.-\name
.endm

generate panel_plain, 0
generate panel_t0, 1
generate panel_t1, 2
generate panel_nta, 3
generate panel_scale, 4
.section .note.GNU-stack,"",@progbits
