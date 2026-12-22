/* Apply a single 32x32 panel to two consecutive inputs.
   pair_reload and pair_share differ only in the second weight load in dot2.
   System V AMD64: rdi weights, rsi X**, rdx output**, ecx inputs (even),
   r8d blocks, r9d tiles. Positive sizes, 64-byte aligned panels. */
.intel_syntax noprefix
.text

.macro dot2 a,b,offset,j,reload
    vmovdqa ymm12, [rdi + \offset]
    vpsignb ymm13, ymm12, ymm8
    .if \reload
        vmovdqa ymm12, [rdi + \offset]
    .endif
    vpsignb ymm12, ymm12, ymm10
    vpmaddubsw ymm13, ymm9, ymm13
    vpmaddubsw ymm12, ymm11, ymm12
    .if \j == 0
        vpmaddwd ymm\a, ymm13, ymm15
        vpmaddwd ymm\b, ymm12, ymm15
    .else
        vpmaddwd ymm13, ymm13, ymm15
        vpmaddwd ymm12, ymm12, ymm15
        vpaddd ymm\a, ymm\a, ymm13
        vpaddd ymm\b, ymm\b, ymm12
    .endif
.endm

.macro finish2 a,b,offset
    vcvtph2ps ymm10,[rdi + 16*\offset]
    vmulps ymm11,ymm10,ymm8
    vmulps ymm12,ymm10,ymm9
    vcvtdq2ps ymm\a,ymm\a
    vcvtdq2ps ymm\b,ymm\b
    vfmadd213ps ymm\a,ymm11,[rax + r10 + 32*\offset]
    vfmadd213ps ymm\b,ymm12,[rbx + r10 + 32*\offset]
    vmovups [rax + r10 + 32*\offset],ymm\a
    vmovups [rbx + r10 + 32*\offset],ymm\b
.endm

.macro pairs name,reload,lead
.p2align 6
.globl \name
.type \name,@function
\name:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,r8d
    imul r12d,r9d
    imul r12,r12,1088
    add r12,rdi
    shl ecx,3
    shl r8d,2
    xor r10d,r10d
    vpcmpeqw ymm15,ymm15,ymm15
    vpsrlw ymm15,ymm15,15
.Ltile\@:
    xor r11d,r11d
.Lpanel\@:
    .if \lead
        lea r14,[rdi+1088*\lead]
        cmp r14,r12
        cmovae r14,rdi
        .irp line,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
            prefetcht0 [r14 + 64*\line]
        .endr
    .endif
    xor r13d,r13d
.p2align 5
.Lpair\@:
    mov rax,[rsi+r13]
    mov rbx,[rsi+r13+8]
    .irp j,0,1,2,3,4,5,6,7
        vpbroadcastd ymm8, DWORD PTR [rax + 8*r11 + 4*\j]
        vpbroadcastd ymm10,DWORD PTR [rbx + 8*r11 + 4*\j]
        vpabsb ymm9,ymm8
        vpabsb ymm11,ymm10
        dot2 0,4,64+128*\j,\j,\reload
        dot2 1,5,96+128*\j,\j,\reload
        dot2 2,6,128+128*\j,\j,\reload
        dot2 3,7,160+128*\j,\j,\reload
    .endr
    vbroadcastss ymm8,DWORD PTR [rax+r11+3072]
    vbroadcastss ymm9,DWORD PTR [rbx+r11+3072]
    mov rax,[rdx+r13]
    mov rbx,[rdx+r13+8]
    finish2 0,4,0
    finish2 1,5,1
    finish2 2,6,2
    finish2 3,7,3
    add r13d,16
    cmp r13d,ecx
    jb .Lpair\@
    add rdi,1088
    add r11d,4
    cmp r11d,r8d
    jb .Lpanel\@
    add r10d,128
    dec r9d
    jnz .Ltile\@
    vzeroupper
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.size \name,.-\name
.endm
pairs pair_reload,1,4
pairs pair_share,0,4
pairs pair_plain,0,0
.section .note.GNU-stack,"",@progbits
