%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0xff"
  },
  "Env": { "FEX_X87REDUCEDPRECISION" : "1" }
}
%endif

; FBSTP of a value that has no encoding in 18 decimal digits is an invalid operation and stores the packed BCD indefinite.
; RAX: One bit for each wrong result
; RBX: One bit for each value that sets IE

; The data isn't next to the code: a block that writes to its own page can lose x87 values.
mov rdi, 0xe0000000

; Tests one value
; %1: Bit number
; %2: Control word
; %3: Significand
; %4: Sign and exponent
; %5: Expected bits [63:0]
; %6: Expected bits [79:64]
%macro test_value 6
  fninit
  mov word [rdi], %2
  fldcw [rdi]
  mov rcx, %3
  mov [rdi + 16], rcx
  mov word [rdi + 24], %4
  fld tword [rdi + 16]
  fnclex
  fbstp [rdi + 32]
  fnstsw ax
  and eax, 1
  shl eax, %1
  or ebx, eax

  mov rcx, %5
  cmp [rdi + 32], rcx
  setne al
  cmp word [rdi + 40], %6
  setne cl
  or al, cl
  movzx eax, al
  shl eax, %1
  or edx, eax
%endmacro

%define NEAREST 0x037F
%define DOWN 0x077F
%define UP 0x0B7F
%define TRUNCATE 0x0F7F
%define INDEFINITE 0xC000000000000000, 0xFFFF

xor ebx, ebx
xor edx, edx

; 10^18
test_value 0, NEAREST, 0xDE0B6B3A76400000, 0x403A, INDEFINITE
; -10^18
test_value 1, NEAREST, 0xDE0B6B3A76400000, 0xC03A, INDEFINITE
; 2^63
test_value 2, NEAREST, 0x8000000000000000, 0x403E, INDEFINITE
; -2^63
test_value 3, NEAREST, 0x8000000000000000, 0xC03E, INDEFINITE
; +inf
test_value 4, NEAREST, 0x8000000000000000, 0x7FFF, INDEFINITE
; -inf
test_value 5, NEAREST, 0x8000000000000000, 0xFFFF, INDEFINITE
; QNaN
test_value 6, NEAREST, 0xC000000000000000, 0x7FFF, INDEFINITE
; -QNaN
test_value 7, NEAREST, 0xC000000000000000, 0xFFFF, INDEFINITE
; 10^18 - 128, the largest double below 10^18
test_value 8, NEAREST, 0xDE0B6B3A763FF800, 0x403A, 0x9999999999999872, 0x0099

mov eax, edx
hlt
