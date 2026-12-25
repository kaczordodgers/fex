%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0xd4ff"
  }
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
; 10^18 - 1
test_value 8, NEAREST, 0xDE0B6B3A763FFFF0, 0x403A, 0x9999999999999999, 0x0099
; -(10^18 - 1)
test_value 9, NEAREST, 0xDE0B6B3A763FFFF0, 0xC03A, 0x9999999999999999, 0x8099
; 10^18 - 0.5, rounded to 10^18
test_value 10, NEAREST, 0xDE0B6B3A763FFFF8, 0x403A, INDEFINITE
; 10^18 - 0.5, rounded to 10^18 - 1
test_value 11, TRUNCATE, 0xDE0B6B3A763FFFF8, 0x403A, 0x9999999999999999, 0x0099
; -(10^18 - 0.5), rounded to -10^18
test_value 12, DOWN, 0xDE0B6B3A763FFFF8, 0xC03A, INDEFINITE
; -(10^18 - 0.5), rounded to -(10^18 - 1)
test_value 13, UP, 0xDE0B6B3A763FFFF8, 0xC03A, 0x9999999999999999, 0x8099
; Unnormal, would be 2
test_value 14, NEAREST, 0x4000000000000000, 0x4001, INDEFINITE
; Pseudo-infinity
test_value 15, NEAREST, 0x0000000000000000, 0x7FFF, INDEFINITE
; Pseudo-denormal, a valid operand
test_value 16, NEAREST, 0x8000000000000000, 0x0000, 0x0000000000000000, 0x0000

mov eax, edx
hlt
