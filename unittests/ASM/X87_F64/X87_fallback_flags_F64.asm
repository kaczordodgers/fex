%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0x0"
  },
  "Env": { "FEX_X87REDUCEDPRECISION" : "1" }
}
%endif

; x87 arithmetic doesn't change EFLAGS. With reduced precision these instructions have a fast path and a fallback for the values
; that it can't do. Both have to keep the flags.
; RAX: a bit for each instruction that changed a flag that was set
; RBX: a bit for each instruction that changed a flag that was clear

%define FLAGS 0x8d5 ; OF, SF, ZF, AF, PF, CF

; check <bit>, <st1>, <st0>, <instruction>
%macro check 4+
%assign value 0
%rep 2
  fninit
  fld qword [rel %2]
  fld qword [rel %3]
  push value
  popfq
  %4
  pushfq
  pop rcx
  and ecx, FLAGS
  xor ecx, value
  neg ecx
  sbb ecx, ecx
  and ecx, 1 << %1
%if value == 0
  or ebx, ecx
%else
  or eax, ecx
%endif
%assign value FLAGS
%endrep
%endmacro

mov rsp, 0xe0001000
xor eax, eax
xor ebx, ebx

; Fast path
check 0, .one, .three, fsin
check 1, .one, .three, fcos
check 2, .one, .three, fsincos
check 3, .one, .three, fptan
check 4, .two, .three, fscale
check 5, .one, .half, f2xm1
check 6, .two, .three_quarters, fprem
check 7, .two, .three_quarters, fprem1

; Fallback
check 8, .one, .large, fsin
check 9, .one, .large, fcos
check 10, .one, .large, fsincos
check 11, .one, .large, fptan
check 12, .small_exponent, .three, fscale
check 13, .one, .inf, f2xm1
check 14, .one, .large_quotient, fprem
check 15, .two, .three, fprem1

hlt

align 4096
.half: dq 0.5
.three_quarters: dq 0.75
.one: dq 1.0
.two: dq 2.0
.three: dq 3.0
.large: dq 8388608.0 ; 2^23
.small_exponent: dq -1030.0
.large_quotient: dq 18014398509481984.0 ; 2^54
.inf: dq 0x7ff0000000000000
