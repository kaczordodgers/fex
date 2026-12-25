// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace FEXCore::IR;

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i64Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i64Bit) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, Size);
}

struct LoopTestResult {
  uint32_t BlocksBefore = 0;
  uint32_t BlocksAfter = 0;
  fextl::vector<IROps> GuardOps;
  fextl::vector<IROps> UnrolledOps;
  fextl::vector<IROps> EpilogueOps;
  bool CondSubHasInlineConst = false;
  bool CondSubHasMaterializedConst = false;

  bool WasUnrolled() const {
    return BlocksAfter == BlocksBefore + 2;
  }

  static size_t Count(const fextl::vector<IROps>& Ops, IROps Op) {
    return static_cast<size_t>(std::count(Ops.begin(), Ops.end(), Op));
  }
};

struct LoopRunOptions {
  bool APFLG = false;
  bool RunRFCE = false;
  uint32_t LoopGuestOffset = 0x10;
};

template<typename BuildBodyFn>
LoopTestResult RunOnLoop(BuildBodyFn&& BuildLoopBody, LoopRunOptions Opts = {}) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
  auto Preheader = IREmit.CreateCodeNode(/*EntryPoint=*/true, 0);
  auto Loop = IREmit.CreateCodeNode(/*EntryPoint=*/false, Opts.LoopGuestOffset);
  auto Exit = IREmit.CreateCodeNode(/*EntryPoint=*/false, 0x80);

  Header.first->Blocks = IREmit.WrapNode(Preheader);
  IREmit.LinkCodeBlocks(Preheader, Loop);
  IREmit.LinkCodeBlocks(Loop, Exit);

  IREmit.SetCurrentCodeBlock(Preheader);
  IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Preheader.first->Begin));
  IREmit._Jump(Loop);

  IREmit.SetCurrentCodeBlock(Loop);
  IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
  BuildLoopBody(IREmit, Loop.Node, Exit.Node);

  IREmit.SetCurrentCodeBlock(Exit);
  IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x80), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  LoopTestResult Res {};
  Res.BlocksBefore = IREmit.ViewIR().GetHeader()->BlockCount;

  CreateLoopUnrollPass(Opts.APFLG)->Run(&IREmit);
  if (Opts.RunRFCE) {
    CreateDeadFlagCalculationEliminination(Opts.APFLG)->Run(&IREmit);
  }

  // Always verify full IR validity (use counts, block-local SSA, valid jump targets).
  Validation::CreateIRValidation()->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  Res.BlocksAfter = IR.GetHeader()->BlockCount;

  fextl::vector<Ref> Blocks;
  for (auto [BlockNode, _] : IR.GetBlocks()) {
    Blocks.push_back(BlockNode);
  }

  auto CollectOps = [&](Ref BlockNode, fextl::vector<IROps>& Out) {
    for (auto [Node, IROp] : IR.GetCode(BlockNode)) {
      Out.push_back(IROp->Op);
      if (IROp->Op == OP_CONDSUBNZCV) {
        const auto* CS = IROp->C<IROp_CondSubNZCV>();
        const auto Src2Op = IR.GetOp<IROp_Header>(CS->Src2)->Op;
        if (Src2Op == OP_INLINECONSTANT) {
          Res.CondSubHasInlineConst = true;
        } else if (Src2Op == OP_CONSTANT) {
          Res.CondSubHasMaterializedConst = true;
        }
      }
    }
  };

  if (Blocks.size() == 5) {
    // Preheader -> Guard -> Unrolled -> Epilogue -> Exit
    CollectOps(Blocks[1], Res.GuardOps);
    CollectOps(Blocks[2], Res.UnrolledOps);
    CollectOps(Blocks[3], Res.EpilogueOps);
  } else if (Blocks.size() == 3) {
    CollectOps(Blocks[1], Res.EpilogueOps);
  }

  return Res;
}
} // namespace

TEST_CASE("LoopUnroll IR - countdown dec rcx; jnz with flag-killing body") {
  const auto Res = RunOnLoop(
    [](IREmitter& IREmit, Ref Loop, Ref Exit) {
      IREmit._GuestOpcode(0x10);
      Ref Acc = LoadGPR(IREmit, 0);
      Ref One = IREmit._InlineConstant(1);
      Ref NewAcc = IREmit._AddWithFlags(OpSize::i64Bit, Acc, One);
      IREmit._StorePF(NewAcc, OpSize::i64Bit);
      IREmit._StoreAF(NewAcc, OpSize::i64Bit);
      StoreGPR(IREmit, 0, NewAcc);

      IREmit._GuestOpcode(0x14);
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, One);
      IREmit._StorePF(NewIV, OpSize::i64Bit);
      IREmit._StoreAF(NewIV, OpSize::i64Bit);
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      StoreGPR(IREmit, 1, NewIV);

      IREmit._GuestOpcode(0x17);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    },
    {.RunRFCE = true});

  REQUIRE(Res.WasUnrolled());
  CHECK(LoopTestResult::Count(Res.GuardOps, OP_SUBNZCV) == 1);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_SUBNZCV) == 1);
  // RFCE strips dead flag writes and RmifNZCV in both Iter 1 and Iter 2 of Unrolled.
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_RMIFNZCV) == 0);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_STOREPF) == 0);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_STOREAF) == 0);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADDWITHFLAGS) == 0);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_SUBWITHFLAGS) == 0);
}

TEST_CASE("LoopUnroll IR - countdown dec rcx; jnz preserving CF uses zero-flag-clobber Lshr") {
  const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
    IREmit._GuestOpcode(0x10);
    Ref OldNZCV = IREmit._LoadNZCV();
    Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
    Ref IV = LoadGPR(IREmit, 1);
    Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
    IREmit._RmifNZCV(SavedCF, 0, 0b0010);
    StoreGPR(IREmit, 1, NewIV);
    IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
  });

  REQUIRE(Res.WasUnrolled());
  CHECK(LoopTestResult::Count(Res.GuardOps, OP_LSHR) == 1);
  CHECK(LoopTestResult::Count(Res.GuardOps, OP_SUBNZCV) == 0);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_LSHR) == 1);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_SUBNZCV) == 0);
}

TEST_CASE("LoopUnroll IR - count-up inc rcx; jnz uses AddNZCV") {
  const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
    Ref Acc = LoadGPR(IREmit, 0);
    StoreGPR(IREmit, 0, IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(3)));
    Ref IV = LoadGPR(IREmit, 1);
    Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 1, NewIV);
    IREmit._CarryInvert();
    IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
  });

  REQUIRE(Res.WasUnrolled());
  CHECK(LoopTestResult::Count(Res.GuardOps, OP_ADDNZCV) == 1);
  CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADDNZCV) == 1);
}

TEST_CASE("LoopUnroll IR - register bound with Step=4 uses inline ccmp; Step=32 materializes constant") {
  SECTION("Step=4 -> 2*Step=8 <= 31 uses InlineConstant") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(4));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    CHECK(Res.CondSubHasInlineConst);
    CHECK_FALSE(Res.CondSubHasMaterializedConst);
  }

  SECTION("Step=32 -> 2*Step=64 > 31 materializes OP_CONSTANT for ccmp") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(32));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    CHECK_FALSE(Res.CondSubHasInlineConst);
    CHECK(Res.CondSubHasMaterializedConst);
  }
}

TEST_CASE("LoopUnroll IR - swapped compare, negative signed constant bound, and test iv, iv") {
  SECTION("Swapped cmp Bound, IV with UGT -> count-up") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, Bound, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::UGT, OpSize::i64Bit, true);
    });
    CHECK(Res.WasUnrolled());
  }

  SECTION("Negative signed constant bound lowered to AddWithFlags(NewIV, +K)") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      // Equivalent to `cmp ecx, -10; jl loop` lowered via SubWithFlags(ecx, -10) -> AddWithFlags(ecx, 10).
      IREmit._AddWithFlags(OpSize::i32Bit, NewIV, IREmit._InlineConstant(10));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SLT, OpSize::i32Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    // Limit = -10 - 2 = -12 -> uses AddNZCV(IV, 12).
    CHECK(LoopTestResult::Count(Res.GuardOps, OP_ADDNZCV) == 1);
  }

  SECTION("sub iv, 4; test iv, iv; jg loop") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(4));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._AndWithFlags(OpSize::i64Bit, NewIV, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SGT, OpSize::i64Bit, true);
    });
    CHECK(Res.WasUnrolled());
  }
}

TEST_CASE("LoopUnroll IR - APFLG mode kills all 6 flags on AddWithFlags") {
  const auto Res = RunOnLoop(
    [](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 0, IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1)));
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    },
    {.APFLG = true, .RunRFCE = true});

  REQUIRE(Res.WasUnrolled());
  CHECK(LoopTestResult::Count(Res.GuardOps, OP_SUBNZCV) == 1);
}

TEST_CASE("LoopUnroll IR - negative safety filters") {
  SECTION("GuestEntryOffset == 0 (internal/entry loop) is rejected") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.LoopGuestOffset = 0});
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Step > 1 with NEQ is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(2));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Modified Bound register is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      StoreGPR(IREmit, 2, IREmit._Sub(OpSize::i64Bit, Bound, IREmit._InlineConstant(1)));
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Atomic op in body is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Addr = LoadGPR(IREmit, 0);
      IREmit._AtomicFetchAdd(OpSize::i64Bit, IREmit._InlineConstant(1), Addr);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Fence in body is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      IREmit._Fence(FenceType::LoadStore);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("ValidateCode (inline SMC check) in body is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      IREmit._ValidateCode(0x10, 4, 0x12345678, IREmit.Invalid());
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("x87 op in body is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      IREmit._F80Add(V, V);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Large body (> 40 effective IR ops) is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      for (int i = 0; i < 42; ++i) {
        Acc = IREmit._Add(OpSize::i64Bit, Acc, IREmit._InlineConstant(1));
      }
      StoreGPR(IREmit, 0, Acc);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Body with > 16 guest opcodes is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      for (uint64_t i = 0; i < 17; ++i) {
        IREmit._GuestOpcode(0x10 + i * 2);
      }
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Relational branch directly on sub iv, 1 without separate cmp is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SGT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Compare using pre-update IV before IV update is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      IREmit._SubWithFlags(OpSize::i64Bit, IV, Bound);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Mismatched IV update width (32-bit) vs compare width (64-bit) is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Counting away from bound (add + UGT) is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::UGT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("IV written twice is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Mid = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, Mid);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, Mid, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Constant bound too small for 2*Step (unsigned Bound=2, Step=1, ULT) is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(2));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Signed constant bound at INT32_MIN underflow is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i32Bit, NewIV, IREmit._Constant(static_cast<uint32_t>(std::numeric_limits<int32_t>::min())));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SLT, OpSize::i32Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }
}
