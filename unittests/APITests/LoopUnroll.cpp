// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/IR/PassManager.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
constexpr uint64_t EFLAGS_ARITH_MASK = 0x8D5ULL; // CF | PF | AF | ZF | SF | OF

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

// Portable low-32-bit allocation for 32-bit x86 guest tests (avoids non-portable MAP_32BIT on AArch64).
void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint < 0x7000'0000ULL; Hint += 0x0100'0000ULL) {
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct ExecStats {
  uint64_t Instructions = 0;
  uint64_t TakenBranches = 0;
};

struct RegState {
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RDX = 0;
  uint64_t RBX = 0;
  uint64_t RDI = 0;
  uint64_t RSI = 0;
};

struct FaultCaptureResult {
  bool Faulted = false;
  uint64_t FaultHostPC = 0;
  uint64_t RestoredRIP = 0;
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RDI = 0;
};

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
sigjmp_buf g_FaultJmp;
volatile sig_atomic_t g_InFaultTest = 0;
uint64_t g_FaultHostPC = 0;
std::array<uint64_t, 31> g_FaultRegs {};
#ifdef VIXL_SIMULATOR
vixl::aarch64::Simulator* g_ActiveSim = nullptr;
#endif

void TestSigSegvHandler(int, siginfo_t*, void* UContext) {
  if (!g_InFaultTest) {
    ::_exit(139);
  }
#ifdef VIXL_SIMULATOR
  if (g_ActiveSim) {
    g_FaultHostPC = reinterpret_cast<uint64_t>(g_ActiveSim->ReadPc());
    for (unsigned r = 0; r < 31; ++r) {
      g_FaultRegs[r] = static_cast<uint64_t>(g_ActiveSim->ReadXRegister(r));
    }
  }
#elif defined(ARCHITECTURE_arm64) && defined(__linux__)
  const auto* UC = static_cast<const ucontext_t*>(UContext);
  g_FaultHostPC = UC->uc_mcontext.pc;
  for (unsigned r = 0; r < 31; ++r) {
    g_FaultRegs[r] = UC->uc_mcontext.regs[r];
  }
#else
  (void)UContext;
#endif
  g_InFaultTest = 0;
  ::siglongjmp(g_FaultJmp, 1);
}
#endif

struct LoopExecEnv {
  bool Is64Bit = true;
  bool DisableOpts = false;
  size_t PageSize = 4096;
  uint64_t SentinelStopRIP = 0;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  // Layout of Mem:
  //   [0 * PageSize]: CodePage (RW)
  //   [1 * PageSize]: StackPage (RW)
  //   [2 * PageSize]: ArrayPage (RW)
  //   [3 * PageSize]: GuardPage (PROT_NONE, immediately following ArrayPage)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit LoopExecEnv(bool Is64BitMode = true, bool O0 = false, bool SupportsAPFLG = false)
    : Is64Bit(Is64BitMode)
    , DisableOpts(O0) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 4;
    SentinelStopRIP = Is64Bit ? 0x0000'DEAD'BEEF'0000ULL : 0x0000'0000'00FE'E000ULL;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, O0 ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAPFLG = SupportsAPFLG;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Is64Bit) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    } else {
      Mem = static_cast<uint8_t*>(AllocLow32(TotalMemSize));
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);
    REQUIRE(::mprotect(Mem + PageSize * 3, PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~LoopExecEnv() {
    if (Mem && Mem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      } else {
        ::munmap(Mem, TotalMemSize);
      }
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* ArrayPage() const {
    return Mem + PageSize * 2;
  }

  uint8_t* GuardPage() const {
    return Mem + PageSize * 3;
  }

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 128);
    if (CodeCursor + 128 > PageSize) {
      CTX->ClearCodeCache(Thread);
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 128;
    std::memset(Dst, 0xCC, 128);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint32_t GetIRBlockCount(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->GenerateIR(Thread, RIP, false, 256);
    REQUIRE(Res.IRView.has_value());
    const uint32_t Blocks = Res.IRView->GetHeader()->BlockCount;
    Thread->OpDispatcher->DelayedDisownBuffer();
    return Blocks;
  }

  RegState Execute(uint64_t GuestRIP, const RegState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));

    const uint64_t SP = StackPtr();
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.rip = GuestRIP;

    CTX->ExecuteThread(Thread);

    RegState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX];
    Out.RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    return Out;
  }

#ifdef VIXL_SIMULATOR
  ExecStats ExecuteAndCountSim(const fextl::vector<uint8_t>& Bytes, const RegState& In, RegState& Out) {
    const uint64_t GuestRIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 256, false, false);
    auto Compiled = Impl()->CompileCode(Thread, GuestRIP, 256);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
    void* HostEntry = nullptr;
    for (const auto& [EntryGuest, EntryHost] : Compiled.CompiledCode.EntryPoints) {
      if (EntryGuest == GuestRIP) {
        HostEntry = EntryHost;
        break;
      }
    }
    REQUIRE(HostEntry != nullptr);
    const uint64_t HostBegin = reinterpret_cast<uint64_t>(HostEntry);
    const uint64_t HostEnd = reinterpret_cast<uint64_t>(Compiled.CompiledCode.BlockBegin) + Compiled.CompiledCode.Size;
    Thread->LookupCache->AddBlockMapping(Thread, GuestRIP, {}, HostEntry);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    const uint64_t SP = StackPtr();
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.rip = GuestRIP;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    Sim.DisableGCSCheck();
    Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    Sim.WriteXRegister(30, reinterpret_cast<int64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(SigCfg.DispatcherBegin));

    ExecStats Stats {};
    while (!Sim.IsSimulationFinished()) {
      const uint64_t PC = reinterpret_cast<uint64_t>(Sim.ReadPc());
      Sim.ExecuteInstruction();
      const uint64_t NextPC = reinterpret_cast<uint64_t>(Sim.ReadPc());
      if (PC >= HostBegin && PC < HostEnd) {
        ++Stats.Instructions;
        if (NextPC != PC + 4) {
          ++Stats.TakenBranches;
        }
      }
    }

    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX];
    Out.RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    return Stats;
  }
#endif

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCaptureResult ExecuteExpectingSegfault(uint64_t GuestRIP, const RegState& In) {
    // Compile ahead of time so LookupCache holds the block and DebugData is registered for RestoreRIPFromHostPC.
    CTX->CompileRIP(Thread, GuestRIP);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.rip = GuestRIP;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();

    struct sigaction SA {};
    struct sigaction OldSA {};
    SA.sa_sigaction = TestSigSegvHandler;
    SA.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&SA.sa_mask);
    REQUIRE(::sigaction(SIGSEGV, &SA, &OldSA) == 0);

    FaultCaptureResult Res {};
    g_FaultHostPC = 0;
    g_FaultRegs.fill(0);

    if (::sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
#ifdef VIXL_SIMULATOR
      vixl::aarch64::Decoder Decoder;
      vixl::aarch64::Simulator Sim(&Decoder);
      Sim.DisableGCSCheck();
      g_ActiveSim = &Sim;
      Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
      Sim.WriteXRegister(1, 0);
      Sim.WriteXRegister(30, reinterpret_cast<int64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(SigCfg.DispatcherBegin));
      g_ActiveSim = nullptr;
#else
      CTX->ExecuteThread(Thread);
#endif
      g_InFaultTest = 0;
    } else {
#ifdef VIXL_SIMULATOR
      g_ActiveSim = nullptr;
#endif
      Res.Faulted = true;
      Res.FaultHostPC = g_FaultHostPC;
      Res.RestoredRIP = CTX->RestoreRIPFromHostPC(Thread, g_FaultHostPC);
      auto ReadGuestGPR = [&](uint32_t GuestReg) -> uint64_t {
        if (GuestReg < SigCfg.SRAGPRCount) {
          return g_FaultRegs[SigCfg.SRAGPRMapping[GuestReg]];
        }
        return Frame->State.gregs[GuestReg];
      };
      Res.RAX = ReadGuestGPR(FEXCore::X86State::REG_RAX);
      Res.RCX = ReadGuestGPR(FEXCore::X86State::REG_RCX);
      Res.RDI = ReadGuestGPR(FEXCore::X86State::REG_RDI);
    }

    REQUIRE(::sigaction(SIGSEGV, &OldSA, nullptr) == 0);
    return Res;
  }
#endif
};

fextl::vector<uint8_t> WithInitialCF(fextl::vector<uint8_t> Bytes, bool SetCF) {
  REQUIRE(!Bytes.empty());
  Bytes[0] = SetCF ? 0xF9 : 0xF8; // stc vs clc
  return Bytes;
}

void CheckEquivalence(const RegState& Opt, const RegState& Base, bool Is64Bit) {
  const uint64_t Mask = Is64Bit ? ~0ULL : 0xFFFF'FFFFULL;
  CHECK((Opt.RAX & Mask) == (Base.RAX & Mask));
  CHECK((Opt.RCX & Mask) == (Base.RCX & Mask));
  CHECK((Opt.RDX & Mask) == (Base.RDX & Mask));
  CHECK((Opt.RDI & Mask) == (Base.RDI & Mask));
  CHECK((Opt.RSI & Mask) == (Base.RSI & Mask));
  CHECK((Opt.RBX & EFLAGS_ARITH_MASK) == (Base.RBX & EFLAGS_ARITH_MASK));
}

// Assemble-verified x86-64 snippets (all start with 0xF8 `clc` as preheader).
const fextl::vector<uint8_t> X64_DEC_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC_PRESERVE_CF {0xF8, 0x4C, 0x8B, 0x07, 0x4A, 0x8D, 0x04, 0x00, 0x48, 0x8D,
                                                  0x7F, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48,
                                           0x83, 0xE9, 0x01, 0x75, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC32_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0xFF, 0xC9, 0x75, 0xF5, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_INC_JNZ {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0xFF, 0xC1, 0x75, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JB {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                              0x48, 0x39, 0xD1, 0x72, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JBE {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                               0x48, 0x39, 0xD1, 0x76, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JL {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                              0x48, 0x39, 0xD1, 0x7C, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JLE {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                               0x48, 0x39, 0xD1, 0x7E, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JNE {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                               0x48, 0x39, 0xD1, 0x75, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD4_CMP100_JB {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x04, 0x48,
                                                 0x83, 0xF9, 0x64, 0x72, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD32_CMP1024_JB {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x81,
                                                   0xF9, 0x00, 0x04, 0x00, 0x00, 0x72, 0xF0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SWAPPED_CMP_JA {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x01,
                                                 0x48, 0x39, 0xCA, 0x77, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_NEG_CONST_JL {0xF8, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x83, 0xF9, 0xF6, 0x7C, 0xF6, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JA {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                              0x48, 0x39, 0xD1, 0x77, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JAE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                               0x48, 0x39, 0xD1, 0x73, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JG {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                              0x48, 0x39, 0xD1, 0x7F, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JGE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                               0x48, 0x39, 0xD1, 0x7D, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JNE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                               0x48, 0x39, 0xD1, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB4_TEST_JG {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x04,
                                               0x48, 0x85, 0xC9, 0x7F, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADC_DEC_JNZ {0xF8, 0x48, 0x13, 0x07, 0x48, 0x83, 0xC7, 0x08,
                                              0x48, 0xFF, 0xC9, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_LEA1_CMP_JB {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x8D, 0x49, 0x01,
                                              0x48, 0x39, 0xD1, 0x72, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_32_CMP_JL {0xF8, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x7C, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_32_CMP_JLE {0xF8, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x7E, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_32_CMP_JB {0xF8, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x72, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_32_CMP_JA {0xF8, 0x01, 0xC8, 0x83, 0xE9, 0x01, 0x39, 0xD1, 0x77, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_32_CMP_JG {0xF8, 0x01, 0xC8, 0x83, 0xE9, 0x01, 0x39, 0xD1, 0x7F, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD4_CMP_JB_REG {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x04,
                                                  0x48, 0x39, 0xD1, 0x72, 0xF4, 0x9C, 0x5B, 0xC3};

// Faulting loop: xor eax, eax (2B); .L: add rax, [rdi] (offset 2); add rdi, 8; dec rcx; jnz .L; ret
const fextl::vector<uint8_t> X64_FAULT_LOOP {0x31, 0xC0, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF4, 0xC3};
constexpr uint64_t X64_FAULT_LOAD_OFFSET = 2;

// Negative filter snippets.
const fextl::vector<uint8_t> X64_LOCK_ATOMIC {0xF8, 0xF0, 0x48, 0x83, 0x07, 0x01, 0x48, 0xFF, 0xC9, 0x75, 0xF6, 0xC3};
const fextl::vector<uint8_t> X64_STEP2_JNE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x02, 0x48, 0x39, 0xD1, 0x75, 0xF4, 0xC3};
const fextl::vector<uint8_t> X64_MOD_BOUND {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xEA, 0x01, 0x48,
                                            0x83, 0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xF0, 0xC3};
const fextl::vector<uint8_t> X64_ENTRY_SELF {0x48, 0xFF, 0xC9, 0x75, 0xFB, 0xC3};
const fextl::vector<uint8_t> X64_BIG_BODY_18OPS {
  0xF8, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0,
  0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48,
  0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC9, 0x75, 0xCB, 0xC3,
};

// Assemble-verified x86-32 snippets.
const fextl::vector<uint8_t> X32_DEC_JNZ {0xF8, 0x03, 0x07, 0x83, 0xC7, 0x04, 0x49, 0x75, 0xF8, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADD1_CMP_JB {0xF8, 0x03, 0x04, 0x8F, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x72, 0xF6, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADD1_CMP_JL {0xF8, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x7C, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_SUB1_CMP_JA {0xF8, 0x01, 0xC8, 0x83, 0xE9, 0x01, 0x39, 0xD1, 0x77, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_SUB1_CMP_JG {0xF8, 0x01, 0xC8, 0x83, 0xE9, 0x01, 0x39, 0xD1, 0x7F, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADC_DEC_JNZ {0xF8, 0x13, 0x07, 0x83, 0xC7, 0x04, 0x49, 0x75, 0xF8, 0x9C, 0x5B, 0xC3};

constexpr std::array<uint64_t, 8> TripCounts {1, 2, 3, 4, 5, 16, 17, 100};
} // namespace

TEST_CASE("LoopUnroll E2E - x86-64 counted loops match O0 registers and EFLAGS") {
  auto RunPair = [](const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases, bool SupportsAPFLG = false) {
    uint32_t BaseBlocks = 0;
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true, SupportsAPFLG);
      auto* Arr = reinterpret_cast<uint64_t*>(BaseEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFF'FFFF'FFFFULL : (0x1000'0000'0000'0001ULL * (i + 1));
      }
      BaseBlocks = BaseEnv.GetIRBlockCount(Code);
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (auto In : Cases) {
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false, SupportsAPFLG);
      auto* Arr = reinterpret_cast<uint64_t*>(OptEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFF'FFFF'FFFFULL : (0x1000'0000'0000'0001ULL * (i + 1));
      }
      const uint32_t OptBlocks = OptEnv.GetIRBlockCount(Code);
      REQUIRE(OptBlocks == BaseBlocks + 2);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        auto In = Cases[i];
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        const auto OptOut = OptEnv.Execute(RIP, In);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/true);
      }
    }
  };

  SECTION("dec rcx; jnz (64-bit) with CF=0 and CF=1") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 7, .RCX = N, .RDI = 1});
    }
    RunPair(WithInitialCF(X64_DEC_JNZ, false), Cases);
    RunPair(WithInitialCF(X64_DEC_JNZ, true), Cases);
    RunPair(WithInitialCF(X64_DEC_JNZ, true), Cases, /*SupportsAPFLG=*/true);
  }

  SECTION("dec rcx; jnz preserving incoming CF across all iterations (zero-flag-clobber path)") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0x1234, .RCX = N, .RDI = 1});
    }
    RunPair(WithInitialCF(X64_DEC_PRESERVE_CF, false), Cases);
    RunPair(WithInitialCF(X64_DEC_PRESERVE_CF, true), Cases);
    RunPair(WithInitialCF(X64_DEC_PRESERVE_CF, true), Cases, /*SupportsAPFLG=*/true);
  }

  SECTION("adc + dec rcx; jnz cross-iteration carry chain") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0xFFFF'FFFF'FFFF'FFF0ULL, .RCX = N, .RDI = 1});
    }
    RunPair(WithInitialCF(X64_ADC_DEC_JNZ, false), Cases);
    RunPair(WithInitialCF(X64_ADC_DEC_JNZ, true), Cases);
  }

  SECTION("sub rcx, 1; jnz") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = N, .RDI = 1});
    }
    RunPair(X64_SUB1_JNZ, Cases);
  }

  SECTION("dec ecx; jnz (32-bit IV in 64-bit mode with non-zero upper 32 bits)") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = 0xDEAD'BEEF'0000'0000ULL | N, .RDI = 1});
    }
    RunPair(X64_DEC32_JNZ, Cases);
  }

  SECTION("inc rcx; jnz (negative-indexed count-up to zero)") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = static_cast<uint64_t>(-static_cast<int64_t>(N)), .RDI = 2});
    }
    RunPair(X64_INC_JNZ, Cases);
  }

  SECTION("add rcx, 1; cmp rcx, rdx; jb / jbe / jl / jle / jne") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = 0, .RDX = N, .RDI = 1});
    }
    RunPair(X64_ADD1_CMP_JB, Cases);
    RunPair(X64_ADD1_CMP_JBE, Cases);
    RunPair(X64_ADD1_CMP_JL, Cases);
    RunPair(X64_ADD1_CMP_JLE, Cases);
    RunPair(X64_ADD1_CMP_JNE, Cases);
    RunPair(X64_ADD1_CMP_JB, Cases, /*SupportsAPFLG=*/true);
  }

  SECTION("Constant bounds with stride 4 and stride 32 (Step*2 > 31)") {
    fextl::vector<RegState> Cases4;
    for (uint64_t Start : {0ULL, 4ULL, 88ULL, 92ULL, 96ULL, 100ULL}) {
      Cases4.push_back({.RAX = 0, .RCX = Start});
    }
    RunPair(X64_ADD4_CMP100_JB, Cases4);

    fextl::vector<RegState> Cases32;
    for (uint64_t Start : {0ULL, 32ULL, 928ULL, 960ULL, 992ULL, 1024ULL}) {
      Cases32.push_back({.RAX = 0, .RCX = Start});
    }
    RunPair(X64_ADD32_CMP1024_JB, Cases32);
  }

  SECTION("Swapped cmp rdx, rcx; ja, negative constant cmp -10; jl, and lea IV update") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = 0, .RDX = N});
    }
    RunPair(X64_SWAPPED_CMP_JA, Cases);
    RunPair(X64_LEA1_CMP_JB, Cases);

    fextl::vector<RegState> NegCases;
    for (int32_t Start : {-100, -27, -15, -14, -13, -12, -11, -10, -5}) {
      NegCases.push_back({.RAX = 0, .RCX = static_cast<uint32_t>(Start)});
    }
    RunPair(X64_NEG_CONST_JL, NegCases);
  }

  SECTION("sub rcx, 1; cmp rcx, rdx; ja / jae / jg / jge / jne and sub 4; test; jg") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : TripCounts) {
      Cases.push_back({.RAX = 0, .RCX = N + 10, .RDX = 10});
    }
    RunPair(X64_SUB1_CMP_JA, Cases);
    RunPair(X64_SUB1_CMP_JAE, Cases);
    RunPair(X64_SUB1_CMP_JG, Cases);
    RunPair(X64_SUB1_CMP_JGE, Cases);
    RunPair(X64_SUB1_CMP_JNE, Cases);

    fextl::vector<RegState> TestCases;
    for (uint64_t Start : {1ULL, 4ULL, 5ULL, 8ULL, 12ULL, 13ULL, 16ULL, 20ULL, 100ULL}) {
      TestCases.push_back({.RAX = 0, .RCX = Start});
    }
    RunPair(X64_SUB4_TEST_JG, TestCases);
  }
}

TEST_CASE("LoopUnroll E2E - x86-32 counted loops match O0 registers and EFLAGS") {
  auto RunPair32 = [](const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases) {
    uint32_t BaseBlocks = 0;
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/false, /*O0=*/true);
      auto* Arr = reinterpret_cast<uint32_t*>(BaseEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFFU : static_cast<uint32_t>(0x1234'0001U * (i + 1));
      }
      BaseBlocks = BaseEnv.GetIRBlockCount(Code);
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (auto In : Cases) {
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        }
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/false, /*O0=*/false);
      auto* Arr = reinterpret_cast<uint32_t*>(OptEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFFU : static_cast<uint32_t>(0x1234'0001U * (i + 1));
      }
      const uint32_t OptBlocks = OptEnv.GetIRBlockCount(Code);
      REQUIRE(OptBlocks == BaseBlocks + 2);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        auto In = Cases[i];
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        }
        const auto OptOut = OptEnv.Execute(RIP, In);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/false);
      }
    }
  };

  fextl::vector<RegState> DecCases;
  for (uint64_t N : TripCounts) {
    DecCases.push_back({.RAX = 5, .RCX = N, .RDI = 1});
  }
  RunPair32(WithInitialCF(X32_DEC_JNZ, false), DecCases);
  RunPair32(WithInitialCF(X32_DEC_JNZ, true), DecCases);
  RunPair32(WithInitialCF(X32_ADC_DEC_JNZ, false), DecCases);
  RunPair32(WithInitialCF(X32_ADC_DEC_JNZ, true), DecCases);

  fextl::vector<RegState> UpCases;
  for (uint64_t N : TripCounts) {
    UpCases.push_back({.RAX = 0, .RCX = 0, .RDX = N, .RDI = 1});
  }
  RunPair32(X32_ADD1_CMP_JB, UpCases);
  RunPair32(X32_ADD1_CMP_JL, UpCases);

  fextl::vector<RegState> DownCases;
  for (uint64_t N : TripCounts) {
    DownCases.push_back({.RAX = 0, .RCX = N + 5, .RDX = 5});
  }
  RunPair32(X32_SUB1_CMP_JA, DownCases);
  RunPair32(X32_SUB1_CMP_JG, DownCases);
}

TEST_CASE("LoopUnroll E2E - signed and unsigned wraparound boundaries") {
  auto RunBoundary = [](const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases) {
    uint32_t BaseBlocks = 0;
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true);
      BaseBlocks = BaseEnv.GetIRBlockCount(Code);
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (const auto& In : Cases) {
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
      REQUIRE(OptEnv.GetIRBlockCount(Code) == BaseBlocks + 2);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        const auto OptOut = OptEnv.Execute(RIP, Cases[i]);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/true);
      }
    }
  };

  SECTION("32-bit signed near INT32_MAX and INT32_MIN (jl and jle)") {
    const int32_t SMax = std::numeric_limits<int32_t>::max();
    const int32_t SMin = std::numeric_limits<int32_t>::min();
    fextl::vector<RegState> CasesJL;
    for (int32_t d = 1; d <= 6; ++d) {
      CasesJL.push_back({.RCX = static_cast<uint32_t>(SMax - d), .RDX = static_cast<uint32_t>(SMax)});
    }
    CasesJL.push_back({.RCX = static_cast<uint32_t>(SMin), .RDX = static_cast<uint32_t>(SMin + 5)});
    CasesJL.push_back({.RCX = static_cast<uint32_t>(-2), .RDX = 3});
    CasesJL.push_back({.RCX = 10, .RDX = 5}); // IV > Bound: immediate 1-iter exit
    RunBoundary(X64_ADD1_32_CMP_JL, CasesJL);

    fextl::vector<RegState> CasesJLE;
    for (int32_t d = 1; d <= 6; ++d) {
      CasesJLE.push_back({.RCX = static_cast<uint32_t>((SMax - 1) - d), .RDX = static_cast<uint32_t>(SMax - 1)});
    }
    CasesJLE.push_back({.RCX = static_cast<uint32_t>(SMax - 1), .RDX = static_cast<uint32_t>(SMax - 2)});
    RunBoundary(X64_ADD1_32_CMP_JLE, CasesJLE);
  }

  SECTION("32-bit unsigned near UINT32_MAX and 0 (jb and ja)") {
    const uint32_t UMax = std::numeric_limits<uint32_t>::max();
    fextl::vector<RegState> CasesJB;
    for (uint32_t d = 1; d <= 6; ++d) {
      CasesJB.push_back({.RCX = UMax - d, .RDX = UMax});
    }
    CasesJB.push_back({.RCX = 0, .RDX = 0});
    CasesJB.push_back({.RCX = 5, .RDX = 5});
    CasesJB.push_back({.RCX = 6, .RDX = 5});
    RunBoundary(X64_ADD1_32_CMP_JB, CasesJB);

    fextl::vector<RegState> CasesJA;
    for (uint32_t Start = 1; Start <= 6; ++Start) {
      CasesJA.push_back({.RCX = Start, .RDX = 0});
    }
    for (uint32_t d = 0; d <= 5; ++d) {
      CasesJA.push_back({.RCX = UMax - d, .RDX = UMax - 6});
    }
    CasesJA.push_back({.RCX = 5, .RDX = 10});
    RunBoundary(X64_SUB1_32_CMP_JA, CasesJA);
  }

  SECTION("32-bit signed countdown near INT32_MIN (jg)") {
    const int32_t SMin = std::numeric_limits<int32_t>::min();
    fextl::vector<RegState> CasesJG;
    for (int32_t d = 1; d <= 6; ++d) {
      CasesJG.push_back({.RCX = static_cast<uint32_t>(SMin + d), .RDX = static_cast<uint32_t>(SMin)});
    }
    CasesJG.push_back({.RCX = 0, .RDX = 0});
    CasesJG.push_back({.RCX = 1, .RDX = 0});
    CasesJG.push_back({.RCX = 5, .RDX = 0});
    RunBoundary(X64_SUB1_32_CMP_JG, CasesJG);
  }

  SECTION("64-bit stride-4 near UINT64_MAX and non-multiple offsets (jb)") {
    const uint64_t UMax = std::numeric_limits<uint64_t>::max();
    fextl::vector<RegState> Cases;
    for (uint64_t d : {7ULL, 11ULL, 15ULL, 19ULL, 23ULL}) {
      Cases.push_back({.RCX = UMax - d, .RDX = UMax - 3});
    }
    for (uint64_t Start : {0ULL, 1ULL, 2ULL, 3ULL, 7ULL, 8ULL, 9ULL, 10ULL}) {
      Cases.push_back({.RCX = Start, .RDX = 10});
    }
    RunBoundary(X64_ADD4_CMP_JB_REG, Cases);
  }
}

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
TEST_CASE("LoopUnroll E2E - exact mid-loop SIGSEGV RIP and guest state in Iter 1, Iter 2, and Epilogue") {
  uint32_t BaseBlocks = 0;
  {
    LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true);
    BaseBlocks = BaseEnv.GetIRBlockCount(X64_FAULT_LOOP);
  }

  LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
  REQUIRE(OptEnv.GetIRBlockCount(X64_FAULT_LOOP) == BaseBlocks + 2);
  const uint64_t GuestRIP = OptEnv.StageCode(X64_FAULT_LOOP);
  const uint64_t ExpectedFaultRIP = GuestRIP + X64_FAULT_LOAD_OFFSET;
  const uint64_t GuardAddr = reinterpret_cast<uint64_t>(OptEnv.GuardPage());

  auto RunFaultAtElement = [&](size_t ValidCount, uint64_t TotalIters) -> FaultCaptureResult {
    auto* StartPtr = reinterpret_cast<uint64_t*>(OptEnv.GuardPage() - ValidCount * sizeof(uint64_t));
    for (size_t i = 0; i < ValidCount; ++i) {
      StartPtr[i] = (i + 1) * 10;
    }
    return OptEnv.ExecuteExpectingSegfault(GuestRIP, {.RCX = TotalIters, .RDI = reinterpret_cast<uint64_t>(StartPtr)});
  };

  // TotalIters = 10 -> Guard takes Unrolled (pairs (0,1), (2,3), (4,5), (6,7)), then Epilogue (8, 9).
  // Element 4 faults in Iteration 1 of Unrolled.
  const auto Iter1 = RunFaultAtElement(/*ValidCount=*/4, /*TotalIters=*/10);
  REQUIRE(Iter1.Faulted);
  CHECK(Iter1.RestoredRIP == ExpectedFaultRIP);
  CHECK(Iter1.RAX == 10 + 20 + 30 + 40);
  CHECK(Iter1.RCX == 6);
  CHECK(Iter1.RDI == GuardAddr);

  // Element 5 faults in Iteration 2 of Unrolled (must be a distinct ARM64 PC from Iter 1!).
  const auto Iter2 = RunFaultAtElement(/*ValidCount=*/5, /*TotalIters=*/10);
  REQUIRE(Iter2.Faulted);
  CHECK(Iter2.RestoredRIP == ExpectedFaultRIP);
  CHECK(Iter2.FaultHostPC != Iter1.FaultHostPC);
  CHECK(Iter2.RAX == 10 + 20 + 30 + 40 + 50);
  CHECK(Iter2.RCX == 5);
  CHECK(Iter2.RDI == GuardAddr);

  // Element 9 faults in Epilogue (must be a distinct ARM64 PC from both Iter 1 and Iter 2!).
  const auto Epilogue = RunFaultAtElement(/*ValidCount=*/9, /*TotalIters=*/10);
  REQUIRE(Epilogue.Faulted);
  CHECK(Epilogue.RestoredRIP == ExpectedFaultRIP);
  CHECK(Epilogue.FaultHostPC != Iter1.FaultHostPC);
  CHECK(Epilogue.FaultHostPC != Iter2.FaultHostPC);
  CHECK(Epilogue.RAX == 450);
  CHECK(Epilogue.RCX == 1);
  CHECK(Epilogue.RDI == GuardAddr);
}
#endif

TEST_CASE("LoopUnroll E2E - negative safety filters and SkipIfQuick") {
  auto CheckNotUnrolled = [](const fextl::vector<uint8_t>& Code) {
    uint32_t BaseBlocks = 0;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true);
      BaseBlocks = BaseEnv.GetIRBlockCount(Code);
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
      CHECK(OptEnv.GetIRBlockCount(Code) == BaseBlocks);
    }
  };

  CheckNotUnrolled(X64_LOCK_ATOMIC);
  CheckNotUnrolled(X64_STEP2_JNE);
  CheckNotUnrolled(X64_MOD_BOUND);
  CheckNotUnrolled(X64_ENTRY_SELF);
  CheckNotUnrolled(X64_BIG_BODY_18OPS);

  SECTION("Production PassManager skips LoopUnrollPass when Quick=true") {
    LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
    auto BuildCountdownLoop = [](FEXCore::IR::IREmitter& IREmit) {
      using namespace FEXCore::IR;
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      Ref IV = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      Ref Store = IREmit._StoreRegister(NewIV, OpSize::i64Bit);
      Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    };

    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    {
      FEXCore::IR::IREmitter IREmit(Alloc, false);
      IREmit.ReownOrClaimBuffer();
      BuildCountdownLoop(IREmit);
      OptEnv.Thread->PassManager->Run(&IREmit, /*Quick=*/true);
      CHECK(IREmit.ViewIR().GetHeader()->BlockCount == 3);
    }
    {
      FEXCore::IR::IREmitter IREmit(Alloc, false);
      IREmit.ReownOrClaimBuffer();
      BuildCountdownLoop(IREmit);
      OptEnv.Thread->PassManager->Run(&IREmit, /*Quick=*/false);
      CHECK(IREmit.ViewIR().GetHeader()->BlockCount == 5);
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("LoopUnroll E2E - dynamic ARM64 instruction and taken-branch reduction") {
  LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
  auto* Arr = reinterpret_cast<uint64_t*>(OptEnv.ArrayPage());
  uint64_t ExpectedSum = 0;
  for (size_t i = 0; i < 100; ++i) {
    Arr[i] = i + 1;
    ExpectedSum += Arr[i];
  }

  SECTION("dec rcx; jnz (N=100) cuts taken branches roughly in half") {
    RegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(X64_DEC_JNZ, {.RAX = 0, .RCX = 100, .RDI = reinterpret_cast<uint64_t>(Arr)}, Out);
    CHECK(Out.RAX == ExpectedSum);
    CHECK(Out.RCX == 0);
    // 100 iterations -> ~50 backedges in Unrolled + 1-2 epilogue branches (vs 100 taken branches without unrolling).
    CHECK(Stats.TakenBranches <= 55);
  }

  SECTION("add rcx, 1; cmp rcx, rdx; jb (N=100) cuts taken branches roughly in half") {
    RegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(X64_ADD1_CMP_JB, {.RAX = 0, .RCX = 0, .RDX = 100, .RDI = reinterpret_cast<uint64_t>(Arr)}, Out);
    CHECK(Out.RAX == ExpectedSum);
    CHECK(Out.RCX == 100);
    CHECK(Stats.TakenBranches <= 55);
  }
}
#endif
