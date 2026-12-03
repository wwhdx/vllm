// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// AMX-FP8 is reported at CPUID leaf 0x1E, subleaf 1, EAX[4].
#if defined(__x86_64__) || defined(_M_X64)
  #include <cpuid.h>

bool runtime_has_amx_fp8() {
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid_max(0, nullptr) < 0x1e) return false;
  if (__get_cpuid_count(0x1e, 1, &eax, &ebx, &ecx, &edx)) {
    return (eax >> 4) & 1u;
  }
  return false;
}

bool cpu_has_amx_fp8() { return runtime_has_amx_fp8(); }
#else
bool cpu_has_amx_fp8() { return false; }
#endif

#if defined(__linux__) && defined(__riscv)
  #include <fstream>
  #include <sstream>
  #include <string>
  #if __has_include(<asm/hwprobe.h>)
    #include <asm/hwprobe.h>
    #include <sys/syscall.h>
    #include <unistd.h>
  #endif

bool cpu_has_rvv_bf16_fma() {
  static const bool supported = [] {
  #if defined(__NR_riscv_hwprobe) && defined(RISCV_HWPROBE_EXT_ZVFBFWMA)
    riscv_hwprobe extensions{RISCV_HWPROBE_KEY_IMA_EXT_0, 0};
    if (syscall(__NR_riscv_hwprobe, &extensions, 1, 0, nullptr, 0) == 0 &&
        extensions.key == RISCV_HWPROBE_KEY_IMA_EXT_0 &&
        (extensions.value & RISCV_HWPROBE_EXT_ZVFBFWMA)) {
      return true;
    }
  #endif
    // Older kernels can report the extension in cpuinfo without a hwprobe bit.
    std::ifstream cpuinfo("/proc/cpuinfo");
    bool saw_isa = false;
    for (std::string line; std::getline(cpuinfo, line);) {
      const auto colon = line.find(':');
      if (colon == std::string::npos || !line.starts_with("isa") ||
          line.find_first_not_of(" \t", 3) != colon)
        continue;
      saw_isa = true;
      std::string isa;
      std::istringstream(line.substr(colon + 1)) >> isa;
      if (!isa.ends_with("_zvfbfwma") &&
          isa.find("_zvfbfwma_") == std::string::npos)
        return false;
    }
    return saw_isa;
  }();
  return supported;
}
#else
bool cpu_has_rvv_bf16_fma() { return false; }
#endif
