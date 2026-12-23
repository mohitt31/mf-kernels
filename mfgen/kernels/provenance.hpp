// SPDX-License-Identifier: MIT
// mfgen/kernels/provenance.hpp - what every benchmark CSV row records about the build
// and the machine. An environment variable set by the job script wins (MFG_GIT_SHA,
// MFG_COMPILER, MFG_FLAGS, MFG_NODE, MFG_ARCH); otherwise the value is taken from the
// build or the running system, so a row is never left as "unknown":
//   git      -DMFG_GIT_SHA_BUILD="..." at build time, else `git rev-parse --short HEAD`
//   compiler the compiler's own version macro (__clang_version__ / __VERSION__)
//   flags    -DMFG_BUILD_FLAGS="..." at build time (build scripts pass it), else "unrecorded"
//   node     gethostname()
//   cpu      /proc/cpuinfo "model name" (Linux) or sysctl machdep.cpu.brand_string (macOS)
// Values are sanitised for CSV (commas and newlines replaced).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace mfg { namespace prov {

inline std::string csv_safe(std::string s) {
  for (char& c : s)
    if (c == ',' || c == '\n' || c == '\r' || c == '"') c = (c == ',') ? ';' : ' ';
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

inline std::string run1(const char* cmd) {
  std::string out;
  if (FILE* p = popen(cmd, "r")) {
    char buf[256];
    if (fgets(buf, sizeof buf, p)) out = buf;
    pclose(p);
  }
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

inline const char* env(const char* k) {
  const char* v = std::getenv(k);
  return (v && *v) ? v : nullptr;
}

inline const std::string& git() {
  static const std::string s = [] {
    if (const char* v = env("MFG_GIT_SHA")) return csv_safe(v);
#ifdef MFG_GIT_SHA_BUILD
    return csv_safe(MFG_GIT_SHA_BUILD);
#else
    std::string g = run1("git rev-parse --short=12 HEAD 2>/dev/null");
    std::string d = run1("git status --porcelain --untracked-files=no 2>/dev/null | head -1");
    return g.empty() ? std::string("no-git") : csv_safe(g + (d.empty() ? "" : "-dirty"));
#endif
  }();
  return s;
}

inline const std::string& compiler() {
  static const std::string s = [] {
    if (const char* v = env("MFG_COMPILER")) return csv_safe(v);
#if defined(__clang__)
    return csv_safe(std::string("clang ") + __clang_version__);
#elif defined(__INTEL_LLVM_COMPILER)
    return csv_safe(std::string("icx ") + __VERSION__);
#elif defined(__GNUC__)
    return csv_safe(std::string("g++ ") + __VERSION__);
#else
    return std::string("unrecorded-compiler");
#endif
  }();
  return s;
}

inline const std::string& flags() {
  static const std::string s = [] {
    if (const char* v = env("MFG_FLAGS")) return csv_safe(v);
#ifdef MFG_BUILD_FLAGS
    return csv_safe(MFG_BUILD_FLAGS);
#else
    std::string f = "unrecorded";
  #if defined(__AVX512F__)
    f += " (AVX-512F)";
  #elif defined(__AVX2__)
    f += " (AVX2)";
  #elif defined(__ARM_NEON)
    f += " (NEON)";
  #endif
    return f;
#endif
  }();
  return s;
}

inline const std::string& node() {
  static const std::string s = [] {
    if (const char* v = env("MFG_NODE")) return csv_safe(v);
    char h[256] = {0};
    if (gethostname(h, sizeof h - 1) == 0 && h[0]) return csv_safe(h);
    return std::string("unrecorded-host");
  }();
  return s;
}

inline const std::string& cpu() {
  static const std::string s = [] {
    if (const char* v = env("MFG_ARCH")) return csv_safe(v);
    std::string m = run1("grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2-");
    if (m.empty()) m = run1("sysctl -n machdep.cpu.brand_string 2>/dev/null");
    while (!m.empty() && m.front() == ' ') m.erase(m.begin());
    return m.empty() ? std::string("unrecorded-cpu") : csv_safe(m);
  }();
  return s;
}

// one CSV fragment "git,compiler,flags,node,cpu" (header: header())
inline std::string row() { return git() + "," + compiler() + "," + flags() + "," + node() + "," + cpu(); }
inline const char* header() { return "git_sha,compiler,flags,node,cpu"; }

}} // namespace mfg::prov
