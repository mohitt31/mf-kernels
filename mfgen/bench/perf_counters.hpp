// perf_counters.hpp - in-process hardware counters (Linux perf_event_open), header only.
//
// Used by bench_quad.cpp and bench_gs.cpp to read counters around ONE kernel's timed
// loop, which `perf stat` around the whole process cannot do (bench_op also times
// the naive reference variant in the same process).
//
// Default group: cycles, ref-cycles, instructions (user space only, so it works with
// perf_event_paranoid <= 2, the usual cluster setting).
//   effective clock [GHz] = cycles / ref-cycles * nominal TSC GHz
// (ref-cycles count at the nominal frequency on Intel, 2.4 GHz on the Gold 6148).
//
// Extra raw events: MFG_PERF_RAW="name=0xCONFIG,name=0xCONFIG,..." (config = umask<<8 | event).
// Skylake-SP AVX frequency licenses (Intel SDM / perfmon event list, EventSel 0x28):
//   lic0=0x0728  CORE_POWER.LVL0_TURBO_LICENSE  (cycles at the non-AVX / light-AVX level)
//   lic1=0x1828  CORE_POWER.LVL1_TURBO_LICENSE  (heavy AVX2 / light AVX-512)
//   lic2=0x2028  CORE_POWER.LVL2_TURBO_LICENSE  (heavy AVX-512)
// MFG_PERF_RAW=skx is a shortcut for exactly these three.
// Gather/scatter set (bench_gs): MFG_PERF_RAW=skx_mem adds
//   l1miss=0x08d1 (MEM_LOAD_RETIRED.L1_MISS), l2miss=0x10d1 (L2_MISS), l3miss=0x20d1 (L3_MISS),
//   dtlbwalk=0x0e08 (DTLB_LOAD_MISSES.WALK_COMPLETED), stl3=0x06a3 (CYCLE_ACTIVITY.STALLS_L3_MISS, cmask 6)
// CHECK these encodings against `perf list --details` on Shakti before trusting them;
// the generic events (cycles, ref-cycles, instructions, cache misses) need no check.
//
// If counters are unavailable (VM, paranoid = 3, container) every value reads as -1
// and the CSV columns stay empty; timings are unaffected.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mfgperf {

struct Event {
  std::string name;
  uint32_t type;
  uint64_t config;
  uint64_t cmask = 0;  // counter mask (raw events only)
};

inline std::vector<Event> default_events() {
#if defined(__linux__)
  return {{"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
          {"ref_cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES},
          {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS}};
#else
  return {};
#endif
}

inline std::vector<Event> raw_events_from_env() {
  std::vector<Event> ev;
#if defined(__linux__)
  const char* s = std::getenv("MFG_PERF_RAW");
  if (!s || !*s) return ev;
  std::string spec(s);
  if (spec == "skx") spec = "lic0=0x0728,lic1=0x1828,lic2=0x2028";
  if (spec == "skx_mem") spec = "l1miss=0x08d1,l2miss=0x10d1,l3miss=0x20d1,dtlbwalk=0x0e08,stl3=0x06a3:6";
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t end = spec.find(',', pos);
    if (end == std::string::npos) end = spec.size();
    std::string item = spec.substr(pos, end - pos);
    size_t eq = item.find('=');
    if (eq != std::string::npos) {
      Event e{item.substr(0, eq), PERF_TYPE_RAW, 0};
      std::string val = item.substr(eq + 1);
      size_t colon = val.find(':');
      if (colon != std::string::npos) {
        e.cmask = std::strtoull(val.substr(colon + 1).c_str(), nullptr, 0);
        val = val.substr(0, colon);
      }
      e.config = std::strtoull(val.c_str(), nullptr, 0) | (e.cmask << 24);
      ev.push_back(e);
    }
    pos = end + 1;
  }
#endif
  return ev;
}

// Generic cache events, for bench_gs (no vendor encodings needed).
inline std::vector<Event> generic_cache_events() {
#if defined(__linux__)
  auto cache = [](uint64_t c, uint64_t op, uint64_t res) { return c | (op << 8) | (res << 16); };
  return {{"l1d_read_miss", PERF_TYPE_HW_CACHE,
           cache(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
          {"llc_read_miss", PERF_TYPE_HW_CACHE,
           cache(PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
          {"dtlb_read_miss", PERF_TYPE_HW_CACHE,
           cache(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)}};
#else
  return {};
#endif
}

// Each event is opened on its own (not as a group): the PMU has 4 general counters
// per core with HT on (8 with HT off), and independent events let the kernel
// multiplex. Values are scaled by time_enabled / time_running when multiplexed.
class Counters {
 public:
  explicit Counters(std::vector<Event> ev) : ev_(std::move(ev)), fd_(ev_.size(), -1), val_(ev_.size(), -1) {
#if defined(__linux__)
    for (size_t i = 0; i < ev_.size(); ++i) {
      perf_event_attr a;
      std::memset(&a, 0, sizeof(a));
      a.size = sizeof(a);
      a.type = ev_[i].type;
      a.config = ev_[i].config;
      a.disabled = 1;
      a.exclude_kernel = 1;
      a.exclude_hv = 1;
      a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
      fd_[i] = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    }
#endif
  }
  ~Counters() {
#if defined(__linux__)
    for (int f : fd_)
      if (f >= 0) close(f);
#endif
  }
  Counters(const Counters&) = delete;
  Counters& operator=(const Counters&) = delete;

  bool any() const {
    for (int f : fd_)
      if (f >= 0) return true;
    return false;
  }
  void start() {
#if defined(__linux__)
    for (int f : fd_)
      if (f >= 0) {
        ioctl(f, PERF_EVENT_IOC_RESET, 0);
        ioctl(f, PERF_EVENT_IOC_ENABLE, 0);
      }
#endif
  }
  void stop() {
#if defined(__linux__)
    for (size_t i = 0; i < fd_.size(); ++i) {
      val_[i] = -1;
      if (fd_[i] < 0) continue;
      ioctl(fd_[i], PERF_EVENT_IOC_DISABLE, 0);
      uint64_t buf[3] = {0, 0, 0};
      if (read(fd_[i], buf, sizeof(buf)) == (ssize_t)sizeof(buf) && buf[2] > 0)
        val_[i] = (double)buf[0] * ((double)buf[1] / (double)buf[2]);
    }
#endif
  }
  size_t size() const { return ev_.size(); }
  const std::string& name(size_t i) const { return ev_[i].name; }
  double value(size_t i) const { return val_[i]; }
  double value(const char* nm) const {
    for (size_t i = 0; i < ev_.size(); ++i)
      if (ev_[i].name == nm) return val_[i];
    return -1;
  }
  // CSV fragment "v1,v2,..." with empty fields for unavailable counters
  std::string csv_values() const {
    std::string s;
    char b[64];
    for (size_t i = 0; i < val_.size(); ++i) {
      if (i) s += ",";
      if (val_[i] >= 0) {
        std::snprintf(b, sizeof(b), "%.0f", val_[i]);
        s += b;
      }
    }
    return s;
  }
  std::string csv_header() const {
    std::string s;
    for (size_t i = 0; i < ev_.size(); ++i) {
      if (i) s += ",";
      s += ev_[i].name;
    }
    return s;
  }

 private:
  std::vector<Event> ev_;
  std::vector<int> fd_;
  std::vector<double> val_;
};

// nominal GHz: MFG_NOMINAL_GHZ, else "@ X.XXGHz" in /proc/cpuinfo, else -1
inline double nominal_ghz() {
  if (const char* s = std::getenv("MFG_NOMINAL_GHZ")) return std::atof(s);
  FILE* f = std::fopen("/proc/cpuinfo", "r");
  if (!f) return -1;
  char line[512];
  double g = -1;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, "model name", 10)) continue;
    const char* at = std::strchr(line, '@');
    if (at) g = std::atof(at + 1);
    break;
  }
  std::fclose(f);
  return g;
}

}  // namespace mfgperf
