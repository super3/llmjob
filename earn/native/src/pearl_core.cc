// N-API binding: exposes the CUDA core to the JS host as
//
//   createCore(profile, { deviceIndex, saltBase, saltStride, cardK, checkHits }) -> {
//     setJob({ header: Buffer(76), target: BigInt, jobId: string }),
//     stop(),
//     on('hit'|'hashrate'|'error', cb),
//     device: { index, name },       // the card it actually opened
//     k, kNote,                      // the k it mines, and why not a larger one
//     untested                       // check every hit of this card before sending it
//   }
//
// `deviceIndex` pins a card; omit it and the core ranks the cards and picks one.
// Either way `device` reports what it took, because the host has no other way to
// know — and when it assumed, it was wrong.
//
// `cardK` lets the host mine a larger k on this card than the profile asks: one
// its fold is faster at (pearl_host_card_k; on AMD, RDNA 4 mines k 4096 or 8192). A share
// says its own k, so the pool needs nothing from us. `k` is what the card mines,
// and the host builds that card's job_key, share bound and proofs from it. `kPin`
// (with cardK) asks the AMD host for one k, as PEARL_AMD_K does: the app's pick from
// its trial of k 8192 against k 16384 on an RX 9070 XT (shared/kTrial.js).
//
// `checkHits` says the host recomputes every hit before it sends it. The AMD host
// then also opens a card whose fold has not run on its kind of card in a release,
// which it otherwise refuses (pearl_host_hip.cpp, resolve_fold), and `untested` is
// true for that card: a fold wrong on the card makes every share wrong. No NVIDIA
// card is untested.
//
// `fold` and `seqp` ask the Intel host for one fold on this card (a PEARL_SYCL_FOLD name) and for xmx8w's set
// stream (0, 1 or 2, as PEARL_SYCL_SEQP), over the variables: the miner opens a card again on a safer fold after
// one of its hits came out wrong (main/pearlMiner.js, _intelFallback). Only the Intel build reads them
// (PEARL_HOST_FOLD); every other host ignores them.
//
// `saltBase`/`saltStride` are this core's slice of the search space. A rig mines
// with one core per card, and without a slice each of them would search the same
// operands and find the same shares.
//
// The search runs on its own thread so the Electron main thread is never
// blocked, and results are marshalled back with a thread-safe function. The JS
// host re-verifies every hit before submitting (see pearlMiner._onHit), so this
// layer is free to be optimistic.
//
// The CUDA builds also export two functions that have nothing to do with a core:
//
//   getClockOffset(cardIndex)      -> { ok, mhz, min, max } or { ok: false, error, code }
//   setClockOffset(cardIndex, mhz) -> { ok: true }          or { ok: false, error, code }
//
// They read and set a card's core clock offset through NVML, for the host's
// offset trial (see "The core clock offset" below, and main/gpuClockOffset.js).
// The AMD and Intel builds have neither: PEARL_NVML_OFFSETS is defined only
// for CUDA (binding.gyp).
//
// Independent implementation against the ISC-licensed pearl-research-labs
// specification. No dev fee, no fee address, nothing to disclose — see
// pearl_kernel.cu for why that matters.

#include <napi.h>

#ifdef PEARL_NVML_OFFSETS
#ifdef _WIN32
// Before <windows.h>: its min and max macros would break std::max below.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "pearl_config.h"

#ifdef PEARL_NVML_OFFSETS
// What the driver says holds a card's clock right now, and how near its power limit it runs: NVML's mask of clock
// event reasons (0x4 a power cap, 0x8 and 0x80 the hardware's slowdown and power brake, 0x20 and 0x40 heat; 0, or
// 0x400 from driver 615 on, when only the clock's own limit holds it), the card's draw and its enforced limit, in
// milliwatts. The search asks once a second for the RTX 40 loop rule (SearchLoop). NVML is opened at run time by
// name, as for the clock offsets further down. With none, or on any failure, the answer is false: nothing is known
// and nothing is changed. The card is taken by its index, as the clock offsets take it.
namespace clockreasons {
struct Api {
  int (*init)() = nullptr;
  int (*handleByIndex)(unsigned int, void **) = nullptr;
  int (*reasons)(void *, unsigned long long *) = nullptr;
  int (*usage)(void *, unsigned int *) = nullptr;
  int (*limit)(void *, unsigned int *) = nullptr;
  int (*clock)(void *, int, unsigned int *) = nullptr;
  bool ok = false;
};
inline const Api &Get() {
  static const Api api = [] {
    Api a;
#ifdef _WIN32
    // From System32 only, where the driver installs it.
    HMODULE lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto find = [&](const char *n) -> void * { return lib ? (void *)GetProcAddress(lib, n) : nullptr; };
#else
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    auto find = [&](const char *n) -> void * { return lib ? dlsym(lib, n) : nullptr; };
#endif
    a.init = reinterpret_cast<int (*)()>(find("nvmlInit_v2"));
    a.handleByIndex = reinterpret_cast<int (*)(unsigned int, void **)>(find("nvmlDeviceGetHandleByIndex_v2"));
    // The older name, which every driver has; newer ones also call it ...ClocksEventReasons.
    a.reasons = reinterpret_cast<int (*)(void *, unsigned long long *)>(
        find("nvmlDeviceGetCurrentClocksThrottleReasons"));
    if (!a.reasons)
      a.reasons = reinterpret_cast<int (*)(void *, unsigned long long *)>(
          find("nvmlDeviceGetCurrentClocksEventReasons"));
    a.usage = reinterpret_cast<int (*)(void *, unsigned int *)>(find("nvmlDeviceGetPowerUsage"));
    a.limit = reinterpret_cast<int (*)(void *, unsigned int *)>(find("nvmlDeviceGetEnforcedPowerLimit"));
    a.clock = reinterpret_cast<int (*)(void *, int, unsigned int *)>(find("nvmlDeviceGetClockInfo"));
    // One init for the life of the process: NVML counts them, and this session is never ended.
    a.ok = a.init && a.handleByIndex && a.reasons && a.usage && a.limit && a.init() == 0;
    return a;
  }();
  return api;
}
inline bool Read(int card, unsigned long long *mask, unsigned int *mw, unsigned int *limit_mw) {
  const Api &a = Get();
  void *dev = nullptr;
  return a.ok && card >= 0 && a.handleByIndex((unsigned int)card, &dev) == 0 && a.reasons(dev, mask) == 0
         && a.usage(dev, mw) == 0 && a.limit(dev, limit_mw) == 0 && *limit_mw > 0;
}
// The card's memory clock (NVML's clock type 2) in MHz, 0 when it can't be read.
inline unsigned int MemClock(int card) {
  const Api &a = Get();
  void *dev = nullptr;
  unsigned int mhz = 0;
  const bool read = a.ok && a.clock && card >= 0 && a.handleByIndex((unsigned int)card, &dev) == 0
                    && a.clock(dev, 2, &mhz) == 0;
  return read ? mhz : 0;
}
// What the RTX 40 loop trial (SearchLoop) knows of each card for the life of the process. The core is opened again
// after every LLM prompt, and a new one would otherwise time a card that has its answer.
const int CARDS = 64;
static std::atomic<int> loopKept[CARDS];         // the loop its trial kept, plus 1: 1 the RTX 40 one, 2 the RTX 30 one
static std::atomic<unsigned> offsetSets[CARDS];  // how often setClockOffset below changed its core clock offset
}  // namespace clockreasons
#endif

// Declared in pearl_host.cu — the host-side driver that owns device memory and
// runs the kernel pipeline for one job.
// One side of a share proof, carried WITH the hit.
//
// A single shared snapshot on the context was not enough: the search keeps
// running after a hit, and a later hit overwrote the buffer before the host had
// read the earlier one. The same leaf range would verify for one region and
// fail for the next. The proof has to travel with the result it belongs to.
struct PearlProofSide {
  std::vector<uint32_t> leaf_indices;
  std::vector<uint8_t> leaves;    // leaf_indices.size() * 1024
  std::vector<uint8_t> siblings;  // n * 32
  uint8_t root[PEARL_HASH_BYTES];
  uint64_t total_leaves;
};

struct PearlSearchResult {
  uint8_t jackpot_hash[PEARL_HASH_BYTES];
  uint8_t a_seed[PEARL_HASH_BYTES];
  uint8_t b_seed[PEARL_HASH_BYTES];
  uint64_t nonce;
  // Which operand draw this came from. The proof a pool needs is over the
  // operand data, so a share is unprovable without it.
  uint64_t salt;
  std::vector<uint8_t> proof;
  // The share proof for this hit, captured while the operands still belong
  // to it.
  PearlProofSide proof_a;
  PearlProofSide proof_bt;
  bool found;
};

// The card's memory and what this core's context has allocated on it, in
// bytes; false when the host does not know. Only a host whose build defines
// PEARL_HOST_MEM_INFO has it: the Intel and AMD builds (sycl/build.sh,
// amd/build-amd.sh, binding.gyp). The app reads an NVIDIA card's memory from
// nvidia-smi and, on Linux, an AMD card's from sysfs, and has nowhere to read
// an Arc card's, or an AMD card's on Windows. The CUDA builds compile none of
// this.
#ifdef PEARL_HOST_MEM_INFO
extern "C" bool pearl_host_mem_info(void *ctx, uint64_t *total_bytes, uint64_t *used_bytes);
#endif

// The tile a context mines when it is not the profile's: its row and column patterns (at most 64 values
// each); false for a context that mines the profile's. The CUDA host has it for its rotation fold
// (pearl_host_rot.inc), and the AMD host for the RDNA 4 fold's 32 x 8 regions (PEARL_AMD_REG2); binding.gyp
// defines PEARL_HOST_ROT for the CUDA builds and build-amd.sh for the Linux AMD core. The Intel port has none.
#ifdef PEARL_HOST_ROT
extern "C" bool pearl_host_tile(void *ctx, uint32_t *rows, uint32_t *n_rows, uint32_t *cols, uint32_t *n_cols);
#endif

// pearl_host_card_k (below), asking for `want` (the app's pick for this card, kPin) as PEARL_AMD_K would. Only the
// AMD host has it: build-amd.sh and binding.gyp define PEARL_HOST_K_PIN for the AMD core.
#ifdef PEARL_HOST_K_PIN
extern "C" uint32_t pearl_host_card_k_pin(const PearlProfile *profile, int device, uint32_t want, char *note,
                                          size_t note_len);
// The m to mine on `device` when the host lets the core choose: the profile's, or a smaller one whose A' stays in
// the card's cache (the AMD host: gfx1100 and gfx1101). A share says its own m. The AMD host alone has it.
extern "C" uint32_t pearl_host_card_m(const PearlProfile *profile, int device);
#endif

// pearl_host_create_checked with the opener's fold and set stream for this card. Only the Intel host has it:
// sycl/build.sh and binding.gyp define PEARL_HOST_FOLD for it. `fold` null or "" and `seqp` outside 0 to 2 leave
// each to the host.
#ifdef PEARL_HOST_FOLD
extern "C" void *pearl_host_create_fold(const PearlProfile *profile, bool check_hits, bool *untested,
                                        const char *fold, int seqp, char *err, size_t err_len);
#endif

extern "C" {
// Choose the GPU to mine on and make it this thread's device. `requested` >= 0
// pins a specific index (an operator's PEARL_GPU_INDEX); anything negative lets
// the core rank the cards itself. Writes the chosen card's name into `name` and
// returns its index, or -1 with a message in `err`. Must be called BEFORE
// pearl_host_create, which allocates on whatever device is current.
int pearl_host_select_device(const PearlProfile *profile, int requested, char *name,
                            size_t name_len, char *err, size_t err_len);
// The k to mine on `device` (the one select_device chose) when the host lets the
// core choose: the profile's, or a larger one the card's fold is faster at. When
// the card could mine a larger k and won't, `note` says why, for the log.
uint32_t pearl_host_card_k(const PearlProfile *profile, int device, char *note, size_t note_len);
// Point the calling thread at the card a context lives on — the current device
// is per-thread, and the search runs on its own.
void pearl_host_bind_thread(void *ctx);
// Allocate device state for a profile. Returns null on failure (no CUDA device,
// insufficient memory) with a message in `err`.
void *pearl_host_create(const PearlProfile *profile, char *err, size_t err_len);
// The same, for an opener that checks every hit before sending it (check_hits). Sets
// `untested` when that let a card open whose fold has not run on its kind of card.
void *pearl_host_create_checked(const PearlProfile *profile, bool check_hits, bool *untested,
                                char *err, size_t err_len);
void pearl_host_destroy(void *ctx);
// Load a job. header is 76 bytes, target is 32 big-endian bytes.
void pearl_host_set_job(void *ctx, const uint8_t *header, const uint8_t *target);
// Load a job and draw its operands under a given salt — one card's slice of the
// search space. See saltBase/saltStride below.
void pearl_host_set_job_salted(void *ctx, const uint8_t *header, const uint8_t *target,
                               uint64_t salt);
// Re-draw the operands under a new salt. One salt is worth m*n regions.
void pearl_host_reseed(void *ctx, uint64_t salt);
// Share-proof accessors: the operand chunks a tile touched, and the sibling
// digests that authenticate them. Both already exist on the device.
// Search one batch of nonces. Returns true and fills `out` when a share is
// found; returns false when the batch is exhausted with no hit. `attempts`
// receives the number of nonces tried, for the hashrate figure.
bool pearl_host_search(void *ctx, uint64_t nonce_base, uint32_t batch,
                       PearlSearchResult *out, uint64_t *attempts, char *err,
                       size_t err_len);
// The same search as a pipeline: submit queues a batch without waiting (at most two at
// once) and reports how many regions it covers; collect waits for the oldest queued
// batch and reports it as pearl_host_search would; pending counts the queued ones.
bool pearl_host_submit(void *ctx, uint64_t nonce_base, uint32_t batch, uint64_t *regions,
                       char *err, size_t err_len);
bool pearl_host_collect(void *ctx, PearlSearchResult *out, uint64_t *attempts, char *err,
                        size_t err_len);
int pearl_host_pending(void *ctx);
// The collected batch's other hits, one a call, after the one collect returned.
bool pearl_host_next_hit(void *ctx, PearlSearchResult *out);
// Which fold this card runs, in words ("unresolved" without a context).
const char *pearl_host_fold_name(void *ctx);
// RTX 30's launch shapes (pearl_host.cu): how many (0: nothing to choose), a shape's name,
// and switching to one with no batch queued.
int pearl_host_shape_count(void *ctx);
void pearl_host_shape_name(void *ctx, int i, char *buf, size_t len);
bool pearl_host_set_shape(void *ctx, int i);
// RTX 40's two rotation-fold loops (pearl_host.cu): 2 when the search may pick between them, by its rule or by
// timing both, with pearl_host_set_shape (0 the RTX 40 loop, 1 the RTX 30 file's), else 0. The other hosts answer 0.
int pearl_host_rule_forms(void *ctx);
}

namespace {

class PearlCore : public Napi::ObjectWrap<PearlCore> {
 public:
  static Napi::Object Init(Napi::Env env, Napi::Object exports);
  PearlCore(const Napi::CallbackInfo &info);
  ~PearlCore();

 private:
  Napi::Value SetJob(const Napi::CallbackInfo &info);
  Napi::Value Stop(const Napi::CallbackInfo &info);
  Napi::Value On(const Napi::CallbackInfo &info);
  Napi::Value GetDevice(const Napi::CallbackInfo &info);
  Napi::Value GetK(const Napi::CallbackInfo &info);
  Napi::Value GetM(const Napi::CallbackInfo &info);
  Napi::Value GetKNote(const Napi::CallbackInfo &info);
  Napi::Value GetTile(const Napi::CallbackInfo &info);
  Napi::Value GetUntested(const Napi::CallbackInfo &info);
  Napi::Value GetShapes(const Napi::CallbackInfo &info);
  Napi::Value GetShape(const Napi::CallbackInfo &info);

  void SearchLoop();
  void EmitHit(const PearlSearchResult &r, const std::string &job_id);
  void EmitHashrate(double th_per_sec);
  void EmitError(const std::string &msg);
  void EmitShape(const std::string &json);
  std::string ShapeName(int i) const;

  PearlProfile profile_ = PEARL_MAINNET_PROFILE;
  // Hashrate averaging window. The emitted value is a RATE, so it needs both a
  // work accumulator and a start time.
  std::chrono::steady_clock::time_point win_start_{};
  double win_work_ = 0.0;
  void *ctx_ = nullptr;
  // The card this core actually opened. Exposed to JS as `core.device` so the
  // host names the GPU it is mining on rather than the one it guessed at — the
  // two were different on a multi-card rig, which is the whole of issue #226.
  int device_index_ = -1;
  std::string device_name_;
  // Why this card mines the profile's k when it could mine a larger one (cardK):
  // empty unless there is something to say. JS reads it as core.kNote.
  std::string k_note_;
  // The tile this card mines when it is not the profile's (the rotation fold's 12 by 16): its row and column
  // patterns, empty otherwise. JS reads them as core.tile.
  std::vector<uint32_t> tile_rows_, tile_cols_;
  // Whether this card opened only because the host checks its hits (checkHits): its
  // fold has not run on its kind of card. JS reads it as core.untested.
  bool untested_ = false;
  // This core's slice of the search space, for a rig mining on several cards at
  // once: it searches salts salt_base_, salt_base_ + salt_stride_, and so on.
  // One card per core, so the host gives card i base i and stride N. Defaults
  // (0, 1) are the single-card walk 0, 1, 2, 3 that shipped before.
  uint64_t salt_base_ = 0;
  uint64_t salt_stride_ = 1;
  // The startup trial of RTX 30's launch shapes (shapeTrialSecs): about how long it runs,
  // 0 for none. And the shape this core runs now, which a cached pick (shape) sets at create.
  uint32_t shape_trial_secs_ = 0;
  // shapeTrialDelaySecs: how long the card mines in the rule's shape before that trial starts.
  uint32_t shape_trial_delay_secs_ = 0;
  std::atomic<int> shape_now_{0};
  std::thread worker_;
  std::atomic<bool> running_{false};
  // Set by the search thread when a search fails, before it clears running_ and
  // exits. A failed core never searches again: its CUDA context is usually dead
  // (a fault such as "misaligned address" is sticky), and the host drops the core
  // when it hears the error. setJob on it does nothing.
  std::atomic<bool> failed_{false};
  std::mutex job_mu_;
  std::string job_id_;
  bool have_job_ = false;
  // A job SetJob has taken and the search thread has not drawn yet. The draw runs on
  // the search thread, between batches, so the device is only ever driven from one
  // thread and no queued batch reads operands a new job is rewriting underneath it.
  bool job_dirty_ = false;
  uint8_t job_header_[PEARL_HEADER_BYTES] = {0};
  uint8_t job_target_[PEARL_HASH_BYTES] = {0};

  // The listeners. on() may replace one while the search thread emits through it, so
  // both hold cb_mu_ for as long as they touch one. Every call through them queues
  // without waiting (no queue limit), so the search thread never holds it long.
  std::mutex cb_mu_;
  Napi::ThreadSafeFunction on_hit_;
  Napi::ThreadSafeFunction on_hashrate_;
  Napi::ThreadSafeFunction on_error_;
  Napi::ThreadSafeFunction on_shape_;
};

PearlCore::PearlCore(const Napi::CallbackInfo &info)
    : Napi::ObjectWrap<PearlCore>(info) {
  Napi::Env env = info.Env();
  PearlProfile profile = PEARL_MAINNET_PROFILE;
  if (info.Length() > 0 && info[0].IsObject()) {
    Napi::Object o = info[0].As<Napi::Object>();
    auto u32 = [&](const char *k, uint32_t d) -> uint32_t {
      return o.Has(k) ? o.Get(k).As<Napi::Number>().Uint32Value() : d;
    };
    // k/rank/mmaType are protocol and go into config52; m/n are the miner's own
    // workload dimensions and are deliberately NOT hashed.
    profile.k = u32("k", profile.k);
    profile.rank = (uint16_t)u32("rank", profile.rank);
    profile.mma_type = (uint16_t)u32("mmaType", profile.mma_type);
    profile.m = u32("m", profile.m);
    profile.n = u32("n", profile.n);
    // 0 = cert-v3 salted, 1 = legacy. Exposed so the derivation can be
    // flipped from JS for a diagnostic run rather than needing a rebuild —
    // it is the one thing here that only a live pool can confirm.
    // seedDerivationCode, NOT seedDerivation: the latter is a STRING in JS and
    // Uint32Value() renders any non-numeric text as 0. That is the value for
    // salted, so a caller asking for legacy would have been silently ignored.
    profile.seed_derivation = u32("seedDerivationCode", profile.seed_derivation);
    // Column offsets per launch. Exposed so the batch width can be swept from
    // JS without a rebuild -- it trades VRAM for amortised launch overhead and
    // the sweet spot is card-dependent.
    profile.col_batch = u32("colBatch", profile.col_batch);
    // Diagnostic: which way round the jackpot hash is read when compared to the
    // target. The reference says little-endian; shares are being rejected
    // regardless of margin, which is what the other choice would look like.
    profile.hash_big_endian = u32("hashBigEndian", profile.hash_big_endian);
    // 0 = hashed operands, 1 = the constant fill (PEARL_OPERAND_CONST). A number,
    // for the same reason as seedDerivationCode. Settable from JS so a pool that
    // refuses the constant fill can be answered without a rebuild, and so the
    // frozen parity vectors, captured with the hashed fill, can be reproduced.
    profile.operand_fill = u32("operandFillCode", profile.operand_fill);
  }

  // Which card to mine on. An explicit index (PEARL_GPU_INDEX, passed down by
  // main/pearlCore.js) pins it; otherwise the core ranks the cards itself. This
  // has to happen BEFORE pearl_host_create, which allocates on whatever device
  // is current — and until now nothing set that at all, so it was the runtime's
  // device 0, a card nobody had chosen and the UI did not name.
  int requested = -1;
  bool card_k = false;
  // With cardK: the k the app picked for this card (kPin; main/pearlMiner's k trial). The AMD host takes it as
  // PEARL_AMD_K; any other host ignores it.
  uint32_t k_pin = 0;
  bool check_hits = false;
  std::string want_fold;
  int want_seqp = -1;
  if (info.Length() > 1 && info[1].IsObject()) {
    Napi::Object o = info[1].As<Napi::Object>();
    Napi::Value v = o.Get("deviceIndex");
    if (v.IsNumber()) requested = v.As<Napi::Number>().Int32Value();
    Napi::Value ck = o.Get("cardK");
    card_k = ck.IsBoolean() && ck.As<Napi::Boolean>().Value();
    Napi::Value kp = o.Get("kPin");
    if (kp.IsNumber() && kp.As<Napi::Number>().DoubleValue() > 0) k_pin = kp.As<Napi::Number>().Uint32Value();
    Napi::Value ch = o.Get("checkHits");
    check_hits = ch.IsBoolean() && ch.As<Napi::Boolean>().Value();
    Napi::Value fo = o.Get("fold");
    if (fo.IsString()) want_fold = fo.As<Napi::String>().Utf8Value();
    Napi::Value sq = o.Get("seqp");
    if (sq.IsNumber()) want_seqp = sq.As<Napi::Number>().Int32Value();
    Napi::Value b = o.Get("saltBase");
    if (b.IsNumber()) salt_base_ = (uint64_t)b.As<Napi::Number>().Int64Value();
    Napi::Value st = o.Get("saltStride");
    if (st.IsNumber()) {
      const int64_t v2 = st.As<Napi::Number>().Int64Value();
      // A zero stride would search one salt for ever, which is a stall rather
      // than an error the host could see. Keep the single-card default instead.
      if (v2 > 0) salt_stride_ = (uint64_t)v2;
    }
    Napi::Value tr = o.Get("shapeTrialSecs");
    if (tr.IsNumber() && tr.As<Napi::Number>().DoubleValue() > 0)
      shape_trial_secs_ = tr.As<Napi::Number>().Uint32Value();
    Napi::Value td = o.Get("shapeTrialDelaySecs");
    if (td.IsNumber() && td.As<Napi::Number>().DoubleValue() > 0)
      shape_trial_delay_secs_ = td.As<Napi::Number>().Uint32Value();
  }
  // A cached pick by name (shape), applied once the context exists, below.
  std::string want_shape;
  if (info.Length() > 1 && info[1].IsObject()) {
    Napi::Value sh = info[1].As<Napi::Object>().Get("shape");
    if (sh.IsString()) want_shape = sh.As<Napi::String>().Utf8Value();
  }

  char err[256] = {0};
  char device_name[256] = {0};
  device_index_ = pearl_host_select_device(&profile, requested, device_name,
                                           sizeof(device_name), err, sizeof(err));
  if (device_index_ < 0) {
    Napi::Error::New(env, err[0] ? err : "no usable CUDA device")
        .ThrowAsJavaScriptException();
    return;
  }
  device_name_ = device_name;

  // When the miner lets it (cardK), the host may mine a larger k on this card than
  // the profile asks: one its fold is faster at. A share says its own k, so the
  // pool needs nothing from us. Decided before the allocations, which grow with k,
  // and before profile_ is set: the hashrate counts PEARL_DAF(profile_) MACs an
  // attempt, so profile_ must hold the k the card really mines.
  if (card_k) {
    char note[192] = {0};
#ifdef PEARL_HOST_K_PIN
    const uint32_t k = k_pin ? pearl_host_card_k_pin(&profile, device_index_, k_pin, note, sizeof(note))
                             : pearl_host_card_k(&profile, device_index_, note, sizeof(note));
#else
    (void)k_pin;
    const uint32_t k = pearl_host_card_k(&profile, device_index_, note, sizeof(note));
#endif
    if (k) profile.k = k;
    k_note_ = note;
#ifdef PEARL_HOST_K_PIN
    // And a smaller m, where the card's fold is faster with A' in its cache (pearl_host_card_m). JS reads it as
    // core.m and builds this card's proofs from it.
    const uint32_t m = pearl_host_card_m(&profile, device_index_);
    if (m) profile.m = m;
#endif
  }
  profile_ = profile;

#ifdef PEARL_HOST_FOLD
  ctx_ = pearl_host_create_fold(&profile, check_hits, &untested_, want_fold.c_str(), want_seqp, err, sizeof(err));
#else
  (void)want_seqp;
  ctx_ = pearl_host_create_checked(&profile, check_hits, &untested_, err, sizeof(err));
#endif
  if (!ctx_) {
    // A missing or too-old CUDA device is the common case. Throwing here surfaces
    // in the host as a clean 'error' rather than a crash, and the host then
    // reports that the engine is unavailable on this machine.
    Napi::Error::New(env, err[0] ? err : "failed to initialise the Pearl CUDA core")
        .ThrowAsJavaScriptException();
    return;
  }
#ifdef PEARL_HOST_ROT
  {
    uint32_t rows[64], cols[64], nr = 0, nc = 0;
    if (pearl_host_tile(ctx_, rows, &nr, cols, &nc)) {
      tile_rows_.assign(rows, rows + nr);
      tile_cols_.assign(cols, cols + nc);
    }
  }
#endif
  // The app's cached pick for this card. A name this build doesn't have (the shapes
  // changed, or the card did) keeps the rule's shape.
  for (int i = 0; !want_shape.empty() && i < pearl_host_shape_count(ctx_); i++)
    if (ShapeName(i) == want_shape && pearl_host_set_shape(ctx_, i)) shape_now_ = i;
}

std::string PearlCore::ShapeName(int i) const {
  char buf[64] = {0};
  pearl_host_shape_name(ctx_, i, buf, sizeof buf);
  return buf;
}

PearlCore::~PearlCore() {
  running_ = false;
  if (worker_.joinable()) worker_.join();
  if (ctx_) pearl_host_destroy(ctx_);
}

Napi::Value PearlCore::SetJob(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  // A failed core stays failed, and a stopped one has no device context left.
  // The pool keeps sending jobs until the host has handled the core's 'error',
  // so this is reached; ignoring the job is the answer, not a throw into the
  // host's job loop.
  if (failed_ || !ctx_) return env.Undefined();
  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "setJob expects a job object").ThrowAsJavaScriptException();
    return env.Undefined();
  }
  Napi::Object job = info[0].As<Napi::Object>();
  const Napi::Value headerV = job.Get("header"), targetV = job.Get("target"), jobIdV = job.Get("jobId");
  if (!headerV.IsBuffer() || !targetV.IsBigInt() || !jobIdV.IsString()) {
    Napi::TypeError::New(env, "setJob expects { header: Buffer, target: BigInt, jobId: string }")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto header = headerV.As<Napi::Buffer<uint8_t>>();
  if (header.Length() != PEARL_HEADER_BYTES) {
    Napi::TypeError::New(env, "header must be 76 bytes").ThrowAsJavaScriptException();
    return env.Undefined();
  }

  // The target arrives as a BigInt; render it to 32 big-endian bytes, which is
  // what the device comparison expects. ToWords takes (sign_bit, word_count,
  // words) — little-endian 64-bit words, so word 0 is the LEAST significant and
  // the byte loop below reverses that into big-endian.
  uint8_t target[PEARL_HASH_BYTES] = {0};
  int sign_bit = 0;
  uint64_t words[4] = {0, 0, 0, 0};
  size_t word_count = 4;
  targetV.As<Napi::BigInt>().ToWords(&sign_bit, &word_count, words);
  for (size_t w = 0; w < 4; w++) {
    for (int b = 0; b < 8; b++) {
      size_t idx = PEARL_HASH_BYTES - 1 - (w * 8 + b);
      if (idx < PEARL_HASH_BYTES) target[idx] = (uint8_t)(words[w] >> (b * 8));
    }
  }

  {
    std::lock_guard<std::mutex> lock(job_mu_);
    job_id_ = jobIdV.As<Napi::String>().Utf8Value();
    memcpy(job_header_, header.Data(), PEARL_HEADER_BYTES);
    memcpy(job_target_, target, PEARL_HASH_BYTES);
    job_dirty_ = true;
    have_job_ = true;
  }

  if (!running_.exchange(true)) {
    // A search thread that ended on its own -- a failed search -- has returned or
    // is about to, but it is still joinable, and assigning a new std::thread over
    // a joinable one calls std::terminate. That is what closed the app on Windows
    // a few seconds after a CUDA error: the next pool job landed here. Join it.
    if (worker_.joinable()) worker_.join();
    // failed_ is set before running_ is cleared, so after the join it is certain;
    // a job that raced the failure past the check above stops here.
    if (failed_) {
      running_ = false;
      return env.Undefined();
    }
    worker_ = std::thread([this] { SearchLoop(); });
  }
  return env.Undefined();
}

// Release a thread-safe function once and only once.
//
// Release() does not clear the handle, so `if (f) f.Release()` releases again on
// the next call -- and napi asserts rather than returning an error, taking the
// whole process with it. Reached by stopping twice, or by stopping and then
// letting the destructor run.
static void release_tsfn(Napi::ThreadSafeFunction &f) {
  if (!f) return;
  f.Release();
  f = Napi::ThreadSafeFunction();
}

Napi::Value PearlCore::Stop(const Napi::CallbackInfo &info) {
  running_ = false;
  if (worker_.joinable()) worker_.join();
  {
    std::lock_guard<std::mutex> lock(cb_mu_);
    release_tsfn(on_hit_);
    release_tsfn(on_hashrate_);
    release_tsfn(on_error_);
    release_tsfn(on_shape_);
  }
  // Free the device context HERE, not only in the destructor.
  //
  // The destructor runs when V8 finalises the wrapper, which is whenever it next
  // feels like collecting -- so a stopped miner went on holding its VRAM. That is
  // invisible while mining is the only thing on the card, and fatal the moment
  // something else wants the memory: a node switching from mining to a large LLM
  // measured 2,648 MiB still held 20 s after stop(), read 29,959 MiB free where
  // 30,720 was needed, and silently served a smaller model instead.
  //
  // stop() is documented as "release the GPU"; this makes it true.
  if (ctx_) {
    pearl_host_destroy(ctx_);
    ctx_ = nullptr;
  }
  return info.Env().Undefined();
}

// on(event, callback). A second listener for the same event replaces the first, whose
// thread-safe function is released: kept, it would hold the event loop open for good.
Napi::Value PearlCore::On(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsFunction()) {
    Napi::TypeError::New(env, "on expects (event: string, callback: function)").ThrowAsJavaScriptException();
    return env.Undefined();
  }
  std::string ev = info[0].As<Napi::String>().Utf8Value();
  Napi::ThreadSafeFunction *slot = ev == "hit"        ? &on_hit_
                                   : ev == "hashrate" ? &on_hashrate_
                                   : ev == "error"    ? &on_error_
                                   : ev == "shape"    ? &on_shape_
                                                      : nullptr;
  if (!slot) return env.Undefined();
  auto tsfn = Napi::ThreadSafeFunction::New(env, info[1].As<Napi::Function>(), "pearl-core-" + ev, 0, 1);
  std::lock_guard<std::mutex> lock(cb_mu_);
  release_tsfn(*slot);
  *slot = tsfn;
  return env.Undefined();
}

// The search thread. Batches nonces so a job switch is picked up promptly —
// the pool replaces jobs every few seconds and grinding a stale one earns
// nothing.
//
// It keeps two batches queued on the device (pearl_host_submit), and reads the older
// one's result (pearl_host_collect) while the newer runs, so the fold never waits for
// the host between launches. The synchronous loop this replaced left the GPU idle for
// ~0.1 ms at every launch and at every redraw, while the host saw the batch finish,
// read its hit count and queued the next one: about 1% of the rate at four launches a
// salt, measured with the GPU's own event timers.
void PearlCore::SearchLoop() {
  // The current CUDA device is per-thread, and every allocation this loop reads
  // belongs to the card the constructor chose. Inherit it here or launch on
  // device 0 against another card's pointers.
  pearl_host_bind_thread(ctx_);
  win_start_ = std::chrono::steady_clock::now();
  win_work_ = 0.0;
  // A hint only: pearl_host_submit searches the context's own width (col_batch
  // column offsets by every valid row offset) and reports the count in
  // `regions`, which is what the nonce advances by.
  const uint32_t BATCH = PEARL_BATCH_REGIONS;
  // Batches queued at once. Two is enough: one runs while the next waits behind it.
  const size_t DEPTH = 2;
  uint64_t nonce = 0;
  // A region is (row offset, column offset), so one choice of operands offers
  // exactly m*n of them. Past that the search repeats itself, so the operands
  // are re-drawn under a fresh salt and the region index starts over.
  // Valid offsets only: m/rows_count down, n/cols_count across.
  const uint64_t span = ((uint64_t)profile_.m / PEARL_ROWS_COUNT)
                        * ((uint64_t)profile_.n / PEARL_COLS_COUNT);
  uint64_t salt = salt_base_;
  // The job each queued batch belongs to, oldest first: a hit is reported under the
  // job its batch searched, not the one current when it is read.
  std::deque<std::string> queued;
  std::string job_id;
  bool drawn = false;

  // The startup trial of RTX 30's launch shapes (shapeTrialSecs). Each shape gets turns of
  // at least LEG seconds, ended on a whole salt, one turn a round, in an order that reverses
  // each round, as probes/race.cu races builds: what drifts (clock, heat) drifts for all.
  // The first WARM seconds of a turn are not counted, as the race's are not: the card's
  // clock takes a moment to settle at a shape's power. Without it, on a 3090 Ti where the
  // race had the band walk 3.2% behind the flip, the trial read it 0.25% behind.
  // A turn starts and ends with nothing queued, so every batch it counts ran in its shape,
  // and its rate is that work over the turn's time. Hits found during the trial are sent
  // as usual: every shape searches the same regions. At the end the core keeps the shape
  // that beat the rule's (shape 0) by TRIAL_MIN_GAIN on average and in at least two
  // thirds of the rounds, else the rule's, and says so in a 'shape' event.
  const double LEG = 4.0;
  const double WARM = 1.0;
  const double TRIAL_MIN_GAIN = 0.003;
  const int nShapes = shape_trial_secs_ > 0 ? pearl_host_shape_count(ctx_) : 0;
  // An RTX 50 card's trial (its two fold files) starts only after shapeTrialDelaySecs of mining in the rule's
  // file. Its turns are whole salts, 5 to 30 s each, so the trial is 10 minutes with half of them in the other
  // file, which is the slower one on most PCs (tuning/benchmark.md, 19 November). Started with the search, that
  // was the card's first 10 minutes on every fresh PC; and the card was still warming up, when its clock drifts.
  // `waiting` is that delay: no turn is timed and the shape stays the rule's until it has passed.
  bool waiting = nShapes > 1 && shape_trial_delay_secs_ > 0;
  bool trial = nShapes > 1 && !waiting;
  const int rounds = nShapes > 1 ? std::max(3, (int)(shape_trial_secs_ / ((LEG + WARM) * nShapes))) : 0;
  std::vector<std::vector<double>> legRates(nShapes > 1 ? nShapes : 0);
  int round = 0, turn = 0;
  auto turnShape = [&](int r, int t) { return r % 2 == 0 ? t : nShapes - 1 - t; };
  std::chrono::steady_clock::time_point legStart = std::chrono::steady_clock::now();
  const std::chrono::steady_clock::time_point searchStart = legStart;
  std::chrono::steady_clock::time_point trialStart = legStart;
  double legWork = 0.0;
  bool legWarm = true;
  if (trial && pearl_host_set_shape(ctx_, turnShape(0, 0))) shape_now_ = turnShape(0, 0);

  // The rotation fold's loop on an RTX 40 card (pearl_host_rot.inc, RotState::formsByRule). The RTX 30 file's loop
  // holds about 0.6 points more of the tensor pipe than the RTX 40 loop and draws about 2% more power. Under a
  // power cap or heat the extra draw costs as much clock as the pipe gains, so the two tie there; where only the
  // clock's own limit holds the card the pipe is all that counts (+0.7% on a clock-bound RTX 4070 Ti). Which a card
  // is depends on its PC (its limit, its cooling), not its model. So the search reads what holds the clock once a
  // second (clockreasons), R30_READS times from R30_AFTER seconds in, and then decides once, for the whole search:
  // the RTX 30 loop if every reading was clear, else the RTX 40 loop it started in. A reading is clear when no cap,
  // brake or heat is named and the card draws no more than R30_ROOM of its power limit. A reading that fails is
  // not clear: nothing is known, so nothing is changed. The first reading that is not clear ends it at once. The
  // switch is made with nothing queued, about 13 s into the search, so a 5-minute run spends over 95% of its time
  // in the loop chosen. This is a rule on the driver's readings: no loop is timed, and it decides once. A card it
  // leaves in the RTX 40 loop goes on to the loop trial below. PEARL_ROT_R30=0 or 1 pins the loop (the host then
  // reports no forms, so neither runs).
#ifdef PEARL_NVML_OFFSETS
  const double R30_AFTER = 5.0;
  const int R30_READS = 8;
  const double R30_ROOM = 0.95;
  // Two readings name no cap: 0x400, the clock's own limit on drivers that name it, and 0x1 ("GPU idle"), which
  // the driver gives for every second under load on a PC whose host holds the card at a lower clock (an RTX 4060
  // Ti at 2010 MHz and 75 W of 165, 27 November: the RTX 30 loop +0.30% there). Such a card has power to spare,
  // so the pipe is all that counts, as on a clock-bound one. The draw check below still applies.
  const unsigned long long R30_OWN_LIMIT = 0x400ull | 0x1ull;
  bool r30Ask = pearl_host_rule_forms(ctx_) == 2;
  int r30Clear = 0;
  std::chrono::steady_clock::time_point r30Next = searchStart + std::chrono::duration_cast<
      std::chrono::steady_clock::duration>(std::chrono::duration<double>(R30_AFTER));

  // A card that rule leaves in the RTX 40 loop near its power limit can still be faster in the other one: an RTX
  // 4080 at 96% of its limit gained 0.25% in the RTX 30 loop, an RTX 4070 Ti Super at 99% lost 0.22% (22 December).
  // No reading told the two apart for sure, so the search times both loops on the card, while it mines, and keeps
  // the faster: from LOOP_AFTER seconds in, turns of LOOP_LEG counted seconds after LOOP_WARM to settle, in the
  // order 40 30, 30 40, ..., two turns a round.
  // - The launch shapes' trial above can't do it: it asks for 0.3%, and its turns are whole salts that start again
  //   at every job, which an RTX 4060 (35 s a salt) never finishes. Both loops mine the same tile, so a turn here may
  //   end anywhere in a salt, and a new job only pauses it.
  // - Heat ends it, in the RTX 40 loop: the RTX 30 loop's extra watts take minutes to heat a card and cost it clock,
  //   and a turn is 13 s, so on a card heat holds the turns would name the wrong loop.
  // - The middle round is taken, not the mean: another program can take 3% off a single turn.
  // The answer holds for the life of the process, so a core opened again after an LLM prompt goes straight to it;
  // nothing is saved to disk. PEARL_SHAPE_TRIAL=0 turns the trial off.
  const double LOOP_AFTER = 45.0;
  const double LOOP_WARM = 3.0;
  const double LOOP_LEG = 10.0;
  // With both of the app's clock trials on, which restart this one, it finished as late as 1,022 s in simulation.
  const double LOOP_GIVE_UP = 1200.0;
  const int LOOP_EARLY = 4;
  const int LOOP_ROUNDS = 9;
  const int LOOP_HOT = 3;
  const double LOOP_MIN_GAIN = 0.0005;
  const unsigned long long LOOP_HEAT = 0x8ull | 0x20ull | 0x40ull | 0x80ull;
  bool loopTrial = shape_trial_secs_ > 0 && r30Ask;
  int loopTurn = -1;  // -1 while the card warms up
  int loopHot = 0;
  auto loopOf = [](int t) { return (t + 1) / 2 % 2; };  // 0 1, 1 0, 0 1, ...: 1 is the RTX 30 loop
  std::chrono::steady_clock::time_point loopFrom = searchStart;
  double loopWork = 0.0, loopSecs = 0.0;  // what this turn had counted before its last new job
  double loopRate[2] = {0.0, 0.0};
  std::vector<double> loopGains;
  unsigned int loopMem = 0, loopOffsets = 0;
  const bool loopKeep = device_index_ >= 0 && device_index_ < clockreasons::CARDS;
  auto secsSince = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  };
#endif

  // Read the oldest queued batch: count its work toward the hashrate and report a hit.
  auto collect = [&](bool report) -> bool {
    PearlSearchResult r;
    uint64_t attempts = 0;
    char err[256] = {0};
    const bool found = pearl_host_collect(ctx_, &r, &attempts, err, sizeof(err));
    const std::string jid = queued.front();
    queued.pop_front();
    // A CUDA fault mid-search used to vanish here: the loop simply produced no
    // hits and no hashrate, which looks exactly like bad luck. Surface it and
    // stop, rather than spinning on a dead device for ever.
    //
    // failed_ first: setJob reads it to refuse a respawn, and must see it set by
    // the time running_ reads false.
    if (err[0]) {
      failed_ = true;
      if (report) EmitError(err);
      running_ = false;
      return false;
    }
    if (!report) return true;
    // attempts * DAF = multiply-accumulates, which is the unit the network and
    // every other miner reports in. Dividing raw attempts by 1e12 treated one
    // attempt as one hash and under-reported by 65536x at the mainnet profile.
    //
    // And then DIVIDE BY TIME. This emitted work-per-batch for a while, which is
    // not a rate at all: it read as a constant to the last digit no matter how
    // fast the card ran, and any number taken from it was meaningless. Averaged
    // over a short window so a single slow batch does not spike it. Work counts
    // when its batch completes, so the window holds only finished work.
    if (attempts > 0) {
      const auto now = std::chrono::steady_clock::now();
      win_work_ += (double)attempts * PEARL_DAF(profile_);
      legWork += (double)attempts * PEARL_DAF(profile_);
      const double win = std::chrono::duration<double>(now - win_start_).count();
      if (win >= 0.5) {
        EmitHashrate(win_work_ / win / 1e12);
        win_work_ = 0.0;
        win_start_ = now;
      }
    }
    if (found) {
      EmitHit(r, jid);
      // A batch can hold more than one hit; each is its own share.
      PearlSearchResult more;
      while (pearl_host_next_hit(ctx_, &more)) EmitHit(more, jid);
    }
    return true;
  };

  while (running_) {
    // A new job: finish what is queued under the old one, then draw the new one's
    // operands here, on this thread.
    bool fresh = false;
    uint8_t header[PEARL_HEADER_BYTES], target[PEARL_HASH_BYTES];
    std::string fresh_id;
    {
      std::lock_guard<std::mutex> lock(job_mu_);
      if (job_dirty_) {
        memcpy(header, job_header_, sizeof header);
        memcpy(target, job_target_, sizeof target);
        fresh_id = job_id_;
        job_dirty_ = false;
        fresh = true;
      }
    }
    if (fresh) {
      while (!queued.empty())
        if (!collect(true)) return;
#ifdef PEARL_NVML_OFFSETS
      // The loop trial's turn keeps what it has counted; the draw and a new warm-up are left out.
      if (loopTrial && loopTurn >= 0 && !legWarm) {
        loopWork += legWork;
        loopSecs += secsSince(legStart);
      }
#endif
      // Every job after the first is drawn at the next salt this core owns, not
      // back at salt_base_. A pool re-sends the job it is on after a reconnect,
      // and the dev fee's login switch can hand over the same header, so going
      // back to salt_base_ would search that salt again and resubmit every share
      // it had already found, which the pool rejects as duplicates. Salts only
      // grow, in steps of the stride, so the cards' spaces stay disjoint.
      if (drawn) salt += salt_stride_;
      pearl_host_set_job_salted(ctx_, header, target, salt);
      job_id = fresh_id;
      drawn = true;
      nonce = 0;
      // A trial turn starts again after a new job's draw: the draw is not the shape's.
      legStart = std::chrono::steady_clock::now();
      legWork = 0.0;
      legWarm = true;
    }
    if (!drawn) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    uint64_t regions = 0;
    char err[256] = {0};
    if (!pearl_host_submit(ctx_, nonce, BATCH, &regions, err, sizeof(err))) {
      // Failed like a collect error: set before running_ clears, so setJob will
      // not respawn a search on a context that is probably dead.
      failed_ = true;
      EmitError(err[0] ? err : "the search could not queue a batch");
      running_ = false;
      break;
    }
    queued.push_back(job_id);
#ifdef PEARL_NVML_OFFSETS
    if (r30Ask && std::chrono::steady_clock::now() >= r30Next) {
      r30Next = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      unsigned long long mask = 0;
      unsigned int mw = 0, limitMw = 0;
      const bool read = clockreasons::Read(device_index_, &mask, &mw, &limitMw);
      const bool clear = read && (mask & ~R30_OWN_LIMIT) == 0 && (double)mw <= R30_ROOM * (double)limitMw;
      if (!clear) {
        // Decided: the RTX 40 loop, which is running.
        r30Ask = false;
        if (getenv("PEARL_ROT_LOG"))
          fprintf(stderr, "[pearl] GPU %d: clock event reasons 0x%llx%s, %.1f W of %.1f: the rotation fold stays on "
                          "the RTX 40 loop%c",
                  device_index_, mask, read ? "" : ", not read", mw / 1000.0, limitMw / 1000.0, 10);
      } else if (++r30Clear >= R30_READS) {
        // Decided: the RTX 30 loop, from here on. There is nothing left to time.
        r30Ask = false;
        loopTrial = false;
        while (!queued.empty())
          if (!collect(true)) return;
        if (pearl_host_set_shape(ctx_, 1))
          fprintf(stderr, "[pearl] GPU %d: only its clock limit holds its clock (0x%llx, %.0f W of %.0f): the rotation "
                          "fold runs the RTX 30 loop%c",
                  device_index_, mask, mw / 1000.0, limitMw / 1000.0, 10);
      }
    }
#endif
    // Advance by what the batch covers. (A hit no longer ends a batch early: the
    // fold searches the whole batch and lists its hits.)
    nonce += regions;
#ifdef PEARL_NVML_OFFSETS
    if (loopTrial) {
      int next = -1;  // the loop to go on in, set when a turn or the trial ends
      if (secsSince(searchStart) >= LOOP_GIVE_UP) {
        loopTrial = false;
        next = 0;
        fprintf(stderr, "[pearl] GPU %d: the rotation fold loop trial did not finish in %.0f s. Mining with the RTX 40 "
                        "loop\n", device_index_, LOOP_GIVE_UP);
      } else if (loopTurn < 0) {
        const int kept = loopKeep ? clockreasons::loopKept[device_index_].load() : 0;
        if (!r30Ask && kept) {
          loopTrial = false;
          next = kept - 1;
          if (getenv("PEARL_ROT_LOG"))
            fprintf(stderr, "[pearl] GPU %d: mining with the RTX %d loop, the faster one when both were timed\n",
                    device_index_, next == 1 ? 30 : 40);
        } else if (!r30Ask && secsSince(loopFrom) >= LOOP_AFTER) {
          // The first turn is in the loop that is running, the RTX 40 one.
          loopTurn = 0;
          loopHot = 0;
          loopGains.clear();
          loopWork = loopSecs = 0.0;
          loopMem = clockreasons::MemClock(device_index_);
          loopOffsets = loopKeep ? clockreasons::offsetSets[device_index_].load() : 0;
          legStart = std::chrono::steady_clock::now();
          legWork = 0.0;
          legWarm = true;
        }
      } else if (legWarm) {
        if (secsSince(legStart) >= LOOP_WARM) {
          while (!queued.empty())
            if (!collect(true)) return;
          legStart = std::chrono::steady_clock::now();
          legWork = 0.0;
          legWarm = false;
        }
      } else if (loopSecs + secsSince(legStart) >= LOOP_LEG) {
        // Asked while the queued batches run, so the card doesn't wait for the driver.
        unsigned long long mask = 0;
        unsigned int mw = 0, limitMw = 0;
        const bool read = clockreasons::Read(device_index_, &mask, &mw, &limitMw);
        const unsigned int mem = clockreasons::MemClock(device_index_);
        while (!queued.empty())
          if (!collect(true)) return;
        const int ran = loopOf(loopTurn);
        loopRate[ran] = (loopWork + legWork) / (loopSecs + secsSince(legStart));
        loopWork = loopSecs = 0.0;
        if (getenv("PEARL_ROT_LOG"))
          fprintf(stderr, "[pearl] GPU %d: loop trial turn %d: RTX %d loop %.3f TH/s, 0x%llx%s, %.1f W of %.1f\n",
                  device_index_, loopTurn, ran == 1 ? 30 : 40, loopRate[ran] / 1e12, mask, read ? "" : " (not read)",
                  mw / 1000.0, limitMw / 1000.0);
        if (read && (mask & LOOP_HEAT) != 0) loopHot++;
        loopTurn++;
        if (loopTurn % 2 == 0) loopGains.push_back(loopRate[0] > 0.0 ? loopRate[1] / loopRate[0] - 1.0 : 0.0);
        const int n = (int)loopGains.size();
        const int ahead = (int)std::count_if(loopGains.begin(), loopGains.end(), [](double g) { return g > 0.0; });
        next = loopOf(loopTurn);
        if (loopMem == 0) loopMem = mem;
        if ((mem != 0 && mem != loopMem)
            || (loopKeep && clockreasons::offsetSets[device_index_].load() != loopOffsets)) {
          // The app's memory clock trial (shared/memClockTrial) does this every 75 s of a card's first 5 minutes, and
          // its core clock offset trial (shared/coreOffsetTrial, off by default) about as often.
          loopTurn = -1;
          loopFrom = std::chrono::steady_clock::now();
          next = 0;
        } else if (loopHot >= LOOP_HOT) {
          loopTrial = false;
          next = 0;
          fprintf(stderr, "[pearl] GPU %d: heat or a power brake holds its clock (0x%llx): the rotation fold stays on "
                          "the RTX 40 loop\n", device_index_, mask);
        } else if (loopTurn % 2 == 0 && (n >= LOOP_ROUNDS || (n >= LOOP_EARLY && (ahead == 0 || ahead == n)))) {
          std::sort(loopGains.begin(), loopGains.end());
          const double mid = (loopGains[(n - 1) / 2] + loopGains[n / 2]) / 2.0;
          next = mid > LOOP_MIN_GAIN && ahead * 3 >= n * 2 ? 1 : 0;
          loopTrial = false;
          if (loopKeep) clockreasons::loopKept[device_index_] = next + 1;
          fprintf(stderr, "[pearl] GPU %d: timed both rotation fold loops: the RTX 30 loop %+.2f%% against the RTX 40 "
                          "loop, ahead in %d of %d rounds. Mining with the RTX %d loop\n",
                  device_index_, mid * 100.0, ahead, n, next == 1 ? 30 : 40);
        }
      }
      if (next >= 0) {
        while (!queued.empty())
          if (!collect(true)) return;
        pearl_host_set_shape(ctx_, next);
        legStart = std::chrono::steady_clock::now();
        legWork = 0.0;
        legWarm = true;
      }
    }
#endif
    const double legSecs =
        trial ? std::chrono::duration<double>(std::chrono::steady_clock::now() - legStart).count()
              : 0.0;
    // The salt's end: the redraw below runs when the next batch would pass the span, and the rotation fold's
    // batches do not divide it (2688 tiles a batch on a 5080, 697,344 a salt), so nonce never reached span and
    // its trial turns never ended (goal-nv50v). Where batches divide the span this is nonce >= span, as before.
    const bool saltEnd = nonce >= span || nonce + regions > span;
    if (saltEnd && waiting
        && std::chrono::steady_clock::now() - searchStart >= std::chrono::seconds(shape_trial_delay_secs_)) {
      // The delay has passed: the trial starts at this salt's end, as it used to start with the search. The
      // batches queued now ran in the rule's shape, which is also the first turn's, so nothing is drained.
      waiting = false;
      trial = true;
      trialStart = legStart = std::chrono::steady_clock::now();
      legWork = 0.0;
      legWarm = true;
    } else if (saltEnd && trial && legWarm && legSecs >= WARM) {
      // The end of a turn's warm-up: finish its batches, then start counting.
      while (!queued.empty())
        if (!collect(true)) return;
      legStart = std::chrono::steady_clock::now();
      legWork = 0.0;
      legWarm = false;
    } else if (saltEnd && trial && !legWarm && legSecs >= LEG) {
      // The end of a trial turn: finish its batches, then time it.
      while (!queued.empty())
        if (!collect(true)) return;
      const auto now = std::chrono::steady_clock::now();
      const double secs = std::chrono::duration<double>(now - legStart).count();
      legRates[turnShape(round, turn)].push_back(secs > 0 ? legWork / secs : 0.0);
      if (++turn == nShapes) {
        turn = 0;
        round++;
      }
      int next;
      // A turn ends on a whole salt, and the rotation fold's salts take 4 to 7 s on an RTX 50 card, not the RTX 30
      // fold's fraction of LEG: its rounds counted for 4 s turns took 7 to 10 minutes, and a 300 s run never saw the
      // verdict (goal-nv50v). So the trial also ends at a round's end once it has run shapeTrialSecs and 3 rounds.
      const double trialSecs = std::chrono::duration<double>(now - trialStart).count();
      if (round < rounds && !(turn == 0 && round >= 3 && trialSecs >= shape_trial_secs_)) {
        next = turnShape(round, turn);
      } else {
        trial = false;
        next = 0;
        double bestGain = TRIAL_MIN_GAIN;
        std::string rows;
        for (int i = 1; i < nShapes; i++) {
          double sum = 0.0;
          int ahead = 0, n = 0;
          for (size_t r = 0; r < legRates[i].size() && r < legRates[0].size(); r++) {
            if (legRates[0][r] <= 0) continue;
            const double ratio = legRates[i][r] / legRates[0][r];
            sum += ratio - 1.0;
            ahead += ratio > 1.0;
            n++;
          }
          const double gain = n ? sum / n : 0.0;
          if (n && gain > bestGain && ahead * 3 >= n * 2) {
            bestGain = gain;
            next = i;
          }
          char row[160];
          snprintf(row, sizeof row, "%s{\"shape\":\"%s\",\"pct\":%.3f,\"ahead\":%d,\"rounds\":%d}",
                   rows.empty() ? "" : ",", ShapeName(i).c_str(), gain * 100.0, ahead, n);
          rows += row;
        }
        EmitShape("{\"shape\":\"" + ShapeName(next) + "\",\"rule\":\"" + ShapeName(0)
                  + "\",\"trial\":[" + rows + "]}");
      }
      if (pearl_host_set_shape(ctx_, next)) shape_now_ = next;
      legStart = std::chrono::steady_clock::now();
      legWork = 0.0;
      legWarm = true;
    }
    if (nonce + regions > span) {
      // goal-arc31: a batch that does not divide the span (the SYCL core's xmx8w takes 384 column offsets at full
      // speed) redraws before it would run past the salt's last valid column. For one that divides it, as every
      // other core's does, this is the old nonce >= span.
      // The next salt THIS core owns, not simply the next one: on a multi-card
      // rig the stride is the card count, so the cards never collide. The redraw
      // queues behind the batches already queued, and the host knows the new
      // a_seed without waiting for it (see pearl_host_reseed).
      salt += salt_stride_;
      pearl_host_reseed(ctx_, salt);
      nonce = 0;
    }
    if (queued.size() >= DEPTH && !collect(true)) return;
  }
  // Stopping: let the queued batches finish, unreported, before the context goes.
  while (!queued.empty())
    if (!collect(false)) break;
}

void PearlCore::EmitHit(const PearlSearchResult &r, const std::string &job_id) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  if (!on_hit_) return;
  PearlSearchResult *copy = new PearlSearchResult(r);
  std::string *jid = new std::string(job_id);
  on_hit_.BlockingCall(copy, [jid](Napi::Env env, Napi::Function cb,
                                   PearlSearchResult *res) {
    Napi::Object o = Napi::Object::New(env);
    o.Set("jobId", Napi::String::New(env, *jid));
    o.Set("nonce", Napi::Number::New(env, (double)res->nonce));
    // The salt identifies the operand draw, which the host needs to rebuild the
    // Merkle proof the pool verifies the share with.
    o.Set("salt", Napi::Number::New(env, (double)res->salt));
    o.Set("jackpotHash",
          Napi::Buffer<uint8_t>::Copy(env, res->jackpot_hash, PEARL_HASH_BYTES));
    // Seeds travel as hex, which is what the Stratum submit expects.
    char hex[PEARL_HASH_BYTES * 2 + 1];
    auto to_hex = [&](const uint8_t *b) {
      for (int i = 0; i < PEARL_HASH_BYTES; i++) sprintf(hex + i * 2, "%02x", b[i]);
      hex[PEARL_HASH_BYTES * 2] = 0;
      return std::string(hex);
    };
    o.Set("aSeed", Napi::String::New(env, to_hex(res->a_seed)));
    o.Set("bSeed", Napi::String::New(env, to_hex(res->b_seed)));
    o.Set("proof", Napi::Buffer<uint8_t>::Copy(env, res->proof.data(), res->proof.size()));

    // The share proof, carried with this hit rather than read back later --
    // the search does not stop, and a later hit would overwrite a shared one.
    auto side = [&](const PearlProofSide &p) {
      Napi::Object s = Napi::Object::New(env);
      Napi::Array idx = Napi::Array::New(env, p.leaf_indices.size());
      for (size_t i = 0; i < p.leaf_indices.size(); i++) {
        idx.Set((uint32_t)i, Napi::Number::New(env, p.leaf_indices[i]));
      }
      s.Set("leafIndices", idx);
      s.Set("leafData", Napi::Buffer<uint8_t>::Copy(env, p.leaves.data(), p.leaves.size()));
      s.Set("siblings", Napi::Buffer<uint8_t>::Copy(env, p.siblings.data(), p.siblings.size()));
      s.Set("root", Napi::Buffer<uint8_t>::Copy(env, p.root, PEARL_HASH_BYTES));
      s.Set("totalLeaves", Napi::Number::New(env, (double)p.total_leaves));
      return s;
    };
    o.Set("proofA", side(res->proof_a));
    o.Set("proofBt", side(res->proof_bt));
    cb.Call({o});
    delete jid;
    delete res;
  });
}

// Telemetry must never be able to stall the search. Emitting one of these per
// batch -- several hundred a second -- wedged the worker thread inside
// BlockingCall after a few thousand calls: the GPU went to 0% and the miner
// simply stopped, with no error and no hits, looking exactly like bad luck.
//
// Two changes stop that. The caller now windows these to about two a second,
// and this is a NON-blocking call: if the queue is backed up the sample is
// dropped. A missing hashrate sample costs nothing; a blocked miner costs
// everything.
void PearlCore::EmitHashrate(double th) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  if (!on_hashrate_) return;
  double *v = new double(th);
  napi_status st =
      on_hashrate_.NonBlockingCall(v, [](Napi::Env env, Napi::Function cb, double *d) {
        cb.Call({Napi::Number::New(env, *d)});
        delete d;
      });
  if (st != napi_ok) delete v;  // dropped: free what the callback would have
}

// The trial's outcome, as JSON: the shape kept, the rule's, and each other shape's mean
// change against the rule's in percent, the rounds it led and the rounds counted. The app
// caches the pick for this card.
void PearlCore::EmitShape(const std::string &json) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  if (!on_shape_) return;
  std::string *m = new std::string(json);
  napi_status st = on_shape_.NonBlockingCall(m, [](Napi::Env env, Napi::Function cb, std::string *s) {
    cb.Call({Napi::String::New(env, *s)});
    delete s;
  });
  if (st != napi_ok) delete m;
}

// Every error names the card: on a multi-card rig "misaligned address" alone
// does not say which GPU stopped.
void PearlCore::EmitError(const std::string &msg) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  if (!on_error_) return;
  std::string *m = new std::string("GPU " + std::to_string(device_index_) + ": " + msg);
  on_error_.BlockingCall(m, [](Napi::Env env, Napi::Function cb, std::string *s) {
    cb.Call({Napi::Error::New(env, *s).Value()});
    delete s;
  });
}

// { index, name } for the card this core opened — the host shows this rather
// than its own guess, so the name on screen is the card doing the work.
Napi::Value PearlCore::GetDevice(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  Napi::Object out = Napi::Object::New(env);
  out.Set("index", Napi::Number::New(env, device_index_));
  out.Set("name", Napi::String::New(env, device_name_));
  // The fold, for logs and probes (verify-hits.js prints it). The host's readDevice
  // takes only index and name.
  out.Set("fold", Napi::String::New(env, pearl_host_fold_name(ctx_)));
#ifdef PEARL_HOST_MEM_INFO
  // The card's memory and its use, in whole MB, where the host knows them:
  // the Intel host's own allocations, the AMD host's whole-card use when it
  // opened the card. Left out otherwise, and after stop().
  uint64_t mem_total = 0, mem_used = 0;
  if (pearl_host_mem_info(ctx_, &mem_total, &mem_used)) {
    out.Set("memTotalMb", Napi::Number::New(env, (double)(mem_total >> 20)));
    out.Set("memUsedMb", Napi::Number::New(env, (double)(mem_used >> 20)));
  }
#endif
  return out;
}

// The k this card mines (cardK may have raised it), which the host builds this
// card's config52, job_key, share bound and proofs from. A core built before
// this has no `k`, and the host then uses its own profile's.
Napi::Value PearlCore::GetK(const Napi::CallbackInfo &info) {
  return Napi::Number::New(info.Env(), profile_.k);
}

// The m this card mines (cardK may have lowered it: pearl_host_card_m), which the host builds this card's
// proofs and hit offsets from. A core built before this has no `m`, and the host then uses its own profile's.
Napi::Value PearlCore::GetM(const Napi::CallbackInfo &info) {
  return Napi::Number::New(info.Env(), profile_.m);
}

// Why the card mines the profile's k when it could mine a larger one, or "".
Napi::Value PearlCore::GetKNote(const Napi::CallbackInfo &info) {
  return Napi::String::New(info.Env(), k_note_);
}

// The tile this card mines when it is not the profile's: { rows, cols }, or undefined.
Napi::Value PearlCore::GetTile(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (tile_rows_.empty()) return env.Undefined();
  Napi::Object out = Napi::Object::New(env);
  Napi::Array rows = Napi::Array::New(env, tile_rows_.size());
  for (size_t i = 0; i < tile_rows_.size(); i++) rows.Set((uint32_t)i, Napi::Number::New(env, tile_rows_[i]));
  Napi::Array cols = Napi::Array::New(env, tile_cols_.size());
  for (size_t i = 0; i < tile_cols_.size(); i++) cols.Set((uint32_t)i, Napi::Number::New(env, tile_cols_[i]));
  out.Set("rows", rows);
  out.Set("cols", cols);
  return out;
}

// Whether the host must check this card's hits before sending them (see checkHits).
Napi::Value PearlCore::GetUntested(const Napi::CallbackInfo &info) {
  return Napi::Boolean::New(info.Env(), untested_);
}

// The names of the launch shapes this card can run, the rule's first; [] where there is
// nothing to choose.
Napi::Value PearlCore::GetShapes(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const int n = ctx_ ? pearl_host_shape_count(ctx_) : 0;
  Napi::Array out = Napi::Array::New(env, n);
  for (int i = 0; i < n; i++) out.Set((uint32_t)i, Napi::String::New(env, ShapeName(i)));
  return out;
}

// The shape this card runs now, or "" where there is nothing to choose.
Napi::Value PearlCore::GetShape(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!ctx_ || pearl_host_shape_count(ctx_) == 0) return Napi::String::New(env, "");
  return Napi::String::New(env, ShapeName(shape_now_));
}

Napi::Object PearlCore::Init(Napi::Env env, Napi::Object exports) {
  Napi::Function func =
      DefineClass(env, "PearlCore",
                  {InstanceMethod("setJob", &PearlCore::SetJob),
                   InstanceMethod("stop", &PearlCore::Stop),
                   InstanceMethod("on", &PearlCore::On),
                   InstanceAccessor("device", &PearlCore::GetDevice, nullptr),
                   InstanceAccessor("k", &PearlCore::GetK, nullptr),
                   InstanceAccessor("m", &PearlCore::GetM, nullptr),
                   InstanceAccessor("kNote", &PearlCore::GetKNote, nullptr),
                   InstanceAccessor("tile", &PearlCore::GetTile, nullptr),
                   InstanceAccessor("untested", &PearlCore::GetUntested, nullptr),
                   InstanceAccessor("shapes", &PearlCore::GetShapes, nullptr),
                   InstanceAccessor("shape", &PearlCore::GetShape, nullptr)});
  exports.Set("PearlCore", func);
  return exports;
}

Napi::Value CreateCore(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  Napi::Object exports = env.Global().Get("__pearl_exports").As<Napi::Object>();
  Napi::Function ctor = exports.Get("PearlCore").As<Napi::Function>();
  // Both arguments: the profile, and the core options (deviceIndex). Forwarding
  // only the first silently dropped the card choice on the floor.
  return ctor.New({info.Length() > 0 ? info[0] : env.Undefined(),
                   info.Length() > 1 ? info[1] : env.Undefined()});
}

#ifdef PEARL_NVML_OFFSETS
// ---- The core clock offset ---------------------------------------------------
//
// An offset moves a card's whole clock-to-voltage curve: at +100 MHz it runs each
// voltage 100 MHz faster. A card held at a power limit then gets more clock for
// the same watts, which is where the fold's rate comes from (benchmark.md, "core
// clock offset on the RTX 4090"). nvidia-smi has no switch for it, so this calls
// NVML, the library nvidia-smi itself is built on.
//
// NVML is opened at run time and its functions looked up by name. The addon so
// has no link-time dependency on it, and loads on a machine that has none: these
// two functions then answer { ok: false } and everything else works. Nothing here
// throws into JS, whatever it is handed.
//
// The types below are NVIDIA's, from nvml.h (API version 13), declared here
// rather than included: the CUDA 12.8 toolkit the release is built with has an
// nvml.h older than these two calls.
namespace nvml {

typedef struct nvmlDevice_st *Device;  // nvmlDevice_t
typedef int Return;                    // nvmlReturn_t, an enum
// nvmlClockOffset_v1_t. Its two enums (nvmlClockType_t, nvmlPstates_t) are ints.
struct ClockOffset {
  unsigned int version;
  int type;
  int pstate;
  int clockOffsetMHz;
  int minClockOffsetMHz;
  int maxClockOffsetMHz;
};
// nvmlClockOffset_v1, which is NVML_STRUCT_VERSION(ClockOffset, 1): the struct's
// size with the version in the top byte, 0x1000018.
const unsigned int kClockOffsetV1 = (unsigned int)(sizeof(ClockOffset) | (1U << 24U));
const int kClockGraphics = 0;  // NVML_CLOCK_GRAPHICS: the core clock, not the memory's
const int kPstate0 = 0;        // NVML_PSTATE_0: full performance, the state a card mines in
const Return kSuccess = 0;     // NVML_SUCCESS

struct Api {
  Return (*init)() = nullptr;                                 // nvmlInit_v2
  Return (*shutdown)() = nullptr;                             // nvmlShutdown
  Return (*handleByIndex)(unsigned int, Device *) = nullptr;  // nvmlDeviceGetHandleByIndex_v2
  Return (*getOffsets)(Device, ClockOffset *) = nullptr;      // nvmlDeviceGetClockOffsets
  Return (*setOffsets)(Device, ClockOffset *) = nullptr;      // nvmlDeviceSetClockOffsets
  const char *(*errorString)(Return) = nullptr;               // nvmlErrorString
  // Why there is nothing to call: no library, or one too old to have a function.
  std::string missing;
};

void *OpenLibrary() {
#ifdef _WIN32
  // From System32 only, where the driver installs it: never an nvml.dll that
  // happens to sit beside the app or on PATH.
  return (void *)LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
  return dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
}

void *Find(void *lib, const char *name) {
#ifdef _WIN32
  return (void *)GetProcAddress((HMODULE)lib, name);
#else
  return dlsym(lib, name);
#endif
}

// Opened once and kept for the life of the process.
Api LoadApi() {
  Api api;
  void *lib = OpenLibrary();
  if (!lib) {
    api.missing = "the NVIDIA management library (NVML) is not installed";
    return api;
  }
  const char *lost = nullptr;
  auto find = [&](const char *name) -> void * {
    void *p = Find(lib, name);
    if (!p && !lost) lost = name;
    return p;
  };
  api.init = reinterpret_cast<Return (*)()>(find("nvmlInit_v2"));
  api.shutdown = reinterpret_cast<Return (*)()>(find("nvmlShutdown"));
  api.handleByIndex =
      reinterpret_cast<Return (*)(unsigned int, Device *)>(find("nvmlDeviceGetHandleByIndex_v2"));
  api.getOffsets =
      reinterpret_cast<Return (*)(Device, ClockOffset *)>(find("nvmlDeviceGetClockOffsets"));
  api.setOffsets =
      reinterpret_cast<Return (*)(Device, ClockOffset *)>(find("nvmlDeviceSetClockOffsets"));
  api.errorString = reinterpret_cast<const char *(*)(Return)>(find("nvmlErrorString"));
  if (lost) {
    api.missing = std::string("this NVIDIA driver's NVML has no ") + lost
                  + ": the driver is too old for clock offsets";
  }
  return api;
}

const Api &GetApi() {
  static const Api api = LoadApi();
  return api;
}

// What a call left behind: nothing, or the words for the log and NVML's own code
// (0 when the failure is not NVML's).
struct Failure {
  std::string error;
  Return code = 0;
};

// A failure of the caller's, not NVML's.
Failure Refused(const char *why) {
  Failure f;
  f.error = why;
  return f;
}

// Run `fn` on card `index`, between nvmlInit and nvmlShutdown. NVML counts its
// inits, so this never ends a session something else in the process holds.
template <typename F>
Failure WithDevice(unsigned int index, const char *what, F fn) {
  const Api &api = GetApi();
  Failure f;
  if (!api.missing.empty()) {
    f.error = api.missing;
    return f;
  }
  auto fail = [&](const char *step, Return r) {
    const char *said = api.errorString(r);
    f.error = std::string(step) + ": " + (said ? said : "unknown NVML error");
    f.code = r;
  };
  Return r = api.init();
  if (r != kSuccess) {
    fail("nvmlInit", r);
    return f;
  }
  Device dev = nullptr;
  r = api.handleByIndex(index, &dev);
  if (r != kSuccess) fail("no such card", r);
  if (f.error.empty()) {
    r = fn(api, dev);
    if (r != kSuccess) fail(what, r);
  }
  api.shutdown();
  return f;
}

ClockOffset Blank() {
  ClockOffset info = {};
  info.version = kClockOffsetV1;
  info.type = kClockGraphics;
  info.pstate = kPstate0;
  return info;
}

Napi::Object Answer(Napi::Env env, const Failure &f) {
  Napi::Object out = Napi::Object::New(env);
  out.Set("ok", Napi::Boolean::New(env, f.error.empty()));
  if (!f.error.empty()) {
    out.Set("error", Napi::String::New(env, f.error));
    out.Set("code", Napi::Number::New(env, f.code));
  }
  return out;
}

// A card index from JS: a whole number from 0 up. -1 for anything else.
int CardIndex(const Napi::CallbackInfo &info) {
  if (info.Length() < 1 || !info[0].IsNumber()) return -1;
  const double d = info[0].As<Napi::Number>().DoubleValue();
  if (!(d >= 0 && d <= 1024) || d != (double)(int)d) return -1;
  return (int)d;
}

// getClockOffset(cardIndex): the card's core clock offset on P-state 0 and the
// range the driver allows, all in MHz.
Napi::Value GetClockOffset(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const int index = CardIndex(info);
  if (index < 0) return Answer(env, Refused("the card index must be a whole number"));
  ClockOffset got = Blank();
  const Failure f = WithDevice((unsigned int)index, "reading the clock offset",
                               [&](const Api &api, Device dev) { return api.getOffsets(dev, &got); });
  Napi::Object out = Answer(env, f);
  if (f.error.empty()) {
    out.Set("mhz", Napi::Number::New(env, got.clockOffsetMHz));
    out.Set("min", Napi::Number::New(env, got.minClockOffsetMHz));
    out.Set("max", Napi::Number::New(env, got.maxClockOffsetMHz));
  }
  return out;
}

// setClockOffset(cardIndex, mhz): set the card's core clock offset on P-state 0.
// The driver refuses a value outside its range, and a caller without root or
// administrator rights (NVML_ERROR_NO_PERMISSION, code 4).
Napi::Value SetClockOffset(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const int index = CardIndex(info);
  if (index < 0) return Answer(env, Refused("the card index must be a whole number"));
  double mhz = 0.0;
  const bool given = info.Length() > 1 && info[1].IsNumber();
  if (given) mhz = info[1].As<Napi::Number>().DoubleValue();
  if (!given || !(mhz >= -100000 && mhz <= 100000) || mhz != (double)(int)mhz) {
    return Answer(env, Refused("the offset must be a whole number of MHz"));
  }
  ClockOffset want = Blank();
  want.clockOffsetMHz = (int)mhz;
  const Failure f = WithDevice((unsigned int)index, "setting the clock offset",
                               [&](const Api &api, Device dev) { return api.setOffsets(dev, &want); });
  if (f.error.empty() && index < clockreasons::CARDS) clockreasons::offsetSets[index]++;
  return Answer(env, f);
}

}  // namespace nvml
#endif  // PEARL_NVML_OFFSETS

Napi::Object InitAll(Napi::Env env, Napi::Object exports) {
  PearlCore::Init(env, exports);
  env.Global().Set("__pearl_exports", exports);
  exports.Set("createCore", Napi::Function::New(env, CreateCore));
#ifdef PEARL_NVML_OFFSETS
  exports.Set("getClockOffset", Napi::Function::New(env, nvml::GetClockOffset));
  exports.Set("setClockOffset", Napi::Function::New(env, nvml::SetClockOffset));
#endif
  return exports;
}

}  // namespace

NODE_API_MODULE(pearl_core, InitAll)
