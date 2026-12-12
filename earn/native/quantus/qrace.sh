#!/bin/bash
# qrace.sh: our Quantus core against SRBMiner, PeakMiner and OneZeroMiner on one Salad PC (NVIDIA or AMD), taking
# turns on the same card, all mining to WALLET on a real pool. A box's container command fetches this file at SCRIPT_SHA (default BASE_SHA) and
# runs it, as qbox.sh's boxes do.
#
#   1. the card: name, driver, compute capability or gfx target, power limit
#   2. setup: apt packages, Node 22 (checked by SHA-256), tweetnacl for the CLI (and node-addon-api on AMD), on
#      NVIDIA CUDA 12.8.1's compiler from NVIDIA's archives, pinned as in qbox.sh; SRBMiner SRB_VER (checked by MD5);
#      on NVIDIA, when LEGS has them, PeakMiner PEAK_VER and OneZeroMiner OZM_VER (checked by SHA-256)
#   3. the repo at BASE_SHA, and this card's core: cuda/build.sh <cc> or amd/build.sh gpu <gfx>; on an RTX 30 card first
#      cuda/sm86/build.py, as CI runs it, so the core embeds the patched kernel (SM86=0 leaves it out); on an RTX 40
#      card the same with --arch sm_89 (SM89=0 leaves it out); on an RTX 50 card with --arch sm_120, and with CU13=1 once
#      more with CUDA 13.3's nvcc for the CUDA 13 core (SM120=0 leaves both out). CUBIN_TRY=1: when build.py built a patched kernel whose
#      hash is not listed yet (it leaves it as .unverified), the core runs that file (QUANTUS_CUDA_CUBIN_FILE) in
#      verify-core and the race, which is how a new hash is checked on a card before its line is added
#   4. verify: verify-core.js on card 0 (the five checks). If it fails, ours is not raced; SRBMiner still is.
#   5. race: the legs in LEGS (default "ours srb srb ours"). Each runs WARM seconds unmeasured, then SECS seconds in
#      which the miner's displayed rate and share counts are read every 10 s and the card every 5 s (NVIDIA). Ours is
#      the app's CLI (--coin quantus) with the core just built; srb, peak and ozm are SRBMiner, PeakMiner and
#      OneZeroMiner, each its own release binary, read through its own API. All log in to POOL (or POOL2 when POOL's
#      port can't be reached) as WALLET, workers WORKER-<leg>. PeakMiner mines Quantus on AMD only on RX 400, 500 and
#      5000 cards, and OneZeroMiner on NVIDIA only, so on AMD their legs are skipped and logged as not supported.
#      Each leg ends with
#        leg <name> result mean=<MH/s> n=<samples> acc=<a> rej=<r> clk=<MHz> w=<W> t=<C>
#      acc and rej count the whole leg, warm-up included.
#
# Then it sleeps, so the logs can be read. Every line is "[nvtest] HH:MM:SS <text>" ("[amdtest]" on AMD), at most
# about 400 characters. Nothing here prints environment variables.
#
# Environment: BASE_SHA (required), WALLET (required), WORKER (default qrace), POOL (us.quantus.herominers.com:1155),
# POOL2 (qtc-us.kryptex.network:7049), LEGS, WARM (30), SECS (90), STAGES (default "verify race"), SRB_VER (3.9.5),
# SRB_MD5 (that release's own .tar.md5), DEFS (extra nvcc -D flags), QH_CFLAGS (extra AMD flags), SM86, SM89 and
# CUBIN_TRY (step 3). MOCK=<difficulty>: each leg mines to a local tools/mockpool.js at that share difficulty instead
# of POOL, and ends with "leg NAME mock valid=.. all=.. in ..s: <MH/s> from shares", the rate the shares prove.
#
# CU13=1 (NVIDIA): also CUDA 13.3.1's compiler, and quantus_cuda_cu13.node built with it for sm_120 beside the 12.8
# core in earn/native/quantus/build, where the CLI's loader looks. verify-core runs on both. Leg "ours13" runs the CLI
# with no QUANTUS_CORE_PATH, so the loader picks the build from nvidia-smi as the app does (the CUDA 13 one on an RTX
# 50 with driver 580+, else the 12.8 one) and says which; "ours" stays the 12.8 core by path. CU13_VARIANT, when set,
# is passed to "ours13" as QUANTUS_CORE_VARIANT (cu13 forces the CUDA 13 build first, to see its fallback).
#
# REF_SHA: another commit of the repo, fetched to /opt/llmjob-ref and built the same way (its own patched kernel on
# RTX 30 and 40 when its .ref lists it, and its CUDA 13 core with CU13=1). Leg "ref" is that commit's CLI with that
# commit's core, as "ours" is this one's; "ref13" is that commit's CLI with its loader picking the build, as "ours13".
# LEGS="ours ref srb srb ref ours" times a change against the commit before it on the same PC, with both mining on
# the pool, which also works when the change is to the interface between the app and its cores. Leg "twin" is the
# reference build again under its own name, an A/A control.
#
# OURS_HAND, ALT_HAND (NVIDIA, trials): extra key=value options for the RTX 20-40 hand body (build.py's
# QC_HAND_EXTRA). OURS_HAND changes this commit's build; ALT_HAND builds this commit a second time in /opt/llmjob-alt,
# verify-core runs on it too, and leg "alt" races it. Set QC_TRIAL_UNLISTED=1 with them so build.py embeds a kernel
# whose hash is not listed yet.
set -u
RREF=/opt/llmjob-ref
RALT=/opt/llmjob-alt
VERIFIED_ALT=0
export DEBIAN_FRONTEND=noninteractive
if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then V=nv; TAGN=nvtest; else V=amd; TAGN=amdtest; export PATH="$PATH:/opt/rocm/bin"; fi
R=/opt/llmjob
Q=$R/earn/native/quantus
CUDA=/opt/cuda
NODE=/opt/node
NM=/opt/nm
SRBD=/opt/srb
RD=https://developer.download.nvidia.com/compute/cuda/redist
NVCC_VER=V12.8.93
CUDA_PARTS="cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz|9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz|8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz|0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
cuda_nvdisasm/linux-x86_64/cuda_nvdisasm-linux-x86_64-12.8.90-archive.tar.xz|8ac63f4079c47707ec958af3a97ceeb18194e16827a2766058f5872f6c3412ae"
NODE_TGZ=node-v22.23.2-linux-x64.tar.xz
NODE_SHA=d60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307
# SRBMiner by its release's own .tar.md5. Until 11 Dec: 3.8.9, ced48cbc4ff4a70b7da78835f9aaf0ae.
SRB_VER=${SRB_VER:-3.9.5}; SRB_MD5=${SRB_MD5:-7ba8e96d371eb6a741fd039b34f68b50}
# PeakMiner's linux-x86_64 binary by the SHA-256 in its release notes; OneZeroMiner publishes none, so GitHub's asset
# digest. The same pins as earn/tuning/salad/bench.sh's Pearl races.
PEAK_VER=2.22.5; PEAK_SHA256=f9595e35e54106e715eabf6a34883980b6235193959df89e4cf5fd4c8aaa0951
OZM_VER=1.8.7; OZM_SHA256=01b5ebfcba19dbc5ae449af917831accaec8b2de7e26c813ae720fa108585a00
PEAKD=/opt/peak
OZMD=/opt/ozm
POOL=${POOL:-us.quantus.herominers.com:1155}
POOL2=${POOL2:-qtc-us.kryptex.network:7049}
WORKER=${WORKER:-qrace}
WARM=${WARM:-30}
SECS=${SECS:-90}
LEGS=${LEGS:-ours srb srb ours}
VERIFIED=0
CU13=${CU13:-0}
CUDA13=/opt/cuda13
NVCC13_VER=V13.3.73
# From redistrib_13.3.1.json, as earn/tuning/salad/nvtest.sh and cuda/tools/qbox.sh pin them.
CUDA13_PARTS="cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.3.73-archive.tar.xz|2ff9f9954060794a1c5134a933ccb45bec723d866b2629dadfe4a1a313f21068
cuda_crt/linux-x86_64/cuda_crt-linux-x86_64-13.3.73-archive.tar.xz|1251aa9d668c607a103489cd2250773701e83a313e355578044622cf36713a9d
libnvvm/linux-x86_64/libnvvm-linux-x86_64-13.3.73-archive.tar.xz|206b1ab4979c09b5c32f8bf907c42bc9e16cd7454cf6036f524c45a58d060f93
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz|1e59c4888267d27ba1a9bd0f3669a6439db1334a96e754cd9013c7c73e18dc9d
cccl/linux-x86_64/cccl-linux-x86_64-13.3.3.4.1-archive.tar.xz|26957cede74f9341174ecaf0372f3f886e7c46ceccb98d6dc775fe2b68d19268"
VERIFIED13=0

say() { echo "[$TAGN] $(date -u +%T) $*"; }
emit() {
  local tag=$1 line
  tr '\r' '\n' | sed 's/\x1b\[[0-9;]*m//g' | while IFS= read -r line || [ -n "$line" ]; do
    [ -z "${line//[[:space:]]/}" ] && continue
    line=$(printf '%s' "$line" | LC_ALL=C tr -cd '\11\40-\176')
    while [ ${#line} -gt 380 ]; do say "$tag | ${line:0:380}"; line="+${line:380}"; done
    say "$tag | $line"
  done
}
idle() { say "idle $*"; sleep infinity; }
has_leg() { case " $LEGS " in *" $1 "*) return 0 ;; esac; return 1; }
fail() { say "FAIL $*"; idle "after a failure"; }
APT="apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=30 -o Acquire::Retries=3"
smi() { nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -d ' '; }
target() { timeout 60 rocminfo 2> /dev/null | grep -oE 'gfx[0-9a-f]{3,4}' | grep -v '^gfx000' | head -1; }

card() {
  if [ $V = nv ]; then
    say "card $(nvidia-smi -i 0 --query-gpu=name,driver_version,compute_cap,power.limit,clocks.max.sm --format=csv,noheader 2>&1 | head -1)"
    say "card count $(nvidia-smi -L 2> /dev/null | grep -c '^GPU')"
  else
    timeout 60 rocminfo 2>&1 | awk -F': +' '/Marketing Name:/{m=$2} /^  Name:/{n=$2} /Compute Unit:/{cu=$2}
      /Max Clock Freq/{mhz=$2} /Device Type:/{if ($2 ~ /GPU/) g=1}
      /ISA Info:/{if (g) {print "gpu " n ", " m ", CUs " cu ", " mhz " MHz"; g=0}}' | sed 's/  */ /g' | emit card
    say "card target $(target)"
  fi
}

setup() {
  local t0; t0=$(date +%s)
  # SRBMiner needs wget: without it, it says its dev-fee connection is blocked and exits.
  local pkgs="git curl wget ca-certificates xz-utils procps"
  [ $V = nv ] && pkgs="$pkgs g++ make python3"
  { timeout 300 $APT update -qq && timeout 600 $APT install -y -qq --no-install-recommends $pkgs; } > /root/apt.log 2>&1 \
    || { tail -5 /root/apt.log | emit setup; fail "apt-get install"; }
  if [ ! -x "$NODE/bin/node" ]; then
    curl -fsSL --retry 3 -m 300 "https://nodejs.org/dist/v22.23.2/$NODE_TGZ" -o /root/node.txz || fail "node download"
    echo "$NODE_SHA  /root/node.txz" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "node checksum"
    mkdir -p "$NODE" && tar -xJf /root/node.txz -C "$NODE" --strip-components=1 || fail "node unpack"
  fi
  export PATH="$NODE/bin:$PATH"
  local mods="tweetnacl tweetnacl-util"
  [ $V = amd ] && mods="$mods node-addon-api"
  npm install --prefix $NM --no-audit --no-fund --loglevel=error $mods > /root/npm.log 2>&1 \
    || { tail -5 /root/npm.log | emit setup; fail "npm install"; }
  if [ $V = nv ] && { [ "$("$CUDA/bin/nvcc" --version 2> /dev/null | grep -oE 'V[0-9.]+' | tail -1)" != "$NVCC_VER" ] \
                      || [ ! -x "$CUDA/bin/nvdisasm" ]; }; then
    rm -rf "$CUDA" && mkdir -p "$CUDA" /root/dl || fail "no $CUDA"
    while IFS='|' read -r rel sha; do
      f=/root/dl/${rel##*/}
      curl -fsSL --retry 3 -m 600 "$RD/$rel" -o "$f" || fail "cuda download ${rel##*/}"
      echo "$sha  $f" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "cuda checksum ${rel##*/}"
      tar -xJf "$f" -C "$CUDA" --strip-components=1 || fail "cuda unpack ${rel##*/}"
      rm -f "$f"
    done <<< "$CUDA_PARTS"
    ln -sfn lib "$CUDA/lib64"
  fi
  if [ $V = nv ] && [ "$CU13" = 1 ] && [ "$("$CUDA13/bin/nvcc" --version 2> /dev/null | grep -oE 'V[0-9.]+' | tail -1)" != "$NVCC13_VER" ]; then
    rm -rf "$CUDA13" && mkdir -p "$CUDA13" /root/dl || fail "no $CUDA13"
    while IFS='|' read -r rel sha; do
      f=/root/dl/${rel##*/}
      curl -fsSL --retry 3 -m 600 "$RD/$rel" -o "$f" || fail "cuda 13 download ${rel##*/}"
      echo "$sha  $f" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "cuda 13 checksum ${rel##*/}"
      tar -xJf "$f" -C "$CUDA13" --strip-components=1 || fail "cuda 13 unpack ${rel##*/}"
      rm -f "$f"
    done <<< "$CUDA13_PARTS"
    ln -sfn lib "$CUDA13/lib64"
  fi
  if [ ! -x $SRBD/SRBMiner-MULTI ]; then
    mkdir -p $SRBD && cd $SRBD || fail "no $SRBD"
    curl -fsSL --retry 3 -m 300 -o srb.tgz \
      "https://github.com/doktor83/SRBMiner-Multi/releases/download/$SRB_VER/SRBMiner-Multi-${SRB_VER//./-}-Linux.tar.gz" \
      || fail "srb download"
    echo "$SRB_MD5  srb.tgz" | md5sum -c --quiet - > /dev/null 2>&1 || fail "srb checksum"
    tar xzf srb.tgz && cp "$(ls -d $SRBD/SRBMiner-Multi-*/ | head -1)SRBMiner-MULTI" $SRBD/ || fail "srb unpack"
  fi
  if [ $V = nv ] && has_leg peak && [ ! -x $PEAKD/peak ]; then
    mkdir -p $PEAKD && cd $PEAKD || fail "no $PEAKD"
    curl -fsSL --retry 3 -m 300 -o peak       "https://github.com/peakminer/peakminer/releases/download/v$PEAK_VER/peakminer-$PEAK_VER-linux-x86_64" || fail "peak download"
    echo "$PEAK_SHA256  peak" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "peak checksum"
    chmod +x peak
  fi
  if [ $V = nv ] && has_leg ozm && [ ! -x $OZMD/onezerominer-linux/onezerominer ]; then
    mkdir -p $OZMD && cd $OZMD || fail "no $OZMD"
    curl -fsSL --retry 3 -m 300 -o ozm.tgz       "https://github.com/OneZeroMiner/onezerominer/releases/download/v$OZM_VER/onezerominer-linux-$OZM_VER.tar.gz" || fail "ozm download"
    echo "$OZM_SHA256  ozm.tgz" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "ozm checksum"
    tar xzf ozm.tgz && [ -x $OZMD/onezerominer-linux/onezerominer ] || fail "ozm unpack"
  fi
  say "setup ok in $(( $(date +%s) - t0 ))s: node $(node --version)$([ $V = nv ] && echo ", nvcc $("$CUDA/bin/nvcc" --version | grep -oE 'V[0-9.]+' | tail -1)"), SRBMiner $SRB_VER$([ $V = nv ] && has_leg peak && echo ", PeakMiner $PEAK_VER")$([ $V = nv ] && has_leg ozm && echo ", OneZeroMiner $OZM_VER")"
}

# fetch_tree DIR SHA
fetch_tree() {
  rm -rf "$1" && mkdir -p "$1" && cd "$1" || fail "no $1"
  if ! { git init -q && git remote add origin https://github.com/super3/llmjob.git \
         && timeout 600 git fetch -q --depth 1 origin "$2" && git checkout -q FETCH_HEAD; } > /root/git.log 2>&1; then
    tail -3 /root/git.log | emit fetch
    fail "fetch $2"
  fi
  say "fetch ok $(git rev-parse --short=12 HEAD) in $1"
}

fetch() {
  fetch_tree "$R" "$BASE_SHA"
  [ -z "${REF_SHA:-}" ] || fetch_tree "$RREF" "$REF_SHA"
}

# build [QUANTUS DIR]: this card's core from that tree (default this commit's), as ADDON (and ADDON13).
build() {
  local t0 cc gfx Q=${1:-$Q}; t0=$(date +%s)
  if [ $V = nv ]; then
    cc=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
    [ -n "$cc" ] || fail "no compute capability"
    ADDON=$Q/build/quantus_cuda.node
    # RTX 30: the patched kernel (cuda/sm86), as CI builds it, when this commit has one and SM86 is not 0.
    local sm86="" sm89=""
    if [ "$cc" = 86 ] && [ -f $Q/cuda/sm86/build.py ] && [ "${SM86:-1}" != 0 ]; then
      QC_HAND_EXTRA="${HAND_EXTRA:-}" python3 $Q/cuda/sm86/build.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $Q/build/sm86 > /root/sm86.log 2>&1 && sm86=$Q/build/sm86
      tail -2 /root/sm86.log | emit sm86
    fi
    # RTX 20: the kernel with the hand-written body (--arch sm_75), when this commit's build.py has it and SM75 is not 0.
    local sm75=""
    if [ "$cc" = 75 ] && grep -q '"sm_75"' $Q/cuda/sm86/build.py 2> /dev/null && [ "${SM75:-1}" != 0 ]; then
      QC_HAND_EXTRA="${HAND_EXTRA:-}" python3 $Q/cuda/sm86/build.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $Q/build/sm75 --arch sm_75 > /root/sm75.log 2>&1 \
        && sm75=$Q/build/sm75
      tail -2 /root/sm75.log | emit sm75
    fi
    # RTX 40: the same with --arch sm_89, when this commit's build.py has it and SM89 is not 0.
    if [ "$cc" = 89 ] && grep -q '"sm_89"' $Q/cuda/sm86/build.py 2> /dev/null && [ "${SM89:-1}" != 0 ]; then
      QC_HAND_EXTRA="${HAND_EXTRA:-}" python3 $Q/cuda/sm86/build.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $Q/build/sm89 --arch sm_89 > /root/sm89.log 2>&1 \
        && sm89=$Q/build/sm89
      tail -2 /root/sm89.log | emit sm89
    fi
    # RTX 50: the same with --arch sm_120, one for each core, each built by that core's own nvcc.
    local sm120="" sm120c13=""
    if [ "$cc" = 120 ] && grep -q '"sm_120"' $Q/cuda/sm86/build.py 2> /dev/null && [ "${SM120:-1}" != 0 ]; then
      python3 $Q/cuda/sm86/build.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $Q/build/sm120 --arch sm_120 > /root/sm120.log 2>&1 \
        && sm120=$Q/build/sm120
      tail -2 /root/sm120.log | emit sm120
      if [ "$CU13" = 1 ]; then
        python3 $Q/cuda/sm86/build.py $CUDA13/bin/nvcc $CUDA/bin/nvdisasm $Q/build/sm120c13 --arch sm_120 > /root/sm120c13.log 2>&1 \
          && sm120c13=$Q/build/sm120c13
        tail -2 /root/sm120c13.log | emit sm120c13
      fi
    fi
    # CUBIN_TRY=1: run a patched kernel whose hash is not listed yet (left as .unverified) through QUANTUS_CUDA_CUBIN_FILE.
    # The RTX 50 ones go to their own core only (CUBF for the 12.8 core, CUBF13 for the CUDA 13 one).
    local f
    for f in $Q/build/sm75/qc_sm75.cubin.unverified $Q/build/sm86/qc_sm86.cubin.unverified $Q/build/sm89/qc_sm89.cubin.unverified; do
      if [ "${CUBIN_TRY:-0}" = 1 ] && [ -f "$f" ]; then export QUANTUS_CUDA_CUBIN_FILE=$f; say "trying the unlisted patched kernel ${f##*/}"; fi
    done
    if [ "${CUBIN_TRY:-0}" = 1 ]; then
      f=$Q/build/sm120/qc_sm120.cubin.unverified
      [ -f "$f" ] && { CUBF=$f; say "trying the unlisted patched kernel ${f##*/} (12.8 core)"; }
      f=$Q/build/sm120c13/qc_sm120.cubin.unverified
      [ -f "$f" ] && { CUBF13=$f; say "trying the unlisted patched kernel sm120c13/${f##*/} (CUDA 13 core)"; }
    fi
    QC_SM75_DIR=$sm75 QC_SM86_DIR=$sm86 QC_SM89_DIR=$sm89 QC_SM120_DIR=$sm120 OUT=$ADDON DEFS="${DEFS:-}" CUDA_HOME=$CUDA NODE_INCLUDE=$NODE/include/node bash $Q/cuda/build.sh "$cc" \
      > /root/build.log 2>&1 || { grep -m6 -iE "error" /root/build.log | emit build; tail -3 /root/build.log | emit build; fail "build"; }
    say "build ok sm_$cc in $(( $(date +%s) - t0 ))s"
    if [ "$CU13" = 1 ]; then
      ADDON13=$Q/build/quantus_cuda_cu13.node
      QC_SM120_DIR=$sm120c13 OUT=$ADDON13 DEFS="${DEFS:-}" CUDA_HOME=$CUDA13 NODE_INCLUDE=$NODE/include/node bash $Q/cuda/build.sh 120 \
        > /root/build13.log 2>&1 || { grep -m6 -iE "error" /root/build13.log | emit build13; tail -3 /root/build13.log | emit build13; fail "build cu13"; }
      say "build ok quantus_cuda_cu13.node (CUDA 13.3, sm_120)"
    fi
  else
    gfx=$(target)
    [ -n "$gfx" ] || fail "no gfx target from rocminfo"
    ADDON=$Q/build/quantus_hip.node
    NODE_ADDON_API=$NM/node_modules/node-addon-api NODE_INCLUDE=$NODE/include/node bash $Q/amd/build.sh gpu "$gfx" \
      > /root/build.log 2>&1 || { grep -m6 -iE "error" /root/build.log | emit build; tail -3 /root/build.log | emit build; fail "build"; }
    say "build ok $gfx in $(( $(date +%s) - t0 ))s"
  fi
}

verify() {
  cd $R/earn || fail "no earn"
  env ${CUBF:+QUANTUS_CUDA_CUBIN_FILE=$CUBF} QUANTUS_CUDA_LOG=1 timeout 1200 node native/quantus/verify-core.js --addon "$ADDON" --device 0 > /root/verify.log 2>&1
  local rc=$?
  emit verify < /root/verify.log
  say "verify rc=$rc"
  [ $rc -eq 0 ] && VERIFIED=1
  if [ -n "${ADDON13:-}" ]; then
    env ${CUBF13:+QUANTUS_CUDA_CUBIN_FILE=$CUBF13} QUANTUS_CUDA_LOG=1 timeout 1200 node native/quantus/verify-core.js --addon "$ADDON13" --device 0 > /root/verify13.log 2>&1
    rc=$?
    emit verify13 < /root/verify13.log
    say "verify13 rc=$rc"
    [ $rc -eq 0 ] && VERIFIED13=1
  fi
  if [ -n "${ALT_ADDON:-}" ]; then
    QUANTUS_CUDA_LOG=1 timeout 1200 node native/quantus/verify-core.js --addon "$ALT_ADDON" --device 0 > /root/verifyalt.log 2>&1
    rc=$?
    emit verifyalt < /root/verifyalt.log
    say "verifyalt rc=$rc"
    [ $rc -eq 0 ] && VERIFIED_ALT=1
  fi
}

# The pool both miners use: POOL, or POOL2 when POOL's port can't be reached from this PC.
pick_pool() {
  local p
  if [ -n "${MOCK:-}" ]; then echo "127.0.0.1:3334"; return; fi
  for p in "$POOL" "$POOL2"; do
    if timeout 10 bash -c "exec 3<>/dev/tcp/${p%:*}/${p##*:}" 2> /dev/null; then echo "$p"; return; fi
    say "pool $p unreachable from this PC" >&2
  done
}

# Both miners use card 0 only: some PCs have more than one card (a Salad RTX 2080 box had a 2080 SUPER and a
# 2080 Ti, and both miners mined on both). CUDA then numbers the cards in PCI order, as nvidia-smi does.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ours_cli() {
  cd $R/earn && exec env ${CUBF:+QUANTUS_CUDA_CUBIN_FILE=$CUBF} CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 QUANTUS_CORE_PATH=$ADDON \
    NODE_PATH=$NM/node_modules QUANTUS_CUDA_LOG=1 node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-ours" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
# The CLI with no QUANTUS_CORE_PATH: its loader picks the build from nvidia-smi, from earn/native/quantus/build.
ours13_cli() {
  cd $R/earn && exec env ${CUBF13:+QUANTUS_CUDA_CUBIN_FILE=$CUBF13} QUANTUS_CUDA_LOG=1 CUDA_VISIBLE_DEVICES=0 NODE_PATH=$NM/node_modules ${CU13_VARIANT:+QUANTUS_CORE_VARIANT=$CU13_VARIANT} \
    node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-ours13" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
srb_cli() {
  local off="--disable-gpu-amd"
  [ $V = amd ] && off="--disable-gpu-nvidia"
  cd $SRBD && CUDA_VISIBLE_DEVICES=0 exec ./SRBMiner-MULTI --algorithm quantus --gpu-id 0 --pool "$P" --wallet "$WALLET" \
    --password "$WORKER-srb" --worker "$WORKER-srb" --disable-cpu $off --disable-gpu-intel --api-enable --api-port 21550
}
# PeakMiner and OneZeroMiner (NVIDIA): run as their READMEs' Quantus examples, each with its API on.
peak_cli() {
  cd $PEAKD && CUDA_VISIBLE_DEVICES=0 exec ./peak --coin quantus -o "stratum+tcp://$P" -u "$WALLET.$WORKER-peak" -p x     --api-port 127.0.0.1:4068
}
ozm_cli() {
  cd $OZMD/onezerominer-linux && CUDA_VISIBLE_DEVICES=0 exec ./onezerominer -a quantus -w "$WALLET" --worker "$WORKER-ozm"     -o "stratum+tcp://$P" --api-port 21552
}
# The reference commit's CLI with its own core (REF_SHA). It never takes this commit's unlisted patched kernel.
ref_cli() {
  cd $RREF/earn && exec env -u QUANTUS_CUDA_CUBIN_FILE CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 QUANTUS_CORE_PATH=$REF_ADDON \
    NODE_PATH=$NM/node_modules QUANTUS_CUDA_LOG=1 \
    node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-ref" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
ref13_cli() {
  cd $RREF/earn && exec env -u QUANTUS_CUDA_CUBIN_FILE CUDA_VISIBLE_DEVICES=0 NODE_PATH=$NM/node_modules \
    node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-ref13" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
# "twin": the reference build again under its own leg name, an A/A control for the spread between legs.
twin_cli() {
  cd $RREF/earn && exec env -u QUANTUS_CUDA_CUBIN_FILE CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 QUANTUS_CORE_PATH=$REF_ADDON \
    NODE_PATH=$NM/node_modules QUANTUS_CUDA_LOG=1 \
    node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-twin" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
# "alt" (ALT_HAND): this commit built again with other hand-body options (build.py's QC_HAND_EXTRA).
alt_cli() {
  cd $RALT/earn && exec env -u QUANTUS_CUDA_CUBIN_FILE CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 QUANTUS_CORE_PATH=$ALT_ADDON \
    NODE_PATH=$NM/node_modules QUANTUS_CUDA_LOG=1 \
    node src/cli/earn-cli.js --coin quantus --quantus-address "$WALLET" --quantus-pool "$P" -w "$WORKER-alt" \
    --gpu-index 0 --mode mining --no-report --no-update --no-serve
}
sample_ref() { sample_ours /root/leg-ref.log; }
sample_ref13() { sample_ours /root/leg-ref13.log; }
sample_twin() { sample_ours /root/leg-twin.log; }
sample_alt() { sample_ours /root/leg-alt.log; }
# One sample as "MH/s accepted rejected": SRBMiner's from its API, ours from the CLI's last status line.
sample_srb() {
  curl -s -m 3 http://127.0.0.1:21550 | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{
    const a=JSON.parse(s).algorithms[0];console.log((a.hashrate.gpu.total/1e6).toFixed(2),a.shares.accepted,a.shares.rejected)}catch(e){}})'
}
# PeakMiner's /summary (hashrate in H/s); OneZeroMiner's / (as bench.sh reads them).
sample_peak() {
  curl -s -m 3 http://127.0.0.1:4068/summary | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{
    const a=JSON.parse(s);console.log((a.hashrate/1e6).toFixed(2),a.accepted_shares,a.invalid_shares||0)}catch(e){}})'
}
sample_ozm() {
  curl -s -m 3 http://127.0.0.1:21552 | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{
    const a=JSON.parse(s).algos[0];console.log((a.total_hashrate/1e6).toFixed(2),a.total_accepted_shares,
    (a.total_rejected_shares||0)+(a.total_invalid_shares||0))}catch(e){}})'
}
sample_ours13() { sample_ours /root/leg-ours13.log; }
sample_ours() {
  tr '\r' '\n' < "${1:-/root/leg-ours.log}" | grep -aoE '[0-9.]+ [kMGT]?H/s · [0-9,]+ accepted · [0-9,]+ rejected' | tail -1 \
    | awk '{u=$2; m=(u=="kH/s")?1e-3:(u=="GH/s")?1e3:(u=="TH/s")?1e6:(u=="H/s")?1e-6:1; gsub(",","",$4); gsub(",","",$7);
            printf "%.2f %s %s\n", $1*m, $4, $7}'
}

# leg NAME: WARM s unmeasured, then SECS s measured. Ends with "leg NAME result ...".
leg() {
  local name=$1 pid t0 t s mh acc rej n=0 sum=0 nc=0 c=0 w=0 tc=0 sc sw st last="? ? ?"
  say "leg $name start: ${WARM}s warm-up, ${SECS}s measured, pool $P"
  local mpid="" m0="" m1=""
  if [ -n "${MOCK:-}" ]; then
    node $Q/cuda/tools/mockpool.js --port 3334 --difficulty "$MOCK" > /root/mock-$name.log 2>&1 & mpid=$!
    sleep 2
  fi
  ( ${name}_cli ) > /root/leg-$name.log 2>&1 &
  pid=$!; t0=$(date +%s)
  while :; do
    sleep 5; t=$(( $(date +%s) - t0 ))
    if ! kill -0 $pid 2> /dev/null; then
      say "leg $name: the miner exited at ${t}s"; tr '\r' '\n' < /root/leg-$name.log | grep -av '^\s*$' | tail -8 | emit $name
      break
    fi
    [ $t -lt "$WARM" ] && continue
    [ -n "$mpid" ] && [ -z "$m0" ] && m0=$(grep -a '^t ' /root/mock-$name.log | tail -1)
    if [ $V = nv ]; then
      s=$(smi)
      if [ -n "$s" ]; then
        IFS=, read -r sc sw st <<< "$s"
        nc=$((nc + 1)); c=$(awk -v a=$c -v b=$sc 'BEGIN{print a+b}'); w=$(awk -v a=$w -v b=$sw 'BEGIN{print a+b}')
        tc=$(awk -v a=$tc -v b=$st 'BEGIN{print a+b}')
      fi
    elif [ $(( t - WARM )) -ge 40 ] && [ $(( t - WARM )) -lt 45 ] && [ -x /opt/rocm-wsl/bin/amd-smi ]; then
      timeout 20 /opt/rocm-wsl/bin/amd-smi metric 2>&1 | grep -iE 'power|gfx_clk|clk|temp' | grep -v 'N/A' | head -12 \
        | tr -s ' ' | emit "$name smi"
    fi
    if [ $(( (t - WARM) % 10 )) -lt 5 ]; then
      s=$(sample_$name); read -r mh acc rej <<< "$s"
      if [ -n "$mh" ]; then last="$mh $acc $rej"; n=$((n + 1)); sum=$(awk -v a=$sum -v b=$mh 'BEGIN{print a+b}'); fi
      [ $(( (t - WARM) % 30 )) -lt 5 ] && say "leg $name t=${t}s rate=${mh:-?} acc=${acc:-?} rej=${rej:-?}$([ $V = nv ] && echo " gpu=$(smi)")"
    fi
    [ $t -ge $(( WARM + SECS )) ] && break
  done
  [ -n "$mpid" ] && m1=$(grep -a '^t ' /root/mock-$name.log | tail -1)
  kill $pid 2> /dev/null; wait $pid 2> /dev/null
  pkill -f SRBMiner-MULTI; pkill -f '\./peak --coin'; pkill -f onezerominer; pkill -f 'src/cli/earn-cli\.js'; sleep 5
  if [ -n "$mpid" ]; then
    kill $mpid 2> /dev/null; wait $mpid 2> /dev/null
    # Lines are "t <s> shares <valid>/<all> ...": the valid shares found between the two lines, times the difficulty.
    say "leg $name mock $(awk -v a="$m0" -v b="$m1" -v d="$MOCK" 'BEGIN{split(a,x," "); split(b,y," ");
      split(x[4],xa,"/"); split(y[4],ya,"/"); dt=y[2]-x[2]; n=ya[1]-xa[1];
      if (dt > 0) printf "valid=%d all=%d in %ds: %.2f MH/s from shares", n, ya[2]-xa[2], dt, n*d/dt/1e6; else print "no window"}')"
  fi
  read -r mh acc rej <<< "$last"
  tr '\r' '\n' < /root/leg-$name.log | grep -aiE 'reject|error|invalid|stale|disconnect|fail' | grep -av 'H/s · ' | tail -5 | emit "$name log"
  say "leg $name result mean=$([ $n -gt 0 ] && awk -v s=$sum -v n=$n 'BEGIN{printf "%.2f", s/n}' || echo '?') n=$n acc=$acc rej=$rej" \
      "clk=$([ $nc -gt 0 ] && awk -v s=$c -v n=$nc 'BEGIN{printf "%.0f", s/n}' || echo '?')" \
      "w=$([ $nc -gt 0 ] && awk -v s=$w -v n=$nc 'BEGIN{printf "%.1f", s/n}' || echo '?')" \
      "t=$([ $nc -gt 0 ] && awk -v s=$tc -v n=$nc 'BEGIN{printf "%.0f", s/n}' || echo '?')"
}

race() {
  P=$(pick_pool)
  [ -n "$P" ] || fail "no pool reachable from this PC"
  local l first=1
  for l in $LEGS; do
    if [ "$l" = ours ] && [ $VERIFIED != 1 ]; then say "leg ours skipped: verify-core did not pass"; continue; fi
    # The 12.8 core must pass. The CUDA 13 one may fail its verify-core on a driver below 580 (it cannot run there),
    # which is the case where the loader must pick the 12.8 core anyway.
    if [ "$l" = ours13 ] && [ $VERIFIED != 1 ]; then say "leg ours13 skipped: verify-core did not pass on the 12.8 core"; continue; fi
    if { [ "$l" = ref ] || [ "$l" = ref13 ] || [ "$l" = twin ]; } && [ -z "${REF_SHA:-}" ]; then say "leg $l skipped: no REF_SHA"; continue; fi
    if [ "$l" = alt ] && [ $VERIFIED_ALT != 1 ]; then say "leg alt skipped: no ALT_HAND build, or its verify-core did not pass"; continue; fi
    if { [ "$l" = peak ] || [ "$l" = ozm ]; } && [ $V = amd ]; then say "leg $l skipped: not supported on this card (AMD)"; continue; fi
    leg "$l"
    # The CLI's first lines say what the pool sent at login.
    if [ "$l" = ours ] && [ $first = 1 ]; then
      first=0; tr '\r' '\n' < /root/leg-ours.log | grep -aE '^quantus(_cuda)?:' | head -7 | emit "ours start"
    fi
    # Which build the loader picked, and why.
    [ "$l" = ours13 ] && tr '\r' '\n' < /root/leg-ours13.log | grep -a 'Quantus core' | head -4 | emit "ours13 core"
    [ "$l" = ref13 ] && tr '\r' '\n' < /root/leg-ref13.log | grep -a 'Quantus core' | head -4 | emit "ref13 core"
    # Which kernel each build ran (its hash).
    case $l in ours|ref|twin|alt) tr '\r' '\n' < /root/leg-$l.log | grep -a 'runs the patched kernel' | head -1 | cut -c1-120 | emit "$l kernel" ;; esac
  done
}

say "boot qrace sha ${BASE_SHA:-none}, vendor $V, stages ${STAGES:-verify race}, legs $LEGS"
[ -n "${BASE_SHA:-}" ] || idle "no BASE_SHA"
[ -n "${WALLET:-}" ] || idle "no WALLET"
card
setup
fetch
HAND_EXTRA=${OURS_HAND:-}
build
if [ -n "${REF_SHA:-}" ]; then
  MAIN_ADDON=$ADDON; MAIN_ADDON13=${ADDON13:-}
  HAND_EXTRA="" CUBIN_TRY=0 build $RREF/earn/native/quantus
  REF_ADDON=$ADDON
  ADDON=$MAIN_ADDON; ADDON13=$MAIN_ADDON13
  say "reference $REF_SHA built: ${REF_ADDON##*/}"
fi
# ALT_HAND: this commit again in $RALT, its hand body built with these extra options (leg "alt").
if [ -n "${ALT_HAND:-}" ] && [ $V = nv ]; then
  MAIN_ADDON=$ADDON; MAIN_ADDON13=${ADDON13:-}
  fetch_tree "$RALT" "$BASE_SHA"
  HAND_EXTRA=$ALT_HAND CUBIN_TRY=0 build $RALT/earn/native/quantus
  ALT_ADDON=$ADDON
  ADDON=$MAIN_ADDON; ADDON13=$MAIN_ADDON13
  say "alt built with $ALT_HAND: ${ALT_ADDON##*/}"
fi
for st in ${STAGES:-verify race}; do
  say "stage $st"
  case $st in
    verify) verify ;;
    race) race ;;
    *) say "unknown stage $st" ;;
  esac
done
say "all done"
idle "until the group is deleted"
