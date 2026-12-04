#!/bin/bash
# Box script for testing the NEB cores on a Salad PC.
#
# NVIDIA: a leased test box runs it through nvtest.sh's NVTEST_SCRIPT (earn/tuning/salad/amdtest.py create ... --env
# NVTEST_SCRIPT=earn/native/neb/tools/nbox.sh). It installs CUDA 12.8.1's compiler (the archives and checksums
# nvtest.sh pins) and Node 22, fetches the repo at BASE_SHA and builds neb_cuda.node with cuda/build.sh.
#
# AMD: amdtest.sh's `run` task runs it with NBOX_VENDOR=amd (RUN_GZ_B64 is a one-line script: NBOX_VENDOR=amd bash
# ../neb/tools/nbox.sh). amdtest.sh has already installed Node and fetched the repo; this builds neb_hip.node with
# amd/build.sh for the card's target. The run task keeps a script's output to itself until it ends, so in this mode
# the lines go straight to the container's log, tagged [amdtest].
#
# Either way it downloads the network's dataset file from the NEB release (checked by SHA-256) and runs the STAGES
# in order:
#
#   verify   verify-core.js on card 0: the chain's vectors and the checks on the test dataset
#   live     verify-core.js on the network's dataset and the model the pool is on now (slot LIVE_SLOT, default 0)
#   mine     tools/nebmine.js on the pool for SECS seconds, paid to NEB_ADDRESS; shares must be accepted
#   srb      SRBMiner-MULTI SRB_VER on the same pool and address for SECS seconds: its API hashrate every 15 s, with
#            clock, power and temperature, and the pool's models meanwhile (tools/nebwatch.js). Observation only:
#            nothing of it is read but what it prints.
#   race     ROUNDS rounds of mine then srb, SECS seconds each
#   supr     suprminer SUPR_VER's AMD build on the same pool (SUPR_POOL to name another) and address, SECS seconds
#   bench    tools/nebbench.js: the core's rates on two recorded pool models, with no pool; then the same for each
#            build in VARIANTS ("name=flags;name=flags", compiler flags such as -DNB_SCREEN_LOG2=24), each with the
#            card's mean clock, power and temperature while it ran
#   cli      the CLI itself (src/cli/earn-cli.js --card-coin 0:neb --neb-address ... --neb-dataset ...) on the pool
#            for SECS seconds, with the core where the CLI looks for it; shares must be accepted
#   isa      AMD: the scan kernels' instruction counts by kind and their registers, from the compiler
#   dual     NVIDIA: the NEB + Pearl race. ROUNDS rounds of the legs in LEGS (default "swap pearl neb srbswap"), SECS
#            seconds each: our CLI with --neb-swap, our CLI on Pearl alone, our CLI on NEB alone, and SRBMiner
#            SRB2_VER's neb_tess + pearlhash. Each miner reaches both pools through earn/tuning/salad/sharetap.py, so
#            tools/dualsum.js counts the work each pool accepted the same way for all of them ("dual" lines). Needs
#            NEB_ADDRESS and PRL_ADDRESS. Pearl on PRL_POOL (prl.rabidmining.com:9933) with release v0.7.8's cores.
#
# Then it sleeps (NVIDIA) or returns to amdtest.sh (AMD), so the logs can be read and set-env can start the next run.
# Every line is "[nvtest] HH:MM:SS <text>" ("[amdtest] HH:MM:SS neb <text>" on AMD), at most 400 characters. Nothing here prints environment variables.
#
# Environment: BASE_SHA (required), STAGES (default "verify live mine"), SECS (300), ROUNDS (2), NEB_ADDRESS (a
# neb1 address; required by live, mine, srb and race), NEB_POOL (neb.rabidmining.com:3470), WORKER (n1), ARCH (the
# card's own compute capability), DEFS (extra compiler flags for the core every stage uses; NVIDIA and AMD), BIG
# (verify's big count, default 2^30), BENCH_SECS (4) and BENCH_TRIPLES (0) for bench, TRIPLES and
# LIVE_TRIPLES (rows of the triple table in verify and live, default 768; 0 for none), TRIPLE_GB (its size limit, 4),
# LIVE_SLOT (the dataset live checks, default 0), WATCH_LOG (1: every reading of the card while ours runs, not only
# the means), EVERY (ours' status lines, seconds apart; 10), WATCH_MINE (1: the pool's models and blocks during ours
# too), SRB_EVERY (seconds between SRBMiner's API readings; 15), SRB_RAW (1: its API's hashrate object once).
set -u
R=/opt/llmjob
CUDA=/opt/cuda
NODE=/opt/node
B=/opt/nb
RD=https://developer.download.nvidia.com/compute/cuda/redist
NVCC_VER=V12.8.93
CUDA_PARTS="cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz|9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz|8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz|0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"
NODE_TGZ=node-v22.23.2-linux-x64.tar.xz
NODE_SHA=d60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307
# The main network's dataset file, from the NEB release v1.0.11 (its SHA256SUMS, signed by the release key).
DATASET_URL=https://github.com/SilasEigen/neb/releases/download/v1.0.11/neb-datasets.bin
DATASET_SHA=57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174
DATASET=/opt/neb-datasets.bin
SRB_VER=${SRB_VER:-3.9.1}; SRB_MD5=${SRB_MD5:-7576bfb1bfdc68a53986acace25e8901}
SUPR_VER=${SUPR_VER:-1.9.63}; SUPR_SHA=${SUPR_SHA:-a960596fdd9d8522dd5ddacb642d3b35e2be3b27c43bdedd01c145085a7dc8d6}
POOL=${NEB_POOL:-neb.rabidmining.com:3470}
export DEBIAN_FRONTEND=noninteractive

AMD=0; [ "${NBOX_VENDOR:-nvidia}" = amd ] && AMD=1
ADDON=$B/neb_cuda.node; [ $AMD = 1 ] && ADDON=$B/neb_hip.node
# AMD: PID 1 is the container's command, and its output is the container's log.
say() { if [ $AMD = 1 ]; then echo "[amdtest] $(date -u +%T) neb $*" > /proc/1/fd/1; else echo "[nvtest] $(date -u +%T) $*"; fi; }
emit() {
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line//$'\r'/ }
    [ -z "${line//[[:space:]]/}" ] && continue
    while [ ${#line} -gt 380 ]; do say "${line:0:380}"; line="+${line:380}"; done
    say "$line"
  done
}
idle() { say "idle $*"; [ $AMD = 1 ] && exit 1; sleep infinity; }
fail() { say "FAIL $*"; idle "after a failure"; }
smi() { [ $AMD = 1 ] && return; nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

install_cuda() {
  local dir=$1 ver=$2 parts=$3 rel sha f
  [ "$("$dir/bin/nvcc" --version 2> /dev/null | grep -oE 'V[0-9.]+' | tail -1)" = "$ver" ] && return
  rm -rf "$dir" && mkdir -p "$dir" /root/dl || fail "no $dir"
  while IFS='|' read -r rel sha; do
    f=/root/dl/${rel##*/}
    curl -fsSL --retry 3 "$RD/$rel" -o "$f" || fail "cuda download ${rel##*/}"
    echo "$sha  $f" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "cuda checksum ${rel##*/}"
    tar -xJf "$f" -C "$dir" --strip-components=1 || fail "cuda unpack ${rel##*/}"
    rm -f "$f"
  done <<< "$parts"
  ln -sfn lib "$dir/lib64"
  mkdir -p "$dir/targets/x86_64-linux"
  ln -sfn ../../include "$dir/targets/x86_64-linux/include"
  ln -sfn ../../lib "$dir/targets/x86_64-linux/lib"
  ln -sfn ../../lib "$dir/targets/x86_64-linux/lib64"
}

dataset() {
  if ! echo "$DATASET_SHA  $DATASET" | sha256sum -c --quiet - > /dev/null 2>&1; then
    curl -fsSL --retry 3 "$DATASET_URL" -o "$DATASET" || fail "dataset download"
    echo "$DATASET_SHA  $DATASET" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "dataset checksum"
  fi
}

setup() {
  { apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates xz-utils g++ make       wget jq procps python3; } > /root/apt.log 2>&1 || { tail -5 /root/apt.log | emit; fail "apt-get install"; }
  install_cuda "$CUDA" "$NVCC_VER" "$CUDA_PARTS"
  if [ ! -x "$NODE/bin/node" ]; then
    curl -fsSL --retry 3 "https://nodejs.org/dist/v22.23.2/$NODE_TGZ" -o /root/node.txz || fail "node download"
    echo "$NODE_SHA  /root/node.txz" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "node checksum"
    mkdir -p "$NODE" && tar -xJf /root/node.txz -C "$NODE" --strip-components=1 || fail "node unpack"
  fi
  export PATH="$NODE/bin:$CUDA/bin:$PATH"
  say "setup ok: nvcc $("$CUDA/bin/nvcc" --version | grep -oE 'V[0-9.]+' | tail -1), node $(node --version), $(nproc) threads"
}

fetch() {
  rm -rf "$R" && mkdir -p "$R" && cd "$R" || fail "no $R"
  if ! { git init -q && git remote add origin https://github.com/super3/llmjob.git \
         && git fetch -q --depth 1 origin "$BASE_SHA" && git checkout -q FETCH_HEAD; } > /root/git.log 2>&1; then
    tail -3 /root/git.log | emit
    fail "fetch $BASE_SHA"
  fi
  say "fetch ok $(git rev-parse --short=12 HEAD)"
}

# build_addon OUT FLAGS: the core for this card, with extra compiler flags.
build_addon() {
  local out=$1 flags=$2 cc
  if [ $AMD = 1 ]; then
    cc=${ARCH:-$(timeout 60 rocminfo 2> /dev/null | grep -oE 'gfx[0-9a-f]{3,4}' | grep -v '^gfx000' | head -1)}
    OUT=$out NH_CFLAGS="$flags" bash $R/earn/native/neb/amd/build.sh $cc > $B/build.log 2>&1 || return 1
    echo "$cc"
    return 0
  fi
  cc=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | tr -d '. ')
  CUDA_HOME=$CUDA OUT=$out DEFS="$flags" bash $R/earn/native/neb/cuda/build.sh "${ARCH:-$cc}" > $B/build.log 2>&1 || return 1
  echo "sm_${ARCH:-$cc}"
}

build() {
  local t0 cc
  mkdir -p $B
  t0=$(date +%s)
  cc=$(build_addon $ADDON "${DEFS:-}") || { tail -25 $B/build.log | emit; fail "build"; }
  say "build ok $cc in $(( $(date +%s) - t0 ))s"
  regs base | emit
}

# regs NAME: each kernel's register count from the last build's log (ptxas -v), as "registers NAME kernel: Used n registers".
regs() {
  awk -v n="$1" '/Compiling entry function/ { match($0, /nbk_[a-z0-9_]+/); k = substr($0, RSTART, RLENGTH) }
    /Used [0-9]+ registers/ { match($0, /Used [0-9]+ registers/); print "registers", n, k ": " substr($0, RSTART, RLENGTH) }' $B/build.log | sort -u
}

# bench: tools/nebbench.js on the core as built, then on each build in VARIANTS ("name=flags;name=flags").
# bench_one LABEL ADDON: nebbench.js on one build, then the card's means while it ran.
bench_one() {
  local pid
  node native/neb/tools/nebbench.js --addon "$2" --dataset $DATASET --label "$1" --secs "${BENCH_SECS:-4}" \
    --triples "${BENCH_TRIPLES:-0}" --triple-gb "${TRIPLE_GB:-20}" > $B/bench.log 2>&1 & pid=$!
  watch $pid "$1" 2
  wait $pid
  emit < $B/bench.log
}

bench() {
  cd $R/earn || fail "no earn"
  local spec name flags specs
  bench_one base $ADDON
  IFS=';' read -ra specs <<< "${VARIANTS:-}"
  for spec in "${specs[@]}"; do
    name=${spec%%=*}; flags=${spec#*=}
    build_addon $B/v_$name.node "${DEFS:-} $flags" > /dev/null || { tail -8 $B/build.log | emit; say "bench $name: build failed"; continue; }
    regs "$name" | grep -a nbk_scan | emit
    bench_one "$name" $B/v_$name.node
  done
}

# The NEB + Pearl race (dual). Release v0.7.8's Pearl cores and the fold's cubins, each checked by SHA-256, go
# beside node (pearlCore.js looks in <node's folder>/native), so the CLI mines Pearl as a release does.
PCORE_URL=https://github.com/super3/llmjob/releases/download/v0.7.8
PCORE_FILES="pearl_core.node|81c09510a3267ab0606571c0b40798d8e1f5b592a8da5f053fe583d8893db846
pearl_core_cu13.node|58fe8a40001e351e9caeefbb8a40e68fa10a9ada14804e423eab5a3dd98b036b
pearl_rot_sm120.cubin|0b18daa73b14dceed32f8eac7607d955dc1ee2751390126d074c265ddeb3affa
pearl_rot_sm120w.cubin|d48a7a84288bf27b553dccd5db2ca7411ef6a6ddcf517f9f5286a597e627d809
pearl_rot_sm86.cubin|94b987092ac97378242661e77f28761dcf8fa297ed5cb8aa92041c1df1f2dc86
pearl_rot_sm89.cubin|38321daddd86cfdb2f747b5c6382a98fd97a8e877f0752ea72580b23d3216e0e"
SRB2_VER=${SRB2_VER:-3.9.2}; SRB2_MD5=${SRB2_MD5:-d7487f5c525ad96343ba9b2054d32566}
PRL_POOL=${PRL_POOL:-prl.rabidmining.com:9933}

pcore() {
  local d=$NODE/bin/native f sha
  mkdir -p $d
  while IFS='|' read -r f sha; do
    echo "$sha  $d/$f" | sha256sum -c --quiet - > /dev/null 2>&1 && continue
    curl -fsSL --retry 3 "$PCORE_URL/$f" -o "$d/$f" || { say "pcore: download $f failed"; return 1; }
    echo "$sha  $d/$f" | sha256sum -c --quiet - > /dev/null 2>&1 || { say "pcore: checksum $f"; return 1; }
  done <<< "$PCORE_FILES"
}

# dleg WHO N: one leg of the race, SECS seconds.
dleg() {
  local who=$1 n=$2 pid t0 t1 nt pt srbx w=${WORKER:-nd1}
  local nl=$B/dual-$n-$who-neb.jsonl pl=$B/dual-$n-$who-prl.jsonl
  python3 $R/earn/tuning/salad/sharetap.py tap 13470 ${POOL%:*} ${POOL#*:} $nl > /dev/null 2>&1 & nt=$!
  python3 $R/earn/tuning/salad/sharetap.py tap 19933 ${PRL_POOL%:*} ${PRL_POOL#*:} $pl > /dev/null 2>&1 & pt=$!
  sleep 2
  cd $R/earn || fail "no earn"
  local cli="node src/cli/earn-cli.js --mode mining --no-update --no-report --no-serve --gpu-index 0"
  case $who in
    swap) $cli -a "$PRL_ADDRESS" --pool 127.0.0.1:19933 --neb-address "$NEB_ADDRESS" --neb-pool 127.0.0.1:13470 \
            --neb-dataset $DATASET --neb-swap --worker ${w}swap > $B/dual.log 2>&1 & pid=$! ;;
    pearl) $cli -a "$PRL_ADDRESS" --pool 127.0.0.1:19933 --worker ${w}prl > $B/dual.log 2>&1 & pid=$! ;;
    neb) $cli --neb-address "$NEB_ADDRESS" --neb-pool 127.0.0.1:13470 --neb-dataset $DATASET --card-coin 0:neb \
           --worker ${w}neb > $B/dual.log 2>&1 & pid=$! ;;
    srbswap)
      SRB_VER=$SRB2_VER SRB_MD5=$SRB2_MD5 srb_get || return
      srbx=/opt/srb/SRBMiner-Multi-${SRB2_VER//./-}/SRBMiner-MULTI
      (cd "$(dirname "$srbx")" && exec "$srbx" --algorithm-gpu neb_tess --algorithm-gpu pearlhash \
         --pool 127.0.0.1:13470 --pool 127.0.0.1:19933 --wallet "$NEB_ADDRESS.${w}srb" --wallet "$PRL_ADDRESS.${w}srb" \
         --disable-cpu --api-enable --api-port 21550 ${SRB_ARGS:-} > $B/dual.log 2>&1) & pid=$! ;;
    *) say "dual: no leg $who"; kill $nt $pt; return ;;
  esac
  t0=$(date +%s)
  ( sleep "${SECS:-1200}"; kill -TERM $pid 2> /dev/null; pkill -f SRBMiner-MULTI ) &
  ( tail -n +1 -f --pid=$pid $B/dual.log 2> /dev/null | grep --line-buffered -a -E 'back to the other coin|error|warn|fail|core|⛏' \
      | grep --line-buffered -v 'share accepted' | LC_ALL=C tr -cd ' -~\n' | sed -u "s/^/$who /" | emit ) &
  watch $pid "$who"
  wait $pid
  t1=$(date +%s)
  sleep 3
  kill $nt $pt 2> /dev/null
  say "dual leg $n $who $t0 $t1 $(node native/neb/tools/dualsum.js --neb $nl --prl $pl --from $t0 --to $t1 | head -1)"
}

dual() {
  [ -n "${NEB_ADDRESS:-}" ] && [ -n "${PRL_ADDRESS:-}" ] || { say "dual: needs NEB_ADDRESS and PRL_ADDRESS"; return; }
  pcore || return
  mkdir -p $R/earn/native/neb/build && cp $ADDON $R/earn/native/neb/build/ || { say "dual: no core to copy"; return; }
  cd $R/earn || fail "no earn"
  if [ ! -d node_modules/tweetnacl ]; then
    npm ci --omit=dev --ignore-scripts --no-audit --no-fund > $B/npm.log 2>&1 || { tail -5 $B/npm.log | emit; say "dual: npm ci failed"; return; }
  fi
  models $(( ${ROUNDS:-2} * ${SECS:-1200} * 5 + 600 ))
  local r leg
  for r in $(seq 1 "${ROUNDS:-2}"); do
    for leg in ${LEGS:-swap pearl neb srbswap}; do dleg $leg $r; done
  done
}

# cli: the CLI as a rig runs it, NEB on card 0 and nothing else, for SECS seconds. The core goes where the CLI looks
# (native/neb/build); its packages come from the lock file. The log's lines are shown but for the per-share ones.
cli() {
  cd $R/earn || fail "no earn"
  [ -n "${NEB_ADDRESS:-}" ] || { say "cli: no NEB_ADDRESS"; return; }
  local pid rc
  if [ ! -d node_modules/tweetnacl ]; then
    npm ci --omit=dev --ignore-scripts --no-audit --no-fund > $B/npm.log 2>&1 || { tail -5 $B/npm.log | emit; say "cli: npm ci failed"; return; }
  fi
  mkdir -p native/neb/build && cp $ADDON native/neb/build/ || { say "cli: no core to copy"; return; }
  node src/cli/earn-cli.js --card-coin 0:neb --neb-address "$NEB_ADDRESS" --neb-pool "$POOL" --neb-dataset $DATASET \
    --worker "${WORKER:-n1}cli" > $B/cli.log 2>&1 & pid=$!
  ( tail -n +1 -f --pid=$pid $B/cli.log 2> /dev/null | grep --line-buffered -v 'share accepted' | sed -u 's/^/cli /' | emit ) &
  ( sleep "${SECS:-300}"; kill -TERM $pid 2> /dev/null ) &
  watch $pid cli
  wait $pid; rc=$?
  say "cli rc=$rc, last: $(grep -a 'accepted' $B/cli.log | tail -1 | cut -c1-200)"
}

# isa: AMD only. The device code's assembly for the card's target: each scan kernel's instructions by kind, and what
# the compiler says of its registers.
isa() {
  [ $AMD = 1 ] || { say "isa: AMD only"; return; }
  local cc rocm=${ROCM_PATH:-/opt/rocm} k
  cc=${ARCH:-$(timeout 60 rocminfo 2> /dev/null | grep -oE 'gfx[0-9a-f]{3,4}' | grep -v '^gfx000' | head -1)}
  # shellcheck disable=SC2086
  "$rocm/lib/llvm/bin/clang++" -x hip --offload-arch=$cc --rocm-path="$rocm" -std=c++17 -O3 ${DEFS:-} ${ISA_FLAGS:-} -I$R/earn/native/neb \
    --cuda-device-only -S $R/earn/native/neb/amd/neb_hip.cpp -o $B/neb.s -Rpass-analysis=kernel-resource-usage > $B/isa.log 2>&1 \
    || { tail -5 $B/isa.log | emit; say "isa: compile failed"; return; }
  awk '/remark: Function Name: / { f = $NF } /VGPRs: |SGPRs: |ScratchSize|Occupancy|VGPRs Spill|Wave/ { sub(/.*remark: */, ""); print "isa " f ": " $0 }' $B/isa.log \
    | grep -a nbk_scan | tr -s ' ' | paste -sd ';' | emit
  for k in nbk_scan nbk_lean; do
    awk -v k="$k" '$0 ~ "^_Z[0-9]+" k "[0-9A-Z]" { on = 1; next } /^\.Lfunc_end/ { on = 0 } on && /^	[a-z]/ { n[$1]++; t++ }
      END { for (i in n) print n[i], i; print t, "instructions" }' $B/neb.s | sort -k1,1nr | head -16 | paste -sd ' ' | sed "s/^/isa $k: /" | emit
  done
}

verify() {
  cd $R/earn || fail "no earn"
  node native/neb/verify-core.js --addon $ADDON --device 0 --big "${BIG:-1073741824}" --triples "${TRIPLES:-768}" --triple-gb "${TRIPLE_GB:-4}" 2>&1 | emit
  say "verify rc=${PIPESTATUS[0]}"
}

live() {
  cd $R/earn || fail "no earn"
  [ -n "${NEB_ADDRESS:-}" ] || { say "live: no NEB_ADDRESS"; return; }
  node native/neb/verify-core.js --addon $ADDON --device 0 --big "${BIG:-1073741824}" --triples "${LIVE_TRIPLES:-768}" --triple-gb "${TRIPLE_GB:-4}" --dataset $DATASET \
    --pool "$POOL" --address "$NEB_ADDRESS" --slot "${LIVE_SLOT:-0}" 2>&1 | emit
  say "live rc=${PIPESTATUS[0]}"
}

# watch PID NAME [SECS]: the card every SECS (15) seconds while PID runs; then its means.
watch() {
  local pid=$1 name=$2 every=${3:-15} n=0 c=0 w=0 t=0 s sc sw st su sm
  while kill -0 "$pid" 2> /dev/null; do
    s=$(smi)
    if [ -n "$s" ]; then
      IFS=, read -r sc sw st su sm <<< "$s"
      [ "${WATCH_LOG:-0}" = 1 ] && say "card $name now(MHz,W,C,%,MiB)=$s"
      n=$((n + 1)); c=$(awk -v a=$c -v b="$sc" 'BEGIN{print a+b}'); w=$(awk -v a=$w -v b="$sw" 'BEGIN{print a+b}')
      t=$(awk -v a=$t -v b="$st" 'BEGIN{print a+b}')
    fi
    sleep "$every"
  done
  [ $AMD = 1 ] && return
  say "card $name: $(awk -v n=$n -v c=$c -v w=$w -v t=$t 'BEGIN{if(n) printf "%.0f MHz %.1f W %.0f C (n=%d)", c/n, w/n, t/n, n; else print "no samples"}')"
}

mine() {
  cd $R/earn || fail "no earn"
  [ -n "${NEB_ADDRESS:-}" ] || { say "mine: no NEB_ADDRESS"; return; }
  local pid
  UV_THREADPOOL_SIZE=8 node native/neb/tools/nebmine.js --addon $ADDON --dataset $DATASET --pool "$POOL" \
    --address "$NEB_ADDRESS" --worker "${WORKER:-n1}" --secs "${SECS:-300}" --every "${EVERY:-10}" > $B/mine.log 2>&1 & pid=$!
  [ "${WATCH_MINE:-0}" = 1 ] && models "${SECS:-300}"
  ( tail -n +1 -f --pid=$pid $B/mine.log 2> /dev/null | grep --line-buffered -v 'share accepted' | sed -u 's/^/ours /' | emit ) &
  watch $pid ours
  wait $pid
  say "mine rc=$? $(grep -c 'share accepted' $B/mine.log) accepted lines"
}

# models SECS: the pool's models and blocks for SECS seconds, as "watch ..." lines (tools/nebwatch.js), so another
# miner's rate can be read against the model it was on. A second login, as worker "watch"; it mines nothing.
models() {
  ( cd $R/earn && node native/neb/tools/nebwatch.js --dataset $DATASET --pool "$POOL" --address "$NEB_ADDRESS" --worker "${WORKER:-n1}watch" --secs "$1" 2>&1       | sed -u 's/^/watch /' | emit ) &
}

# srb_get: SRBMiner SRB_VER in /opt/srb, its archive checked against SRB_MD5.
srb_get() {
  local d=/opt/srb
  mkdir -p $d && cd $d || fail "no $d"
  if [ ! -d "$d/SRBMiner-Multi-${SRB_VER//./-}" ]; then
    curl -fsSL --retry 3 -o srb.tgz \
      "https://github.com/doktor83/SRBMiner-Multi/releases/download/$SRB_VER/SRBMiner-Multi-${SRB_VER//./-}-Linux.tar.gz" \
      || { say "srb download failed"; return 1; }
    echo "$SRB_MD5  srb.tgz" | md5sum -c --quiet - > /dev/null 2>&1 || { say "srb checksum failed"; return 1; }
    tar xzf srb.tgz || { say "srb unpack failed"; return 1; }
  fi
}

srb() {
  [ -n "${NEB_ADDRESS:-}" ] || { say "srb: no NEB_ADDRESS"; return; }
  local d=/opt/srb srbx t0 api pid
  srb_get || return
  srbx=$d/SRBMiner-Multi-${SRB_VER//./-}/SRBMiner-MULTI
  models "${SECS:-300}"
  (cd "$(dirname "$srbx")" && exec "$srbx" --algorithm neb --pool "$POOL" --wallet "$NEB_ADDRESS.${WORKER:-n1}srb" \
     --disable-cpu --api-enable --api-port 21550 ${SRB_ARGS:-} > $d/srb.log 2>&1) & pid=$!
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "${SECS:-300}" ] && kill -0 $pid 2> /dev/null; do
    sleep "${SRB_EVERY:-15}"
    [ "${SRB_RAW:-0}" = 1 ] && [ $(( $(date +%s) - t0 )) -ge 40 ] && { say "srb api $(curl -s -m 3 http://127.0.0.1:21550 | jq -c '.algorithms[0].hashrate' 2>/dev/null | cut -c1-300)"; SRB_RAW=0; }
    api=$(curl -s -m 3 http://127.0.0.1:21550 | jq -r '[.algorithms[0].hashrate.gpu.total, .algorithms[0].shares.accepted, .algorithms[0].shares.rejected] | @tsv' 2>/dev/null | tr '\t' ' ')
    say "sample srb t=$(( $(date +%s) - t0 )) hs/accepted/rejected=${api:-?} gpu(MHz,W,C,%,MiB)=$(smi)"
  done
  pkill -f SRBMiner-MULTI; sleep 3
  tr '\r' '\n' < $d/srb.log | grep -a -v '^\s*$' | LC_ALL=C tr -cd ' -~\n' | grep -a -i -E 'neb|hashrate|accepted|rejected|error|gpu0' | tail -12 | sed 's/^/srb /' | emit
  say "end srb"
}

# supr: suprminer SUPR_VER's AMD (OpenCL) build on the same pool and address for SECS seconds: what it prints about
# its rate and shares, every 30 s. Observation only. Its archive is checked against the release's SHA256SUMS.
supr() {
  [ -n "${NEB_ADDRESS:-}" ] || { say "supr: no NEB_ADDRESS"; return; }
  local d=/opt/supr x t0 pid
  mkdir -p $d && cd $d || fail "no $d"
  if [ ! -f $d/ok ]; then
    curl -fsSL --retry 3 -o supr.tgz "https://github.com/ocminer/suprminer/releases/download/v$SUPR_VER/suprminer-$SUPR_VER-linux-amd-x86_64.tar.gz" \
      || { say "supr download failed"; return; }
    echo "$SUPR_SHA  supr.tgz" | sha256sum -c --quiet - > /dev/null 2>&1 || { say "supr checksum failed"; return; }
    tar xzf supr.tgz || { say "supr unpack failed"; return; }
    touch $d/ok
  fi
  x=$(find $d -type f -name 'suprminer*amd*' ! -name '*.tgz' | head -1)
  [ -n "$x" ] || x=$(find $d -type f -perm -u+x ! -name '*.so*' | head -1)
  [ -n "$x" ] || { say "supr: no program in the archive: $(find $d -type f | head -8 | tr '\n' ' ')"; return; }
  chmod +x "$x"
  cp -n $DATASET "$(dirname "$x")/neb-datasets.bin" 2> /dev/null
  models "${SECS:-300}"
  (cd "$(dirname "$x")" && exec "$x" -a neb -o "stratum+tcp://${SUPR_POOL:-$POOL}" -u "$NEB_ADDRESS.${WORKER:-n1}supr" -p x ${SUPR_ARGS:-} > $d/supr.log 2>&1) & pid=$!
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "${SECS:-300}" ] && kill -0 $pid 2> /dev/null; do
    sleep 30
    tr '\r' '\n' < $d/supr.log | LC_ALL=C tr -cd ' -~\n' | grep -a -v '^[[:space:]]*$' | tail -3 | sed "s/^/supr t=$(( $(date +%s) - t0 )) /" | emit
  done
  kill $pid 2> /dev/null; sleep 3; kill -9 $pid 2> /dev/null
  tr '\r' '\n' < $d/supr.log | LC_ALL=C tr -cd ' -~\n' | grep -a -i -E 'accept|reject|error|fail|H/s|opencl|gpu' | tail -14 | sed 's/^/supr /' | emit
  say "end supr"
}

race() {
  local r
  for r in $(seq 1 "${ROUNDS:-2}"); do mine; srb; done
}

# The pool on tape (tools/nebreplay.js): tape_start records the pool's messages for TAPE_SECS (1200) from boot, into
# $B/tape.jsonl; steady and replay play it to ours and SRBMiner in turn on 127.0.0.1, with a share target of 2^-BITS
# (30), so each miner's shares measure its rate on exactly the same work.
#   steady   ROUNDS rounds of ours then srb on one TESS job of the tape (block STEADY_PICK, 0), STEADY_SECS (300) each
#   replay   ROUNDS rounds of ours then srb on the whole tape, at its times
tape_start() {
  [ "${TAPE_SECS:-0}" -gt 0 ] && [ -n "${NEB_ADDRESS:-}" ] || return
  mkdir -p $B
  ( cd $R/earn && node native/neb/tools/nebreplay.js record --pool "$POOL" --address "$NEB_ADDRESS" --worker "${WORKER:-n1}tape" \
      --secs "$TAPE_SECS" --out $B/tape.jsonl > $B/record.log 2>&1; echo done >> $B/record.log ) &
  say "tape: recording ${TAPE_SECS}s"
}

# rleg MINER MODE: one leg on the tape. MODE is "steady" or "replay".
rleg() {
  local who=$1 mode=$2 spid mpid secs args d=/opt/srb srbx t0 api
  args="--tape $B/tape.jsonl --port 3471 --bits ${BITS:-30} --dataset $DATASET --check ${CHECK:-10}"
  if [ "$mode" = steady ]; then secs=${STEADY_SECS:-300}; args="$args --steady 1 --pick ${STEADY_PICK:-0} --secs $secs"
  else secs=$(( $(tail -1 $B/tape.jsonl | jq -r .t) / 1000 + 10 )); args="$args --secs $secs"; fi
  cd $R/earn || fail "no earn"
  # shellcheck disable=SC2086
  node native/neb/tools/nebreplay.js serve $args > $B/serve.log 2>&1 & spid=$!
  sleep 2
  if [ "$who" = ours ]; then
    UV_THREADPOOL_SIZE=8 node native/neb/tools/nebmine.js --addon $ADDON --dataset $DATASET --pool 127.0.0.1:3471 \
      --address "$NEB_ADDRESS" --worker "${WORKER:-n1}" --secs $((secs + 30)) --every "${EVERY:-10}" > $B/rmine.log 2>&1 & mpid=$!
    ( tail -n +1 -f --pid=$spid $B/rmine.log 2> /dev/null | grep --line-buffered -E 'status|table|error' | sed -u "s/^/r$mode ours /" | emit ) &
  else
    srbx=$d/SRBMiner-Multi-${SRB_VER//./-}/SRBMiner-MULTI
    srb_get || return
    (cd "$(dirname "$srbx")" && exec "$srbx" --algorithm neb --pool 127.0.0.1:3471 --wallet "$NEB_ADDRESS.${WORKER:-n1}srb" \
       --disable-cpu --api-enable --api-port 21550 ${SRB_ARGS:-} > $d/srb.log 2>&1) & mpid=$!
    t0=$(date +%s)
    while kill -0 $spid 2> /dev/null; do
      sleep 2
      api=$(curl -s -m 1 http://127.0.0.1:21550 | jq -r '[.algorithms[0].hashrate.gpu.total, .algorithms[0].shares.accepted] | @tsv' 2>/dev/null | tr '\t' ' ')
      say "r$mode srb t=$(( $(date +%s) - t0 )) hs/accepted=${api:-?} gpu=$(smi)"
    done
  fi
  wait $spid
  kill $mpid 2> /dev/null; pkill -f SRBMiner-MULTI; sleep 3; kill -9 $mpid 2> /dev/null
  grep -a -E 'block |total|above|left|listening|logged|connected|got|no miner' $B/serve.log | sed "s/^/r$mode $who /" | emit
  [ "$who" = srb ] && tr '\r' '\n' < $d/srb.log | LC_ALL=C tr -cd ' -~\n' | grep -a -v '^\s*$' | tail -15 | sed "s/^/r$mode srb log /" | emit
  say "end r$mode $who"
}

tape_wait() {
  local n=0
  while [ $n -lt 3000 ]; do
    [ "$1" = steady ] && grep -q 'mining.notify.*\\"slot\\":1,' $B/tape.jsonl 2> /dev/null && return
    grep -q '^done' $B/record.log 2> /dev/null && return
    sleep 5; n=$((n + 5))
  done
}
# RWHO: which miners each round runs, in order (default "ours srb").
steady() { tape_wait steady; sleep 20; local r w; for r in $(seq 1 "${ROUNDS:-2}"); do for w in ${RWHO:-ours srb}; do rleg $w steady; done; done; }
replay() { tape_wait replay; local r w; for r in $(seq 1 "${ROUNDS:-1}"); do for w in ${RWHO:-ours srb}; do rleg $w replay; done; done; }

say "boot nbox sha ${BASE_SHA:-none}, stages ${STAGES:-default}"
[ -n "${BASE_SHA:-}" ] || idle "no BASE_SHA"
if [ $AMD = 1 ]; then
  command -v jq > /dev/null 2>&1 || apt-get install -y -qq --no-install-recommends jq > /dev/null 2>&1
  say "card $(timeout 60 rocminfo 2> /dev/null | grep -m1 -E 'Marketing Name:.*(Radeon|AMD)' | sed 's/.*Marketing Name: *//'), $(nproc) threads"
else
  say "card $(nvidia-smi -i 0 --query-gpu=name,driver_version,compute_cap,power.limit,clocks.max.sm,memory.total --format=csv,noheader 2>&1 | head -1)"
  setup
  fetch
  tape_start
fi
dataset
build
for st in ${STAGES:-verify live mine}; do
  say "stage $st"
  case $st in
    verify) verify ;;
    live) live ;;
    mine) mine ;;
    srb) srb ;;
    race) race ;;
    steady) steady ;;
    replay) replay ;;
    bench) bench ;;
    supr) supr ;;
    cli) cli ;;
    isa) isa ;;
    dual) dual ;;
    *) say "unknown stage $st" ;;
  esac
done
say "all done"
[ $AMD = 1 ] && exit 0
idle "until the next set-env"
