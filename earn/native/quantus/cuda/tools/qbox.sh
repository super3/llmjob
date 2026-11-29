#!/bin/bash
# Box script for testing the Quantus CUDA core on a Salad PC (or any Linux box with an NVIDIA card). The container
# command fetches this file at SCRIPT_SHA (default BASE_SHA) and runs it, as nvtest.sh's boxes do. It installs CUDA
# 12.8.1's compiler (the archives and checksums nvtest.sh pins) and Node 22, fetches the repo at BASE_SHA, builds
# quantus_cuda.node for this card with cuda/build.sh, and runs the STAGES in order:
#
#   verify   verify-core.js on card 0 (the five checks)
#   fault    verify-core.js with cubins that fault in the patched kernel's check (tools/qc_fault.cu: a trap, then an
#            illegal address) as QUANTUS_CUDA_CUBIN_FILE: the check runs in a child process, so the core must log that
#            the patched kernel is not used and pass on the compiled kernel. Then the same cubin straight into
#            createCore in one process (no child): the open must fail with a clear error, not hand back a dead core.
#   ubench   integer issue rates per SM per clock (tools/ubench.cu)
#   parts    SM-cycles of each part of the kernel alone (tools/partbench.cu), as built and with PARTS_ALT1..3's flags
#   race     ROUNDS rounds of: ours, official, each SECS seconds (tools/qcbench.cu; the official kernel is
#            quantus-miner's mining.cu at a pinned commit, checked by SHA-256), with clock, power and temperature
#            every 5 s. Each leg ends with an "end" line: mean MH/s and mean clock, power, temperature.
#   srb      SRBMiner-MULTI SRB_VER for SRB_SECS seconds against tools/mockpool.js on 127.0.0.1 (no wallet, nothing
#            leaves the box but SRBMiner's own dev-fee connection): its API hashrate and the pool's valid-share rate,
#            sampled every 15 s, with clock, power and temperature. Observation only.
#
# Then it sleeps, so the logs can be read and set-env can start the next run. Every line is
# "[nvtest] HH:MM:SS <text>", at most 400 characters. Nothing here prints environment variables.
#
# Environment: BASE_SHA (required), STAGES (default "verify ubench race srb"), ROUNDS (2), SECS (60), SRB_SECS (300),
# OFFICIAL (0: leave the official kernel out of the race),
# DEFS (extra nvcc -D flags for our build), OURS_ALT, OURS_ALT2 .. OURS_ALT5 (more builds of ours with these -D
# flags, raced as alt1 .. alt5), VERIFY_ALTS (1: also build each alt as a quantus_cuda.node and run verify-core
# on it), CUDA13 (1: also install CUDA 13.3.1's compiler in /opt/cuda13; a build whose flags start with "@13" is
# made with it, e.g. OURS_ALT2="@13 -DQC_SQRF=1" or DEFS="@13"). A CUDA 13 build needs driver 580 or newer.
# CUBIN1 .. CUBIN9 (on an RTX 30 or 40 card: patched kernels made by sm86/build.py with these extra flags, "-"
# for none; each runs through QUANTUS_CUDA_CUBIN_FILE in verify, whose startup check must pass, and is raced as cub1,
# cub2 .. cub9). A flag -DQC_ALUFIX=<mask> also runs sm86/alufix.py on the result. On an RTX 50 card, "@13" first
# builds it with CUDA 13.3 (needs CUDA13=1; run with DEFS="@13" so the core that loads it is a CUDA 13 build too).
# REF_SHA: another commit of the repo, fetched to /opt/llmjob-ref and raced as "ref" from its own qcbench.cu and
# qc_host.cu (REF_DEFS are its flags, "@13" first for CUDA 13.3; REF_ALT, when set, is a second build of it, "ref2").
# On an RTX 30 or 40 card ref runs that commit's own patched kernel when its sm86/build.py builds one whose hash its
# .ref lists, as the shipped core does. This is how a change to the core's interface is timed against the commit
# before it: the two trees cannot share one qcbench.
set -u
RREF=/opt/llmjob-ref
R=/opt/llmjob
CUDA=/opt/cuda
NODE=/opt/node
B=/opt/qb
RD=https://developer.download.nvidia.com/compute/cuda/redist
NVCC_VER=V12.8.93
CUDA_PARTS="cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz|9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz|8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz|0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
cuda_cuobjdump/linux-x86_64/cuda_cuobjdump-linux-x86_64-12.8.90-archive.tar.xz|dbf41355a0f7a8aa491c1839a6c6ff8df02cdb6c6eefd66360543616c1b4980f
cuda_nvdisasm/linux-x86_64/cuda_nvdisasm-linux-x86_64-12.8.90-archive.tar.xz|8ac63f4079c47707ec958af3a97ceeb18194e16827a2766058f5872f6c3412ae"
CUDA13_DIR=/opt/cuda13
NVCC13_VER=V13.3.73
# From redistrib_13.3.1.json, as earn/tuning/salad/nvtest.sh pins them.
CUDA13_PARTS="cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.3.73-archive.tar.xz|2ff9f9954060794a1c5134a933ccb45bec723d866b2629dadfe4a1a313f21068
cuda_crt/linux-x86_64/cuda_crt-linux-x86_64-13.3.73-archive.tar.xz|1251aa9d668c607a103489cd2250773701e83a313e355578044622cf36713a9d
libnvvm/linux-x86_64/libnvvm-linux-x86_64-13.3.73-archive.tar.xz|206b1ab4979c09b5c32f8bf907c42bc9e16cd7454cf6036f524c45a58d060f93
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz|1e59c4888267d27ba1a9bd0f3669a6439db1334a96e754cd9013c7c73e18dc9d
cccl/linux-x86_64/cccl-linux-x86_64-13.3.3.4.1-archive.tar.xz|26957cede74f9341174ecaf0372f3f886e7c46ceccb98d6dc775fe2b68d19268
cuda_cuobjdump/linux-x86_64/cuda_cuobjdump-linux-x86_64-13.3.73-archive.tar.xz|2f3cd496b9183ca2de9e17dbcd7f992eac3cd4475052b151605d9e8445736b94"
NODE_TGZ=node-v22.23.2-linux-x64.tar.xz
NODE_SHA=d60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307
OFF_SHA=7d6af15a245733558ca7c263515bd95bb3d25cfc
OFF_SRC_SHA=2d9de99d2c8fdf70bca69cebabd4b5ebb63f805448d1b2cf43ff5d2fc4c241f5
SRB_VER=${SRB_VER:-3.8.6}; SRB_MD5=${SRB_MD5:-38128fa15afff3c488e53726aa251249}
export DEBIAN_FRONTEND=noninteractive

say() { echo "[nvtest] $(date -u +%T) $*"; }
emit() {
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line//$'\r'/ }
    [ -z "${line//[[:space:]]/}" ] && continue
    while [ ${#line} -gt 380 ]; do say "${line:0:380}"; line="+${line:380}"; done
    say "$line"
  done
}
idle() { say "idle $*"; sleep infinity; }
fail() { say "FAIL $*"; idle "after a failure"; }
smi() { nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

# install_cuda DIR VERSION PARTS: the toolkit's archives, each checked against its SHA-256.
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

setup() {
  { apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates xz-utils g++ make \
      wget jq procps python3; } > /root/apt.log 2>&1 || { tail -5 /root/apt.log | emit; fail "apt-get install"; }
  # The patched kernels' build (sm86/build.py) needs nvdisasm, which older boxes' toolkit lacks: install again.
  [ -x "$CUDA/bin/nvdisasm" ] || rm -rf "$CUDA"
  install_cuda "$CUDA" "$NVCC_VER" "$CUDA_PARTS"
  [ "${CUDA13:-0}" = 1 ] && install_cuda "$CUDA13_DIR" "$NVCC13_VER" "$CUDA13_PARTS"
  if [ ! -x "$NODE/bin/node" ]; then
    curl -fsSL --retry 3 "https://nodejs.org/dist/v22.23.2/$NODE_TGZ" -o /root/node.txz || fail "node download"
    echo "$NODE_SHA  /root/node.txz" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "node checksum"
    mkdir -p "$NODE" && tar -xJf /root/node.txz -C "$NODE" --strip-components=1 || fail "node unpack"
  fi
  export PATH="$NODE/bin:$CUDA/bin:$PATH"
  local v13=""
  [ "${CUDA13:-0}" = 1 ] && v13=" and $("$CUDA13_DIR/bin/nvcc" --version | grep -oE 'V[0-9.]+' | tail -1)"
  say "setup ok: nvcc $("$CUDA/bin/nvcc" --version | grep -oE 'V[0-9.]+' | tail -1)$v13, node $(node --version)"
}

fetch() {
  rm -rf "$R" && mkdir -p "$R" && cd "$R" || fail "no $R"
  if ! { git init -q && git remote add origin https://github.com/super3/llmjob.git \
         && git fetch -q --depth 1 origin "$BASE_SHA" && git checkout -q FETCH_HEAD; } > /root/git.log 2>&1; then
    tail -3 /root/git.log | emit
    fail "fetch $BASE_SHA"
  fi
  say "fetch ok $(git rev-parse --short=12 HEAD)"
  [ -n "${REF_SHA:-}" ] || return 0
  rm -rf "$RREF" && mkdir -p "$RREF" && cd "$RREF" || fail "no $RREF"
  if ! { git init -q && git remote add origin https://github.com/super3/llmjob.git \
         && git fetch -q --depth 1 origin "$REF_SHA" && git checkout -q FETCH_HEAD; } > /root/gitref.log 2>&1; then
    tail -3 /root/gitref.log | emit
    fail "fetch ref $REF_SHA"
  fi
  say "fetch ref ok $(git rev-parse --short=12 HEAD)"
}

# build_ref NAME FLAGS: the reference commit's qcbench as $B/NAME; on sm_86 and sm_89 with its own patched kernel.
build_ref() {
  local name=$1 x=$2 QR=$RREF/earn/native/quantus/cuda cc=$3 d f
  "$(tc "$x")/bin/nvcc" -O3 -std=c++17 $G $(fl "$x") -I $QR -o $B/$name.bin $QR/tools/qcbench.cu $QR/qc_host.cu \
    > $B/bref.log 2>&1 || { tail -8 $B/bref.log | emit; fail "build $name"; }
  f=""
  if [ "$cc" = 86 ] || [ "$cc" = 89 ]; then
    d=$B/$name.d
    rm -rf $d
    python3 $QR/sm86/build.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $d --arch sm_$cc > $B/$name.cub.log 2>&1
    tail -1 $B/$name.cub.log | emit
    f=$(ls $d/qc_sm$cc.cubin 2> /dev/null | head -1)
    [ -n "$f" ] || say "$name: no listed patched kernel at the reference commit; it runs the compiled one"
  fi
  if [ -n "$f" ]; then
    printf '#!/bin/bash\nQUANTUS_CUDA_CUBIN_FILE=%s QUANTUS_CUDA_LOG=1 exec %s "$@"\n' "$f" "$B/$name.bin" > $B/$name
  else
    printf '#!/bin/bash\nexec %s "$@"\n' "$B/$name.bin" > $B/$name
  fi
  chmod +x $B/$name
  ALTS="$ALTS $name"
}

# tc FLAGS: the toolkit a build's flags pick ("@13" first: CUDA 13.3); fl FLAGS: the flags without it.
tc() { case "$1" in @13*) echo "$CUDA13_DIR" ;; *) echo "$CUDA" ;; esac; }
fl() { case "$1" in @13*) echo "${1#@13}" ;; *) echo "$1" ;; esac; }

build() {
  local cc t0 Q=$R/earn/native/quantus/cuda
  t0=$(date +%s)
  cc=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
  [ -n "$cc" ] || fail "no compute capability"
  mkdir -p $B
  OUT=$B/quantus_cuda.node DEFS="$(fl "${DEFS:-}")" CUDA_HOME=$(tc "${DEFS:-}") NODE_INCLUDE=$NODE/include/node \
    bash $Q/build.sh "$cc" > $B/build.log 2>&1 \
    || { grep -m6 -iE "error" $B/build.log | emit; tail -3 $B/build.log | emit; fail "build"; }
  G="-gencode=arch=compute_$cc,code=sm_$cc"
  "$(tc "${DEFS:-}")/bin/nvcc" -O3 -std=c++17 $G $(fl "${DEFS:-}") -I $Q -o $B/ours $Q/tools/qcbench.cu \
    $Q/qc_host.cu > $B/b2.log 2>&1 || { tail -8 $B/b2.log | emit; fail "build qcbench"; }
  local k v
  ALTS=""
  for k in 1 2 3 4 5; do
    v=OURS_ALT$k; [ $k = 1 ] && v=OURS_ALT
    if [ -n "${!v:-}" ]; then
      "$(tc "${!v}")/bin/nvcc" -O3 -std=c++17 $G $(fl "${!v}") -I $Q -o $B/alt$k $Q/tools/qcbench.cu $Q/qc_host.cu \
        > $B/b3.log 2>&1 || { tail -8 $B/b3.log | emit; fail "build alt$k"; }
      if [ "${VERIFY_ALTS:-0}" = 1 ]; then
        OUT=$B/alt$k.node DEFS="$(fl "${!v}")" CUDA_HOME=$(tc "${!v}") NODE_INCLUDE=$NODE/include/node \
          bash $Q/build.sh "$cc" > $B/b3n.log 2>&1 || { tail -5 $B/b3n.log | emit; fail "build alt$k.node"; }
      fi
      ALTS="$ALTS alt$k"
    fi
  done
  # CUBIN1..5: patched kernels (sm86/build.py --arch sm_$cc with these extra flags), run by $B/ours through
  # QUANTUS_CUDA_CUBIN_FILE. A hash not listed in the .ref leaves the file as .unverified: that is the one tried.
  CUBS=""
  for k in 1 2 3 4 5 6 7 8 9; do
    v=CUBIN$k
    [ -n "${!v:-}" ] || continue
    if [ "$cc" != 75 ] && [ "$cc" != 86 ] && [ "$cc" != 89 ] && [ "$cc" != 120 ]; then say "cub$k: no patched kernel for sm_$cc"; continue; fi
    local d=$B/cub$k.d f x=${!v}
    [ "$x" = - ] && x=""
    rm -rf $d
    if [ "$cc" = 75 ] || [ "${x#h:}" != "$x" ]; then
      # The hand-written body (sm75/build75.py): on RTX 20 CUBINk holds its key=value options; on RTX 30 or 40 a
      # value that starts with "h:" asks for it (the compact kernel with the hand body) in place of sm86/build.py.
      # "options // -D flags" also passes flags to the compile (e.g. "imx=7 // -DQC_DESYNC=8")
      local xo=${x#h:} xd=""
      [ "${xo#*//}" != "$xo" ] && { xd=${xo#*//}; xo=${xo%%//*}; }
      python3 $Q/sm75/build75.py $CUDA/bin/nvcc $CUDA/bin/nvdisasm $d --arch sm_$cc --opts="$xo" --defs="$xd" > $B/cub$k.log 2>&1
    else
      # "@13" first: built with CUDA 13.3 (CUDA13=1), e.g. the RTX 50 hand body as the CUDA 13 core runs it
      python3 $Q/sm86/build.py "$(tc "$x")/bin/nvcc" $CUDA/bin/nvdisasm $d --arch sm_$cc --defs="$(fl "$x")" > $B/cub$k.log 2>&1
    fi
    tail -2 $B/cub$k.log | emit
    f=$(ls $d/qc_sm$cc.cubin $d/qc_sm$cc.cubin.unverified 2> /dev/null | head -1)
    [ -n "$f" ] || { say "cub$k: build.py made no cubin"; continue; }
    printf '#!/bin/bash\nQUANTUS_CUDA_CUBIN_FILE=%s QUANTUS_CUDA_LOG=1 exec %s "$@"\n' "$f" "$B/ours" > $B/cub$k
    chmod +x $B/cub$k
    CUBS="$CUBS cub$k"
    eval "CUBF$k=$f"
  done
  ALTS="$ALTS$CUBS"
  if [ -n "${REF_SHA:-}" ]; then
    build_ref ref "${REF_DEFS:-${DEFS:-}}" "$cc"
    [ -n "${REF_ALT:-}" ] && build_ref ref2 "$REF_ALT" "$cc"
  fi
  nvcc -O3 -std=c++17 $G -o $B/ubench $Q/tools/ubench.cu > $B/b4.log 2>&1 || { tail -8 $B/b4.log | emit; fail "build ubench"; }
  # partbench: the kernel's parts alone (tools/partbench.cu), as built and with each PARTS_ALT1..3's flags.
  nvcc -O3 -std=c++17 $G -I $Q -o $B/partbench $Q/tools/partbench.cu > $B/b7.log 2>&1 || { tail -8 $B/b7.log | emit; fail "build partbench"; }
  # lab: probes for new arithmetic (tools/lab.cu), built only when its stage is asked for.
  case " ${STAGES:-} " in *" lab "*)
    "$(tc "${LAB_DEFS:-}")/bin/nvcc" -O3 -std=c++17 $G -I $Q $(fl "${LAB_DEFS:-}") -o $B/lab $Q/tools/lab.cu > $B/b8.log 2>&1 || { tail -8 $B/b8.log | emit; fail "build lab"; } ;;
  esac
  for k in 1 2 3; do
    v=PARTS_ALT$k
    [ -n "${!v:-}" ] || continue
    nvcc -O3 -std=c++17 $G -I $Q ${!v} -o $B/partbench$k $Q/tools/partbench.cu > $B/b7.log 2>&1       || { tail -8 $B/b7.log | emit; fail "build partbench$k"; }
  done
  if [ "${CUDA13:-0}" = 1 ]; then
    "$CUDA13_DIR/bin/nvcc" -O3 -std=c++17 $G -o $B/ubench13 $Q/tools/ubench.cu > $B/b4.log 2>&1       || { tail -8 $B/b4.log | emit; fail "build ubench13"; }
  fi
  mkdir -p $B/off
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/Quantus-Network/quantus-miner/$OFF_SHA/crates/engine-cuda/src/kernels/mining.cu" \
    -o $B/off/mining.cu || fail "official kernel download"
  echo "$OFF_SRC_SHA  $B/off/mining.cu" | sha256sum -c --quiet - > /dev/null 2>&1 || fail "official kernel checksum"
  nvcc -O3 -std=c++17 $G -DOFFICIAL -I $B/off -o $B/official $Q/tools/qcbench.cu > $B/b5.log 2>&1 \
    || { tail -8 $B/b5.log | emit; fail "build official"; }
  say "build ok sm_$cc in $(( $(date +%s) - t0 ))s"
}

verify() {
  cd $R/earn || fail "no earn"
  local a
  node native/quantus/verify-core.js --addon $B/quantus_cuda.node --device 0 2>&1 | emit
  say "verify rc=${PIPESTATUS[0]}"
  for a in $ALTS; do
    [ -f $B/$a.node ] || continue
    node native/quantus/verify-core.js --addon $B/$a.node --device 0 2>&1 | sed "s/^/$a /" | emit
    say "verify $a rc=${PIPESTATUS[0]}"
  done
  local c f
  for c in $CUBS; do
    f=CUBF${c#cub}
    QUANTUS_CUDA_CUBIN_FILE=${!f} QUANTUS_CUDA_LOG=1 node native/quantus/verify-core.js --addon $B/quantus_cuda.node \
      --device 0 2>&1 | emit
    say "verify $c rc=${PIPESTATUS[0]}"
  done
}

fault() {
  cd $R/earn || fail "no earn"
  local m cc
  cc=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
  for m in 1 2; do
    "$CUDA/bin/nvcc" -cubin -arch=sm_$cc -DQC_FAULT=$m -o $B/fault$m.cubin $R/earn/native/quantus/cuda/tools/qc_fault.cu \
      > $B/bf.log 2>&1 || { tail -5 $B/bf.log | emit; fail "build fault$m"; }
    QUANTUS_CUDA_CUBIN_FILE=$B/fault$m.cubin QUANTUS_CUDA_LOG=1 node native/quantus/verify-core.js \
      --addon $B/quantus_cuda.node --device 0 2>&1 | sed "s/^/fault$m /" | emit
    say "fault$m rc=${PIPESTATUS[0]}"
  done
  QUANTUS_CUDA_CUBIN_FILE=$B/fault1.cubin QUANTUS_CUDA_LOG=1 node -e '
    const qc = require("./src/main/quantusCore");
    let c;
    try { c = require(process.argv[1]).createCore({ device: 0 }); } catch (e) { console.log("createCore threw: " + e.message); process.exit(2); }
    qc.verifyCore(c, { api: 2, bigCount: 2 ** 28, exactCount: 4096 }).then((r) => {
      console.log((r.ok ? "PASS" : "FAIL") + " in one process: " + r.checks.map((k) => k.name + (k.ok ? "" : " FAIL")).join(" "));
      c.close();
      process.exitCode = r.ok ? 0 : 1;
    }, (e) => { console.log("scan failed: " + e.message); process.exitCode = 1; });
  ' "$B/quantus_cuda.node" 2>&1 | sed "s/^/inproc /" | emit
  say "inproc rc=${PIPESTATUS[0]}"
}

# leg NAME SECS: one timed run of $B/NAME, sampling the card every 5 s.
leg() {
  local name=$1 secs=$2 pid n=0 c=0 w=0 t=0 s
  "$B/$name" "$secs" > "$B/$name.out" 2>&1 & pid=$!
  sleep 10
  while kill -0 $pid 2> /dev/null; do
    s=$(smi)
    if [ -n "$s" ]; then
      IFS=, read -r sc sw st su <<< "$s"
      n=$((n + 1)); c=$(awk -v a=$c -v b=$sc 'BEGIN{print a+b}'); w=$(awk -v a=$w -v b=$sw 'BEGIN{print a+b}')
      t=$(awk -v a=$t -v b=$st 'BEGIN{print a+b}')
    fi
    sleep 5
  done
  wait $pid
  local mean; mean=$(grep -oE 'mean [0-9.]+' "$B/$name.out" | awk '{print $2}')
  [ -n "$mean" ] || { tail -3 "$B/$name.out" | emit; }
  say "end $name ${mean:-?} MH/s over ${secs}s; $(awk -v n=$n -v c=$c -v w=$w -v t=$t 'BEGIN{if(n) printf "%.0f MHz %.1f W %.0f C (n=%d)", c/n, w/n, t/n, n; else print "no samples"}')"
}

race() {
  local r legs="ours official"
  legs="ours$ALTS"
  [ "${OFFICIAL:-1}" = 1 ] && legs="$legs official"
  for r in $(seq 1 "${ROUNDS:-2}"); do
    for l in $legs; do leg "$l" "${SECS:-60}"; done
  done
}

parts() {
  local k v
  say "partbench as built:"; $B/partbench "${PARTS_ITERS:-200}" 2>&1 | emit
  for k in 1 2 3; do
    v=PARTS_ALT$k
    [ -x $B/partbench$k ] && { say "partbench $k (${!v}):"; $B/partbench$k "${PARTS_ITERS:-200}" 2>&1 | emit; }
  done
}

# lab: tools/lab.cu once for each argument set in LAB_RUNS (sets split by ';', default "768 1 400").
lab() {
  local r
  IFS=';' read -ra r <<< "${LAB_RUNS:-768 1 400}"
  for a in "${r[@]}"; do $B/lab $a 2>&1 | emit; done
}

ubench() {
  $B/ubench 2000 2>&1 | emit
  [ -x $B/ubench13 ] && { say "ubench built with CUDA 13.3:"; $B/ubench13 2000 2>&1 | emit; }
}

# ub: sm75/ub75.py's timing kernels (instruction patterns and the hand body's blocks alone, in the kernel's own
# shape) through tools/qcdrv.cu, UB_SECS (6) seconds each, with the mean clock while each runs. UB_OPTS are the hand
# body's options, UB_ONLY a comma list of tests, UB_SETS more option sets for the blocks (tag:k=v,k=v;tag2:...). The kernels compute nothing; only their rates mean anything.
ub() {
  local Q=$R/earn/native/quantus/cuda d=$B/ub cc lib n pid c k s extra=""
  cc=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
  lib=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/wsl/lib/libcuda.so.1 2> /dev/null | head -1)
  [ -n "$lib" ] || { say "ub: no libcuda.so.1"; return; }
  [ "$cc" = 75 ] || extra="-DQC_COMPACT=2"
  mkdir -p $d
  nvcc -O3 -std=c++17 $G -I $Q -o $B/qcdrvh $Q/tools/qcdrv.cu -Xlinker "$lib" > $B/b7.log 2>&1 \
    || { tail -5 $B/b7.log | emit; say "ub: qcdrv build failed"; return; }
  nvcc -cubin -O3 -std=c++17 -arch=sm_$cc -DQC_HAND75=2 $extra -I $Q -o $d/raw.cubin $Q/qc_host.cu > $B/b8.log 2>&1 \
    || { tail -5 $B/b8.log | emit; say "ub: cubin build failed"; return; }
  NVDISASM=$CUDA/bin/nvdisasm python3 $Q/sm75/ub75.py $d/raw.cubin $d ${UB_ONLY:+only=$UB_ONLY} \
    ${UB_SETS:+"sets=$UB_SETS"} ${UB_OPTS:-imx=7 dmx=1 sq2=1 anch=6} > $d/list.txt 2>&1
  grep -v '^ubt ' $d/list.txt | tail -4 | emit
  while read -r _ n rest; do
    [ -f $d/$n.cubin ] || { say "ub $n: $rest"; continue; }
    $B/qcdrvh $d/$n.cubin time "${UB_SECS:-6}" > $d/$n.out 2>&1 & pid=$!
    sleep 2
    c=0; k=0
    while kill -0 $pid 2> /dev/null; do
      s=$(smi); s=${s%%,*}
      [ -n "$s" ] && { c=$((c + s)); k=$((k + 1)); }
      sleep 1
    done
    wait $pid
    say "ub $n $(grep -oE 'mean [0-9.]+|grid [0-9]+' $d/$n.out | tr '\n' ' ')clk $(( k ? c / k : 0 )) $rest"
    grep -q mean $d/$n.out || tail -2 $d/$n.out | emit
  done < <(grep '^ubt ' $d/list.txt)
}

# drv: the cubins in DRV (repo paths, the first the untouched one) through tools/qcdrv.cu: each checked against the
# compiled-in kernel, then ROUNDS rounds of SECS-second legs of each, in turn.
drv() {
  local Q=$R/earn/native/quantus/cuda c n r lib
  lib=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/wsl/lib/libcuda.so.1 2> /dev/null | head -1)
  [ -n "$lib" ] || { say "drv: no libcuda.so.1"; return; }
  nvcc -O3 -std=c++17 $G -I $Q -o $B/qcdrv $Q/tools/qcdrv.cu -Xlinker "$lib" > $B/b6.log 2>&1 \
    || { tail -5 $B/b6.log | emit; say "drv: build failed"; return; }
  local names=""
  for c in ${DRV:-}; do
    n=drv_$(basename "$c" .cubin)
    printf '#!/bin/sh\nexec %s %s time "$1"\n' "$B/qcdrv" "$R/$c" > "$B/$n" && chmod +x "$B/$n"
    say "check $n: $($B/qcdrv "$R/$c" check 10 2>&1 | tail -1)"
    names="$names $n"
  done
  for r in $(seq 1 "${ROUNDS:-2}"); do
    for n in $names; do leg "$n" "${SECS:-60}"; done
  done
}

# probe: each CUBINn's kernel, and the compiled one, through "qcdrv probe" (which nonces of a fixed line hit).
probe() {
  local Q=$R/earn/native/quantus/cuda c f lib
  lib=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/wsl/lib/libcuda.so.1 2> /dev/null | head -1)
  [ -n "$lib" ] || { say "probe: no libcuda.so.1"; return; }
  nvcc -O3 -std=c++17 $G -I $Q -o $B/qcdrv $Q/tools/qcdrv.cu -Xlinker "$lib" > $B/b6.log 2>&1     || { tail -5 $B/b6.log | emit; say "probe: build failed"; return; }
  say "probe compiled: $($B/qcdrv - probe 2>&1 | tail -1)"
  for c in $CUBS; do
    f=CUBF${c#cub}
    say "probe $c: $($B/qcdrv "${!f}" probe 2>&1 | tail -1)"
  done
}

srb() {
  local d=/opt/srb srbx t0 api p
  mkdir -p $d && cd $d || fail "no $d"
  if [ ! -d "$d/SRBMiner-Multi-${SRB_VER//./-}" ]; then
    curl -fsSL --retry 3 -o srb.tgz \
      "https://github.com/doktor83/SRBMiner-Multi/releases/download/$SRB_VER/SRBMiner-Multi-${SRB_VER//./-}-Linux.tar.gz" \
      || { say "srb download failed"; return; }
    echo "$SRB_MD5  srb.tgz" | md5sum -c --quiet - > /dev/null 2>&1 || { say "srb checksum failed"; return; }
    tar xzf srb.tgz || { say "srb unpack failed"; return; }
  fi
  srbx=$d/SRBMiner-Multi-${SRB_VER//./-}/SRBMiner-MULTI
  # A well-formed Quantus address (SS58 prefix 189) for a random key nobody holds: only the mock pool ever sees it.
  local addr; addr=$(node $R/earn/native/quantus/cuda/tools/qzaddr.js)
  node $R/earn/native/quantus/cuda/tools/mockpool.js --port 3334 --difficulty "${SRB_DIFF:-4000000000}" > $d/pool.log 2>&1 & p=$!
  sleep 2
  (cd "$(dirname "$srbx")" && "$srbx" --algorithm quantus --pool 127.0.0.1:3334 --wallet "$addr" --disable-cpu \
     --api-enable --api-port 21550 > $d/srb.log 2>&1) &
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "${SRB_SECS:-300}" ]; do
    sleep 15
    api=$(curl -s -m 3 http://127.0.0.1:21550 | jq -r '[.algorithms[0].hashrate.gpu.total, .algorithms[0].shares.accepted] | @tsv' 2>/dev/null)
    say "sample srb t=$(( $(date +%s) - t0 )) hs=${api:-?} gpu=$(smi) pool=$(grep -a '^t ' $d/pool.log | tail -1)"
  done
  pkill -f SRBMiner-MULTI; sleep 3; kill $p 2> /dev/null
  say "end srb: $(tr '\r' '\n' < $d/srb.log | grep -a -v '^\s*$' | tail -2 | tr '\n' ' ' | LC_ALL=C tr -cd ' -~' | tail -c 300)"
  grep -a -E 'rejected|login|method' $d/pool.log | head -5 | emit
}

# ncu: Nsight Compute (CUDA 13.3.1's redist, checked by SHA-256) on our hand kernel (cub1, so set CUBIN1) and on
# SRBMiner run unmodified against the mock pool: instruction counts by opcode, pipe use, registers, occupancy.
# Metrics only, as QBRIEF5 allows ("ncu, only if a miner runs under it unmodified"): no source or SASS pages.
NCU_PART="nsight_compute/linux-x86_64/nsight_compute-linux-x86_64-2026.2.1.5-archive.tar.xz|6d1e789b66b963b2b1d5380cb22efa9d94e2ba9f9c1324280c53fced7cf3e385"
ncu_stage() {
  local d=/opt/ncu n f h x
  if [ ! -x $d/ncu ]; then
    mkdir -p $d && cd $d || fail "no $d"
    f=${NCU_PART%%|*}; h=${NCU_PART##*|}
    curl -fsSL --retry 3 -o ncu.txz "$RD/$f" || { say "ncu download failed"; return; }
    echo "$h  ncu.txz" | sha256sum -c --quiet - > /dev/null 2>&1 || { say "ncu checksum failed"; return; }
    tar xJf ncu.txz --strip-components=1 || { say "ncu unpack failed"; return; }
    rm -f ncu.txz
  fi
  n="$d/ncu --section LaunchStats --section Occupancy --section ComputeWorkloadAnalysis --section InstructionStats --metrics sass__inst_executed_per_opcode,smsp__inst_executed.sum,sm__cycles_elapsed.max --print-metric-instances values --print-details all"
  if [ -x $B/cub1 ]; then
    timeout 300 $n -k regex:qc_scan --launch-skip 3 --launch-count 1 $B/cub1 5 > $B/ncu_ours.log 2>&1
    say "ncu ours rc=$?"; grep -a -vE '^\s*$|==PROF==' $B/ncu_ours.log | tail -80 | emit
  fi
  local sd=/opt/srb srbx addr p
  srbx=$sd/SRBMiner-Multi-${SRB_VER//./-}/SRBMiner-MULTI
  if [ ! -x "$srbx" ]; then
    mkdir -p $sd && cd $sd
    curl -fsSL --retry 3 -o srb.tgz "https://github.com/doktor83/SRBMiner-Multi/releases/download/$SRB_VER/SRBMiner-Multi-${SRB_VER//./-}-Linux.tar.gz" \
      && echo "$SRB_MD5  srb.tgz" | md5sum -c --quiet - > /dev/null 2>&1 && tar xzf srb.tgz || { say "srb fetch failed"; return; }
  fi
  addr=$(node $R/earn/native/quantus/cuda/tools/qzaddr.js)
  node $R/earn/native/quantus/cuda/tools/mockpool.js --port 3334 --difficulty 4000000000 > $sd/pool.log 2>&1 & p=$!
  sleep 2
  (cd "$(dirname "$srbx")" && timeout 600 $n --target-processes all --launch-skip ${NCU_SKIP:-40} --launch-count 1 \
     "$srbx" --algorithm quantus --pool 127.0.0.1:3334 --wallet "$addr" --disable-cpu > $B/ncu_srb.log 2>&1)
  say "ncu srb rc=$?"
  pkill -f SRBMiner-MULTI; kill $p 2> /dev/null
  grep -a -vE '^\s*$' $B/ncu_srb.log | grep -a -E '==PROF==|==ERROR==|==WARNING==|Section|---|[A-Za-z]' | grep -a -vE 'Speed|hashrate|Pool|pool' | tail -90 | emit
}

say "boot qbox sha ${BASE_SHA:-none}, stages ${STAGES:-default}"
[ -n "${BASE_SHA:-}" ] || idle "no BASE_SHA"
say "card $(nvidia-smi -i 0 --query-gpu=name,driver_version,compute_cap,power.limit,clocks.max.sm --format=csv,noheader 2>&1 | head -1)"
setup
fetch
build
for st in ${STAGES:-verify ubench race srb}; do
  say "stage $st"
  case $st in
    verify) verify ;;
    fault) fault ;;
    ubench) ubench ;;
    lab) lab ;;
    parts) parts ;;
    race) race ;;
    srb) srb ;;
    drv) drv ;;
    ub) ub ;;
    ncu) ncu_stage ;;
    probe) probe ;;
    *) say "unknown stage $st" ;;
  esac
done
say "all done"
idle "until the next set-env"
