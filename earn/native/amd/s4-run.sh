#!/bin/bash
# goal/s4-amd: races the forms of PEARL_AMD_T96 against the default fold and a twin of it on one PC. Run by
# amdtest.sh's run task from earn/native/amd (RUN_GZ_B64 = "bash s4-run.sh"). hashrate.js for S4_SECS after S4_WARM,
# S4_ROUNDS rounds, the order turning by one each round, with amd-smi's watts and clock beside each leg.
#   S4_FORMS   "name=flags;name=flags"      S4_SHOW  forms run once for 12 s with their stderr shown (PEARL_AMD_HWID)
#   S4_CHECK   forms whose fold test runs before the race, and S4_VERIFY  forms whose hits are checked after it
set -u
FORMS=${S4_FORMS:-base=;twin=-DPEARL_AMD_GOALTWIN=1}
ROUNDS=${S4_ROUNDS:-3}; SECS=${S4_SECS:-40}; WARM=${S4_WARM:-15}
ARCH=${ARCH:-$(timeout 60 rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]{3,4}' | grep -v '^gfx000' | head -1)}
SMI=/opt/rocm-wsl/bin/amd-smi
V=/root/s4; mkdir -p $V
out() { local l="[amdtest] $(date -u +%T) s4 $*"; echo "$l"; { echo "$l" > /proc/1/fd/1; } 2>/dev/null || true; }
out "start $ARCH commit $(git rev-parse --short=12 HEAD); $FORMS; $ROUNDS rounds of ${SECS}s after ${WARM}s"
timeout 20 $SMI metric 2>/dev/null | grep -iE 'power|limit' | grep -v 'N/A' | head -8 | tr -s ' ' | tr '\n' ';' > $V/pw; out "smi power: $(cut -c1-300 $V/pw)"
out "smi header: $(timeout 20 $SMI monitor -p -t -u -m -v --csv 2>/dev/null | sed -n 1p | tr -d ' ')"
names=()
# Each form builds in a copy of the native folder of its own, three at a time.
IFS=';' read -ra L <<< "$FORMS"
t0=$(date +%s)
build() {   # NAME FLAGS
  [ -f $V/$1.node ] && return 0
  rm -rf $V/t-$1; mkdir -p $V/t-$1; cp -r .. $V/t-$1/native; rm -rf $V/t-$1/native/amd/build
  ( cd $V/t-$1/native/amd && PEARL_AMD_CFLAGS="$2" ./build-amd.sh gpu "$ARCH" ) > $V/$1.log 2>&1
  cp $V/t-$1/native/amd/build/pearl_core_hip.node $V/$1.node 2>/dev/null
  cp $V/t-$1/native/amd/build/pearl_amd_foldtest $V/$1.ft 2>/dev/null
  rm -rf $V/t-$1
}
for f in "${L[@]}"; do
  [ -n "$f" ] || continue
  while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 1; done
  build "${f%%=*}" "${f#*=}" &
done
wait
for f in "${L[@]}"; do
  [ -n "$f" ] || continue
  n=${f%%=*}
  if [ ! -f $V/$n.node ]; then out "$n build FAIL: $(grep -m2 -E 'error' $V/$n.log | tr '\n' '|' | cut -c1-300)"; continue; fi
  out "$n md5 $(md5sum $V/$n.node | cut -c1-8) (${f#*=})"
  names+=("$n")
done
out "built in $(( $(date +%s) - t0 ))s"
leg() {   # NAME SECS WARM
  local wp r w
  ( sleep $(( $3 + 2 )); while :; do timeout 8 $SMI monitor -p -t -u -m -v --csv 2>/dev/null | sed -n 2p | tr -d ' '; sleep 3; done ) > $V/w 2>&1 & wp=$!
  timeout 300 node ../probes/hashrate.js $V/$1.node "$2" "$3" > $V/h 2>&1
  kill $wp 2>/dev/null; wait $wp 2>/dev/null
  r=$(grep -E '"th"' $V/h | tail -1 | sed -nE 's/.*"k":([0-9]+).*"th":([0-9.]+),"sd":([0-9.]+),"n":([0-9]+).*/th=\2 sd=\3 n=\4 k=\1/p')
  [ -n "$r" ] || r="NO RATE: $(grep -v nvidia-smi $V/h | tail -2 | tr '\n' '|' | cut -c1-260)"
  # gpu,xcp,power_usage,max_power,hotspot,memory temperature,gfx_clk,...: means over the lines whose power reads.
  w=$(awk -F, '$3+0>0{n++; w+=$3; cap=$4; t+=$5; tm+=$6; c+=$7; mc+=$10} END{if(!n){print "smi none";exit} printf "W=%.1f cap=%s MHz=%.0f mem=%.0f T=%.0f/%.0f (n=%d)",w/n,cap,c/n,mc/n,t/n,tm/n,n}' $V/w)
  echo "$r $w"
}
N=${#names[@]}
for n in ${S4_SHOW:-}; do
  [ -f $V/$n.node ] || continue
  timeout 120 node ../probes/hashrate.js $V/$n.node 10 2 2>&1 | grep -E 'hwid|error|"th"' | head -60 | while IFS= read -r l; do out "$n | ${l:0:300}"; done
done
for n in ${S4_CHECK:-}; do
  [ -f $V/$n.ft ] || { out "$n foldtest: no binary"; continue; }
  timeout 300 $V/$n.ft 4096 1024 7 1 1 all 4096 > $V/ft 2>&1; rc=$?
  out "$n foldtest rc=$rc: $(tail -n 3 $V/ft | tr '\n' '|' | cut -c1-330)"
done
race=()
for n in "${names[@]}"; do case " ${S4_SHOW:-} " in *" $n "*) ;; *) race+=("$n") ;; esac; done
N=${#race[@]}
out "warm-up: ${race[0]} $(leg "${race[0]}" 30 5)"
for ((i = 0; i < ROUNDS; i++)); do
  for ((q = 0; q < N; q++)); do
    n=${race[$(( (q + i) % N ))]}
    out "R$((i + 1 + ${S4_FROM:-0})) $n $(leg "$n" "$SECS" "$WARM")"
    [ $i = 0 ] && [ $q = 0 ] && out "smi line: $(tail -n 1 $V/w | cut -c1-200)"
  done
done
for n in ${S4_VERIFY:-}; do
  [ -f $V/$n.node ] || continue
  timeout 400 node ../probes/verify-hits.js $V/$n.node 120 > $V/vh 2>&1; rc=$?
  out "$n verify-hits rc=$rc: $(tail -n 3 $V/vh | tr '\n' '|' | cut -c1-330)"
done
out "done"
