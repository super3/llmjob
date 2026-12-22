#!/bin/bash
# goal/s4-amd: compiles each form of PEARL_AMD_T96 for the two RDNA 4 targets, no GPU, and prints the fold's
# registers, spills and instruction counts. "identity" compares the default build's device code with the base commit's.
set -u
O=build/s4; mkdir -p $O
BT=$PWD/../../../basetree/earn/native   # the base commit, checked out beside this one (native-core.yml)
OD=/opt/rocm/lib/llvm/bin/llvm-objdump
# co FILE.o ARCH: its device code object, out of the offload bundle clang may have put it in.
co() {
  if head -c 24 "$1" | grep -q __CLANG_OFFLOAD_BUNDLE__; then
    local t; t=$(/opt/rocm/lib/llvm/bin/clang-offload-bundler -list -type=o -input="$1" | grep amdgcn | head -n 1)
    /opt/rocm/lib/llvm/bin/clang-offload-bundler -unbundle -type=o -targets="$t" -input="$1" -output="$1.co" && echo "$1.co"
  else echo "$1"; fi
}
if [ "${1:-}" = identity ]; then
  archs="gfx908 gfx90a gfx942 gfx950 gfx1030 gfx1031 gfx1032 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 gfx1200 gfx1201"
  ./build-amd.sh check > $O/head-check.txt 2>&1; tail -n 1 $O/head-check.txt
  for a in $archs; do cp build/check/$a.o $O/$a.head.o; done
  # The base's sources in this folder's place, so both compile under the same paths.
  mkdir -p /tmp/keep && cp src/* /tmp/keep/ && cp $BT/amd/src/* src/ && cp build-amd.sh /tmp/keep/ || exit 1
  cmp ../src/pearl_kernel.cu $BT/src/pearl_kernel.cu && cmp src/pearl_amd_fold.h $BT/amd/src/pearl_amd_fold.h || exit 1
  rm -rf build/check
  ./build-amd.sh check > $O/base-check.txt 2>&1; tail -n 1 $O/base-check.txt
  bad=0
  for a in $archs; do
    h=$($OD -d --no-show-raw-insn "$(co $O/$a.head.o $a)" | tail -n +4 | md5sum | cut -c1-12)
    b=$($OD -d --no-show-raw-insn "$(co build/check/$a.o $a)" | tail -n +4 | md5sum | cut -c1-12)
    n=$($OD -d "$(co build/check/$a.o $a)" | wc -l)
    echo "identity $a head $h base $b ($n lines) $([ "$h" = "$b" ] && echo same || echo DIFFERENT)"
    [ "$h" = "$b" ] || bad=1
  done
  rm -f $O/*.o $O/*.co
  cp /tmp/keep/*.h /tmp/keep/*.cpp src/
  exit $bad
fi
T="-DPEARL_AMD_T96=1"; M="-DPEARL_AMD_T96_MAP=1"
FORMS=(
  "base|"
  "t96g4|$T"
  "t96g2|$T -DPEARL_AMD_W64K_GRP=2"
  "t96g1|$T -DPEARL_AMD_W64K_GRP=1"
  "t96r4|$T -DPEARL_AMD_W64K_RING=4"
  "t96r2|$T -DPEARL_AMD_W64K_RING=2"
  "t96g4m|$T $M"
  "t96g2m|$T $M -DPEARL_AMD_W64K_GRP=2"
  "t96g1m|$T $M -DPEARL_AMD_W64K_GRP=1"
  "t96r4m|$T $M -DPEARL_AMD_W64K_RING=4"
  "c2g2|$T -DPEARL_AMD_T96_WC=2 -DPEARL_AMD_W64K_GRP=2"
  "c2g2m|$T -DPEARL_AMD_T96_WC=2 $M -DPEARL_AMD_W64K_GRP=2"
  "c2r4m|$T -DPEARL_AMD_T96_WC=2 $M -DPEARL_AMD_W64K_RING=4"
  "share|-DPEARL_AMD_ALLSHARE=1"
  "hwid|-DPEARL_AMD_HWID=1"
)
printf '%-8s %-7s %6s %6s %8s %6s %6s %7s %6s | %s\n' form target VGPRs SGPRs scratch vspill sspill LDS waves "loop: wmma bufload dsxor vxor barrier delay wait"
for f in "${FORMS[@]}"; do
  n=${f%%|*}; fl=${f#*|}
  for a in gfx1201 gfx1200; do
    rm -f build/check/$a.*
    PEARL_AMD_CFLAGS="$fl" ./build-amd.sh check $a > $O/$n.$a.txt 2>&1
    log=build/check/$a.txt
    [ -f build/check/$a.o ] || { echo "$n $a: compile failed"; grep -m5 -E 'error' $log; continue; }
    cp $log $O/$n.$a.log
    r=$(awk '/remark: Function Name: /{n=$(NF-1)} n=="pearl_amd_fold_wmma12"{ if(/ VGPRs: /)v=$(NF-1); if(/ TotalSGPRs: | SGPRs: /)s=$(NF-1); if(/ScratchSize/)c=$(NF-1); if(/VGPRs Spill/)vs=$(NF-1); if(/SGPRs Spill/)ss=$(NF-1); if(/Occupancy/)o=$(NF-1); if(/LDS Size/)l=$(NF-1)} END{printf "%6s %6s %8s %6s %6s %7s %6s",v,s,c,vs,ss,l,o}' $log)
    $OD -d --no-show-raw-insn --disassemble-symbols=pearl_amd_fold_wmma12 "$(co build/check/$a.o $a)" > $O/$n.$a.s
    c=$(python3 s4-loop.py $O/$n.$a.s 2>&1)
    printf '%-8s %-7s %s | %s\n' $n $a "$r" "$c"
  done
done
