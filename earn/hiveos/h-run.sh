#!/usr/bin/env bash
# Starts the miner. HiveOS runs this inside its miner screen, in a loop that
# starts it again 3 s after it ends. Output goes to the screen and to the log,
# so `miner log` and the web console both show it.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
. ./h-manifest.conf

# HiveOS runs h-config.sh, which writes this file, before every start.
if [[ ! -f $CUSTOM_CONFIG_FILENAME ]]; then
  echo -e "${RED}No $CUSTOM_CONFIG_FILENAME. Run miner restart to write it.${NOCOLOR}"
  exit 1
fi
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
log=$CUSTOM_LOG_BASENAME.log

ARGS=$(< "$CUSTOM_CONFIG_FILENAME")
# A word of Extra config in the form PEARL_NAME=value is a setting for the
# miner's cores, not a CLI flag: it is set in the CLI's environment and left
# off its arguments. PEARL_SYCL_FOLD=xmx8r picks an Intel card's fold, for
# example (earn/native/sycl/README.md, "Switches"). HiveOS has no field for
# environment variables, so this is the way to set them from a flight sheet.
envs=()
args=()
for word in $ARGS; do
  if [[ $word =~ ^PEARL_[A-Z0-9_]+= ]]; then envs+=("$word"); else args+=("$word"); fi
done
# LLMJOB_HIVEOS=1 tells the CLI it runs here: it updates this whole folder
# itself and exits, so the loop starts the new version, and it posts problems
# to the HiveOS dashboard.
#
# `miner stop` sends Ctrl+C, which reaches everything in this pipeline. Plain
# tee dies at once, so the CLI's shutdown lines never reach the log. tee -i
# ignores it and keeps writing until the CLI exits. -a appends, as HiveOS's own
# miners do: a restart within 30 s skips log rotation, and that crashed run's
# log is the one worth keeping.
#
# UV_THREADPOOL_SIZE: a Quantus scan holds one of libuv's pool threads a card,
# and the default 4 left the rest of a big rig waiting. The CLI sets it too,
# but set here it is in place before the process starts (src/shared/threadPool.js).
env LLMJOB_HIVEOS=1 UV_THREADPOOL_SIZE=${UV_THREADPOOL_SIZE:-32} "${envs[@]}" ./llmjob-earn-cli-linux "${args[@]}" 2>&1 | tee -i -a "$log"
code=${PIPESTATUS[0]}

# A version an update swapped in is on trial (.update-trial) until it hashes,
# and the version before it waits in llmjob-earn.prev. If it ends with an error
# before then, put the old version back, and have it skip this one for a day.
# The loop then starts the old version's h-run.sh.
dir=$(pwd -P)
if [[ $code -ne 0 && -f .update-trial && -d $dir.prev ]]; then
  from=$(sed -n 's/^UPDATE_FROM=//p' .update-trial)
  to=$(sed -n 's/^UPDATE_TO=//p' .update-trial)
  # The argument line, when it lives in this folder: HiveOS may have rewritten
  # it since the update.
  if [[ $(realpath -m "$(dirname "$CUSTOM_CONFIG_FILENAME")") == "$dir" ]]; then
    cp -f "$CUSTOM_CONFIG_FILENAME" "$dir.prev/"
    # A version from before the Pool URL was read stops on --hive-pool-url as
    # an unknown option, so it gets the line without it.
    grep -qs -- '--hive-pool-url' "$dir.prev/h-config.sh" ||
      sed -i 's/ --hive-pool-url=[^ ]*//' "$dir.prev/$(basename "$CUSTOM_CONFIG_FILENAME")"
    # One from before PEARL_ words were set in the environment would stop on
    # them as unknown options, so it gets the line without them.
    grep -qs -- 'PEARL_\[A-Z0-9_\]' "$dir.prev/h-run.sh" ||
      sed -i 's/ PEARL_[A-Z0-9_]*=[^ ]*//g' "$dir.prev/$(basename "$CUSTOM_CONFIG_FILENAME")"
  fi
  rm -rf "$dir.failed"
  if mv "$dir" "$dir.failed"; then
    if mv "$dir.prev" "$dir"; then
      rm -rf "$dir.failed"
      printf 'SKIP_VERSION=%s\nSKIP_UNTIL=%s\n' "$to" "$(( $(date +%s) + 86400 ))" > "$dir/.update-skip"
      text="LLMJob Earn v$to stopped with an error (exit code $code), so this rig went back to v$from. It tries v$to again in a day."
      echo "$text" | tee -a "$log"
      command -v message >/dev/null && message warning "$text" >/dev/null 2>&1
    else
      # Never leave HiveOS without a miner folder.
      mv "$dir.failed" "$dir"
    fi
  fi
fi
exit "$code"
