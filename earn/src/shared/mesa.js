'use strict';

// The system Mesa on a Linux AMD rig, and whether it is too old for the LLM.
//
// On Linux an AMD card runs the Vulkan llama-server, and Vulkan there is the
// system's Mesa (RADV), not anything we ship. Its version matters more than
// llama.cpp's: on a Radeon AI PRO R9700 (RDNA 4, Qwen4-35B-A3B) Mesa 25.0.7,
// Debian 13's own, prefilled 1,796 / 1,560 tok/s on 6K / 24K-token prompts;
// Mesa 26.1.6 from trixie-backports did 2,922 / 2,809 on the same llama.cpp
// build, with generation the same (pve1, 10 Dec 2026). Below 25.2 the CLI says
// how to get a newer one. It can't update Mesa itself: that is the system's.

const MIN = [25, 2];

// "25.0.7-2", "1:25.0.7-2+deb13u1", "vulkan-radeon 26.1.6-1" -> "25.0.7"; else null.
function parseMesaVersion(text) {
  const m = String(text == null ? '' : text).match(/(?:^|[\s:])(\d+)\.(\d+)(?:\.(\d+))?/);
  return m ? m[1] + '.' + m[2] + (m[3] != null ? '.' + m[3] : '') : null;
}

// Whether a llama-server device (parseDeviceList's { device, name }) is an AMD card.
function isAmdDevice(d) {
  return /\b(amd|radeon)\b/i.test((d && d.name) || '');
}

// The line to log for this Mesa version, or null when it is new enough or unknown.
function mesaAdvice(version) {
  const v = parseMesaVersion(version);
  if (!v) return null;
  const [major, minor] = v.split('.').map(Number);
  if (major > MIN[0] || (major === MIN[0] && minor >= MIN[1])) return null;
  return 'LLM: this system\'s Mesa (' + v + ') is old for AMD cards; Mesa 26 prefills prompts 35-75% faster. '
    + 'Debian 13: sudo apt install -t trixie-backports mesa-vulkan-drivers. '
    + 'Ubuntu: a newer Mesa from the kisak-mesa PPA. Then restart the miner';
}

module.exports = { parseMesaVersion, isAmdDevice, mesaAdvice, MESA_MIN: MIN };
