'use strict';

// Where LLM models live on disk (#336). One copy per machine, shared by every
// Earn instance on it, instead of one per instance.
//
// The shared folder is <home>/.local/share/llmjob-earn/models, where <home> is
// the user's home from the system's user database, not $HOME. A rig that runs
// one CLI per GPU gives each its own HOME (/home/worker and
// /home/worker/.miner-a2000), so a folder under $HOME would still be one per
// instance. LLMJOB_MODEL_DIR, or the CLI's --model-dir, picks another folder,
// for instances that run as different users.
//
// Models from before this change stay where they are. Each instance also looks
// in the old per-instance folders, so a model already there is used and never
// downloaded again (llmEngineManager links it into the shared folder too).

const os = require('os');
const path = require('path');

const APP = 'llmjob-earn';

// The home folder from the user database. os.homedir() reads $HOME first;
// os.userInfo() does not. It can throw (a uid with no passwd entry, in some
// containers), and then $HOME is all there is.
function realHome(osMod) {
  try {
    return osMod.userInfo().homedir || osMod.homedir();
  } catch (e) {
    return osMod.homedir();
  }
}

function sharedModelDir({ override, env = process.env, osMod = os } = {}) {
  const chosen = override || env.LLMJOB_MODEL_DIR;
  if (chosen) return String(chosen);
  return path.join(realHome(osMod), '.local', 'share', APP, 'models');
}

// The folders models were kept in before: the CLI's (under $HOME and under the
// real home, which is another instance's on a rig like the one above) and the
// desktop app's Electron userData folder.
function legacyModelDirs({ env = process.env, osMod = os, platform = process.platform } = {}) {
  const homes = [osMod.homedir(), realHome(osMod)];
  const dirs = homes.map((h) => path.join(h, '.local', 'share', APP, 'llm'));
  if (platform === 'win32') {
    if (env.APPDATA) dirs.push(path.join(env.APPDATA, APP, 'llm'));
  } else if (platform === 'darwin') {
    dirs.push(path.join(homes[0], 'Library', 'Application Support', APP, 'llm'));
  } else {
    dirs.push(path.join(env.XDG_CONFIG_HOME || path.join(homes[0], '.config'), APP, 'llm'));
  }
  return dirs;
}

// Every folder to look in, shared first. `ownDir` is the caller's own llm
// folder, which also holds llama-server.
function modelDirs(ownDir, opts = {}) {
  const all = [sharedModelDir(opts), ownDir, ...legacyModelDirs(opts)];
  return all.filter((d, i) => d && all.indexOf(d) === i);
}

module.exports = { realHome, sharedModelDir, legacyModelDirs, modelDirs };
