'use strict';

// Where LLM models live on disk (#336). Each Earn instance keeps its models in
// its own usual folder: the desktop app in userData/llm, the CLI in
// <home>/.local/share/llmjob-earn/llm. Before downloading a model, an instance
// looks for the same file in the other folders below, and links a copy it finds
// into its own folder (llmEngineManager), so a machine keeps one copy.
//
// The CLI's folder is under the user's home from the system's user database,
// not $HOME. A rig that runs one CLI per GPU gives each its own HOME
// (/home/worker and /home/worker/.miner-a2000), and both should use
// /home/worker/.local/share/llmjob-earn/llm. llama-server stays under $HOME:
// only models move. LLMJOB_MODEL_DIR, or the CLI's --model-dir, picks another
// folder, for instances that run as different users.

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

// The CLI's model folder.
function cliModelDir({ osMod = os } = {}) {
  return path.join(realHome(osMod), '.local', 'share', APP, 'llm');
}

// An instance's own model folder: --model-dir, else LLMJOB_MODEL_DIR, else
// `fallback` (the shell's usual folder).
function ownModelDir(fallback, { override, env = process.env } = {}) {
  return String(override || env.LLMJOB_MODEL_DIR || fallback);
}

// The folders other instances keep models in: the CLI's (under $HOME and under
// the real home, which is another instance's on a rig like the one above) and
// the desktop app's Electron userData folder.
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

// Every folder to look in, the instance's own first. LLMJOB_MODEL_DIR is
// looked in too when it isn't the own folder.
function modelDirs(ownDir, opts = {}) {
  const env = opts.env || process.env;
  const all = [ownDir, ...legacyModelDirs(opts), env.LLMJOB_MODEL_DIR];
  return all.filter((d, i) => d && all.indexOf(d) === i);
}

module.exports = { realHome, cliModelDir, ownModelDir, legacyModelDirs, modelDirs };
