'use strict';

const path = require('path');
const { LLM } = require('../shared/config');
const { resolveServerBinary } = require('../shared/llama');
const { needsMmproj } = require('../shared/models');
// Archive detection for downloaded llama-server builds. These lived in
// shared/engine until alpha-miner was removed; they were never engine-specific.
function isArchiveUrl(url) {
  return /\.(zip|tar\.gz|tgz)$/i.test(String(url));
}

// The magic bytes of the archive formats we download. A cached file starting
// with one of these is an un-extracted archive sitting where the binary
// belongs -- install left it there, so it must not be trusted as the binary.
// gzip = 1f 8b, zip = "PK\x03\x04".
function looksLikeArchive(head) {
  const b = Buffer.isBuffer(head) ? head : Buffer.alloc(0);
  if (b.length >= 2 && b[0] === 0x1f && b[1] === 0x8b) return true;
  return b.length >= 4 && b[0] === 0x50 && b[1] === 0x4b && b[2] === 0x03 && b[3] === 0x04;
}

// Where an archive lands before it's extracted. One fixed name for every format:
// extractLlamaZip picks tar-vs-unzip from the file's MAGIC BYTES, not its
// extension, so nothing downstream needs the suffix. It deliberately does not
// start with the binary's own name — the archive must never be mistaken for,
// or overwrite, `llama-server` itself.
const ARCHIVE_TMP = 'llama-download.archive';

// Ensures the llama.cpp `llama-server` binary and the GGUF model are present,
// downloading them on demand. All IO (fs, download, extract, chmod) is injected
// so the orchestration is fully unit-testable. `serverUrl` is the
// platform-specific llama-server download (a zip of releases, or a bare binary);
// the model URL comes from config. `runtime` ({ url, file }) is an archive of
// libraries the server needs beside it, such as the CUDA runtime on Windows. It
// is unpacked first, and `file` is one of its files, to check it is there.
// `serverDir` is where llama-server goes when it is not `dir`, which holds the
// models: a model with its own llama.cpp build (LLM.servers) keeps it in a
// folder of its own, so it never replaces the default build.
class LlmEngineManager {
  constructor({ dir, serverDir, platform, serverUrl, runtime, fs, download, extract, chmod } = {}) {
    this.dir = dir;
    this.serverDir = serverDir || dir;
    this.platform = platform;
    this.serverUrl = serverUrl;
    this.runtime = runtime || null;
    this.fs = fs;
    this.download = download;
    this.extract = extract;
    this.chmod = chmod;
  }

  serverBinaryPath() {
    return path.join(this.serverDir, resolveServerBinary(null, this.platform));
  }

  // Where a model's weights live. Takes the model so a node can hold more than
  // one on disk — the file name is per-model, so a card that graduates to a
  // larger tier does not overwrite the small model it may have to fall back to.
  // Defaults to the fleet default, which is what every existing caller means.
  modelPath(model) {
    return path.join(this.dir, (model || LLM.model).file);
  }

  // Where a vision model's projector lives, or null for a model without one.
  mmprojPath(model) {
    const m = model || LLM.model;
    return needsMmproj(m) ? path.join(this.dir, m.mmproj.file) : null;
  }

  // Installed means "a usable binary is there" — not merely "a file is there".
  // A file whose first bytes are gzip/zip magic is an un-extracted archive left
  // by the install bug that saved the .tar.gz as `llama-server`: it exists, it's
  // executable, and it can never run (ENOEXEC). Treat that as NOT installed so
  // ensureServer re-downloads and extracts properly, the same self-heal spirit
  // as the missing-execute-bit fix below. An unreadable file is treated as
  // installed — the old behaviour — so a permissions quirk can't force an
  // endless re-download.
  isServerInstalled() {
    const dest = this.serverBinaryPath();
    if (!this.fs.existsSync(dest) || !this.isRuntimeInstalled()) return false;
    return !this.isArchiveFile(dest);
  }

  // The runtime's file is there, or there is no runtime to have.
  isRuntimeInstalled() {
    return !this.runtime || this.fs.existsSync(path.join(this.serverDir, this.runtime.file));
  }

  // Read the first bytes of `file` and report whether they're archive magic.
  // False when the file can't be read — see isServerInstalled.
  isArchiveFile(file) {
    try {
      const fd = this.fs.openSync(file, 'r');
      try {
        const head = Buffer.alloc(4);
        const read = this.fs.readSync(fd, head, 0, 4, 0);
        return looksLikeArchive(head.subarray(0, read));
      } finally {
        this.fs.closeSync(fd);
      }
    } catch (e) {
      return false;
    }
  }

  // A split model is installed when every part is there.
  isModelInstalled(model) {
    return this.modelFiles(model).every((f) => this.fs.existsSync(f.dest));
  }

  // The files a model's weights come in: `file`, then the rest of a split
  // GGUF (`parts`), each with its URL and where it goes. llama-server is given
  // the first and finds the others beside it by name.
  modelFiles(model) {
    const m = model || LLM.model;
    const parts = Array.isArray(m.parts) ? m.parts : [];
    return [m, ...parts].map((f) => ({ url: f.url, dest: path.join(this.dir, f.file) }));
  }

  // A vision model is only fully installed when its projector is there too. A
  // model with no projector is trivially satisfied.
  isMmprojInstalled(model) {
    const p = this.mmprojPath(model);
    return p ? this.fs.existsSync(p) : true;
  }

  // Resolve to the server binary path, downloading + installing it if missing.
  async ensureServer(onProgress) {
    const dest = this.serverBinaryPath();
    if (this.isServerInstalled()) {
      // A cached llama-server can be present but lack the execute bit: the
      // download writes it 0o644 and only chmods afterwards, so an interrupted
      // first install (crash/kill/reboot between the rename and the chmod) —
      // or a binary put there by any other path — leaves a non-executable file
      // that spawns with EACCES forever, since this early return used to skip
      // the chmod below. Re-assert +x here so a stuck node self-heals on the
      // next start. Best effort: a chmod failure (read-only dir, foreign owner)
      // must not turn a node whose binary is already executable into a crash.
      this.ensureExecutable(dest);
      return dest;
    }

    this.fs.mkdirSync(this.serverDir, { recursive: true });
    // The runtime before the server, so a server on disk means both are there.
    if (!this.isRuntimeInstalled()) {
      const archivePath = path.join(this.serverDir, ARCHIVE_TMP);
      await this.download(this.runtime.url, archivePath, onProgress);
      await this.extract(archivePath, path.join(this.serverDir, this.runtime.file));
      this.fs.unlinkSync(archivePath);
    }
    if (isArchiveUrl(this.serverUrl)) {
      const archivePath = path.join(this.serverDir, ARCHIVE_TMP);
      await this.download(this.serverUrl, archivePath, onProgress);
      await this.extract(archivePath, dest);
      this.fs.unlinkSync(archivePath);
    } else {
      await this.download(this.serverUrl, dest, onProgress);
    }

    if (this.platform !== 'win32') this.chmod(dest, 0o755);
    return dest;
  }

  // Grant the llama-server its execute bit (non-Windows only). Best effort by
  // design: this runs on the already-installed path where the file may sit on a
  // read-only mount or be owned by another user, and a throw there would break
  // a node whose binary is already executable. The fresh-download path keeps its
  // own strict chmod so a genuine install failure still surfaces.
  ensureExecutable(dest) {
    if (this.platform === 'win32') return;
    try {
      this.chmod(dest, 0o755);
    } catch (e) {
      /* best effort — spawn will report EACCES if it truly isn't executable */
    }
  }

  // Resolve to the GGUF model path, downloading it (a plain file) if missing.
  // A split model's parts are each downloaded if missing, and the path is the
  // first part's.
  async ensureModel(onProgress, model) {
    const m = model || LLM.model;
    const dest = this.modelPath(m);
    if (this.isModelInstalled(m)) return dest;
    this.fs.mkdirSync(this.dir, { recursive: true });
    for (const f of this.modelFiles(m)) {
      if (!this.fs.existsSync(f.dest)) await this.download(f.url, f.dest, onProgress);
    }
    return dest;
  }

  // Resolve to the vision projector, downloading it if missing. Returns null for
  // a model that has none — the caller passes that straight to buildServerArgs,
  // which omits --mmproj rather than passing an empty one.
  //
  // Deliberately a separate step from ensureModel: the projector is a second
  // file an order of magnitude smaller than the weights, and a model whose
  // weights are already on disk from an earlier release must still be able to
  // pick one up without re-downloading 17 GB.
  async ensureMmproj(onProgress, model) {
    const m = model || LLM.model;
    if (!needsMmproj(m)) return null;
    const dest = this.mmprojPath(m);
    if (this.isMmprojInstalled(m)) return dest;
    this.fs.mkdirSync(this.dir, { recursive: true });
    await this.download(m.mmproj.url, dest, onProgress);
    return dest;
  }
}

module.exports = { LlmEngineManager, isArchiveUrl, looksLikeArchive };
