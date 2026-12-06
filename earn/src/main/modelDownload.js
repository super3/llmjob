'use strict';

// Model downloads that resume, and that several Earn instances on one machine
// can share (#336). io.downloadFile stays as it is for everything else.
//
// - The bytes go to `<dest>.part`, renamed to `dest` only when complete, so no
//   instance ever loads a half-written model.
// - The .part is kept when a download fails or the process dies, and the next
//   attempt asks for the rest with an HTTP Range request. A server that ignores
//   Range (200), resumes from the wrong place, or answers 416 gets a fresh
//   download instead. The finished file must be the size the server gave
//   before it is renamed into place.
// - `<dest>.lock` lets one instance download a file at a time. The others wait
//   and then use the finished file. The holder touches the lock every 30 s, so
//   a lock left by a dead process is taken over: at once when its process is
//   gone from this machine, or after 2 minutes without a touch otherwise (a
//   holder in another container, or a reused pid).

const fs = require('fs');
const os = require('os');
const http = require('http');
const https = require('https');
const io = require('./io');

const DEFAULTS = {
  attempts: 4,
  retryMs: 2000,
  pollMs: 5000,
  touchMs: 30000,
  staleMs: 120000,
  stallMs: 60000,
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function fileSize(file) {
  try { return fs.statSync(file).size; } catch (e) { return 0; }
}

function removeFile(file) {
  try { fs.unlinkSync(file); } catch (e) { /* already gone */ }
}

function lockOwner() {
  return JSON.stringify({ pid: process.pid, host: os.hostname() });
}

// A lock whose holder stopped touching it, or whose process no longer runs on
// this machine. A lock that vanished meanwhile is not stale: the next try
// simply takes it.
function lockIsStale(lock, staleMs) {
  let mtimeMs, owner;
  try {
    mtimeMs = fs.statSync(lock).mtimeMs;
    owner = JSON.parse(fs.readFileSync(lock, 'utf8'));
  } catch (e) {
    // Gone, or caught between its creation and its first write: the latter
    // still has a fresh mtime.
    return mtimeMs != null && Date.now() - mtimeMs > staleMs;
  }
  if (Date.now() - mtimeMs > staleMs) return true;
  return !!owner && owner.host === os.hostname() && Number(owner.pid) > 0 && !io.processRuns(Number(owner.pid));
}

// True when this call now holds the lock. A stale lock is moved aside and
// deleted, and the next poll takes the lock.
function takeLock(lock, staleMs) {
  try {
    fs.writeFileSync(lock, lockOwner(), { flag: 'wx' });
    return true;
  } catch (e) {
    if (e.code !== 'EEXIST') throw e;
  }
  if (lockIsStale(lock, staleMs)) {
    // A rename only one instance can win, so two waiters never both delete it.
    const aside = lock + '.' + process.pid + '.stale';
    try {
      fs.renameSync(lock, aside);
      fs.unlinkSync(aside);
    } catch (e) { /* another instance cleared it first */ }
  }
  return false;
}

// Deleted only while it is still ours: a lock taken over as stale is now
// another instance's.
function releaseLock(lock) {
  try {
    if (fs.readFileSync(lock, 'utf8') === lockOwner()) fs.unlinkSync(lock);
  } catch (e) { /* already gone */ }
}

// A certificate chain we could not verify gets one more try with more trust
// anchors, still fully verified (see io.trustRecoveryCa).
async function withTrustRecovery(run) {
  try {
    return await run(null);
  } catch (err) {
    if (!io.isTlsTrustError(err)) throw err;
    const ca = await io.trustRecoveryCa(err.url);
    if (!ca) throw err;
    return run(ca);
  }
}

// Download `url` to `dest` unless it is already there, or another instance
// puts it there while this one waits. Resolves to `dest`. `opts` overrides the
// timings in DEFAULTS (the tests shorten them).
async function downloadModelFile(url, dest, onProgress, opts = {}) {
  const o = Object.assign({}, DEFAULTS, opts);
  const lock = dest + '.lock';
  for (;;) {
    if (fs.existsSync(dest)) return dest;
    if (takeLock(lock, o.staleMs)) break;
    await sleep(o.pollMs);
  }
  const touch = setInterval(() => {
    const now = new Date();
    try { fs.utimesSync(lock, now, now); } catch (e) { /* taken over; nothing to keep fresh */ }
  }, o.touchMs);
  touch.unref();
  try {
    // Finished by the instance that held the lock just before us.
    if (fs.existsSync(dest)) return dest;
    // Scratch files of the old per-process naming that a killed run left.
    io.removeStaleParts(dest);
    return await withTrustRecovery((ca) => attempt(url, dest, dest + '.part', onProgress, 0, 1, ca, o));
  } finally {
    clearInterval(touch);
    releaseLock(lock);
  }
}

// One request, re-entered for a redirect and, after a backoff, for a retry,
// up to `o.attempts`. A final failure keeps the .part for the next start.
function attempt(url, dest, part, onProgress, redirects, n, ca, o) {
  return new Promise((resolve, reject) => {
    if (redirects > 5) return reject(new Error('too many redirects'));

    // One outcome per attempt: two retry chains would write the same .part at
    // once. Nothing in the flow below should reach here twice (errors after the
    // response starts all go through `fail`, which retries once on close), so
    // this guard is a backstop that no test can reach on purpose.
    let settled = false;
    const retryOrFail = (err) => {
      /* istanbul ignore if */
      if (settled) return;
      settled = true;
      err.url = url;
      if (n >= o.attempts || io.isTlsTrustError(err)) return reject(err);
      const timer = setTimeout(() => {
        attempt(url, dest, part, onProgress, redirects, n + 1, ca, o).then(resolve, reject);
      }, o.retryMs * n);
      timer.unref();
    };
    let onError = retryOrFail;

    const offset = fileSize(part);
    const options = { headers: offset > 0 ? { Range: 'bytes=' + offset + '-' } : {} };
    if (ca) options.ca = ca;
    const lib = url.startsWith('https') ? https : http;

    const req = lib.get(url, options, (res) => {
      const code = res.statusCode;
      if (code >= 300 && code < 400 && res.headers.location) {
        res.resume();
        const next = new URL(res.headers.location, url).toString();
        return resolve(attempt(next, dest, part, onProgress, redirects + 1, n, ca, o));
      }
      let start = 0;
      let total;
      if (code === 206) {
        const m = /^bytes (\d+)-\d+\/(\d+)$/.exec(String(res.headers['content-range'] || ''));
        if (!m || Number(m[1]) !== offset) {
          res.resume();
          removeFile(part);
          return retryOrFail(new Error('the server resumed ' + url + ' from the wrong place; starting over'));
        }
        start = offset;
        total = Number(m[2]);
      } else if (code === 200) {
        total = parseInt(res.headers['content-length'] || '0', 10);
      } else {
        res.resume();
        // 416: the .part is no prefix of this file (a bigger part, or a
        // changed file). Start over.
        if (code === 416) removeFile(part);
        return retryOrFail(new Error('HTTP ' + code + ' for ' + url));
      }

      const out = fs.createWriteStream(part, { flags: start > 0 ? 'a' : 'w' });
      // A failure retries only once the file is closed. A write still in
      // flight would land after the next attempt measured the file.
      let failure = null;
      const fail = (err) => {
        failure = failure || err;
        res.destroy();
        out.destroy();
      };
      out.on('close', () => { if (failure) retryOrFail(failure); });
      onError = fail;
      let received = start;
      res.on('data', (c) => {
        received += c.length;
        if (onProgress) onProgress(io.progressPercent(received, total));
      });
      res.on('error', fail);
      // A response cut short ends with 'close' and no 'end'.
      res.on('close', () => { if (!res.complete) fail(new Error('the connection closed before the download ended')); });
      out.on('error', fail);
      res.pipe(out);
      out.on('finish', () => out.close(() => {
        const size = fileSize(part);
        if (total > 0 && size !== total) {
          // Short: resume from here. Long: the file is wrong, start over.
          if (size > total) removeFile(part);
          return retryOrFail(new Error('download incomplete: have ' + size + ' of ' + total + ' bytes'));
        }
        settled = true;
        try {
          fs.renameSync(part, dest);
        } catch (e) {
          return reject(e);
        }
        resolve(dest);
      }));
    });
    req.setTimeout(o.stallMs, () => req.destroy(new Error('download stalled (no data for ' + o.stallMs / 1000 + 's)')));
    req.on('error', (err) => onError(err));
  });
}

module.exports = { downloadModelFile, takeLock, releaseLock, lockIsStale };
