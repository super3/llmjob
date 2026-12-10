'use strict';

// Resumable, locked model downloads (#336), against a real local HTTP server
// and real files in a temp folder.

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const md = require('../src/main/modelDownload');

const BODY = Buffer.from('0123456789abcdefghijklmnopqrstuvwxyz');
const FAST = { attempts: 3, retryMs: 5, pollMs: 10, touchMs: 10, staleMs: 60000, stallMs: 200 };

let server, base, tmp, handler, requests;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    requests.push({ url: req.url, range: req.headers.range });
    handler(req, res, requests.length);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  base = 'http://127.0.0.1:' + server.address().port;
});

afterAll(() => new Promise((r) => server.close(r)));

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'md-'));
  requests = [];
  handler = serveRanges;
});

afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(tmp, { recursive: true, force: true });
});

// A server that honours Range like Hugging Face's CDN.
function serveRanges(req, res) {
  const m = /^bytes=(\d+)-$/.exec(req.headers.range || '');
  if (!m) {
    res.writeHead(200, { 'Content-Length': BODY.length });
    return res.end(BODY);
  }
  const start = Number(m[1]);
  if (start >= BODY.length) {
    res.writeHead(416, { 'Content-Range': 'bytes */' + BODY.length });
    return res.end();
  }
  res.writeHead(206, { 'Content-Range': 'bytes ' + start + '-' + (BODY.length - 1) + '/' + BODY.length, 'Content-Length': BODY.length - start });
  res.end(BODY.subarray(start));
}

const dest = () => path.join(tmp, 'm.gguf');
const read = (f) => fs.readFileSync(f);

describe('downloadModelFile', () => {
  test('downloads to a .part, renames it into place, and leaves no lock', async () => {
    const pct = [];
    await expect(md.downloadModelFile(base + '/m', dest(), (p) => pct.push(p), FAST)).resolves.toBe(dest());
    expect(read(dest())).toEqual(BODY);
    expect(fs.readdirSync(tmp)).toEqual(['m.gguf']);
    expect(pct[pct.length - 1]).toBe(100);
    expect(requests[0].range).toBeUndefined();
  });

  test('a file already there is not fetched', async () => {
    fs.writeFileSync(dest(), 'x');
    await md.downloadModelFile(base + '/m', dest());
    expect(requests).toHaveLength(0);
  });

  test('resumes from the .part a stopped run left', async () => {
    fs.writeFileSync(dest() + '.part', BODY.subarray(0, 10));
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(requests[0].range).toBe('bytes=10-');
    expect(read(dest())).toEqual(BODY);
  });

  test('starts over when the server ignores Range', async () => {
    fs.writeFileSync(dest() + '.part', 'garbage');
    handler = (req, res) => { res.writeHead(200, { 'Content-Length': BODY.length }); res.end(BODY); };
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(read(dest())).toEqual(BODY);
  });

  test('starts over when the server resumes from the wrong place, or gives no range', async () => {
    fs.writeFileSync(dest() + '.part', BODY.subarray(0, 10));
    handler = (req, res, n) => {
      if (n === 1) { res.writeHead(206, { 'Content-Range': 'bytes 5-35/36' }); return res.end(BODY.subarray(5)); }
      if (n === 2) { res.writeHead(206); return res.end('x'); }
      serveRanges(req, res);
    };
    await md.downloadModelFile(base + '/m', dest(), null, Object.assign({}, FAST, { attempts: 3 }));
    expect(requests.map((r) => r.range)).toEqual(['bytes=10-', undefined, undefined]);
    expect(read(dest())).toEqual(BODY);
  });

  test('a 416 drops the .part and starts over', async () => {
    fs.writeFileSync(dest() + '.part', Buffer.concat([BODY, Buffer.from('extra')]));
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(requests.map((r) => r.range)).toEqual(['bytes=41-', undefined]);
    expect(read(dest())).toEqual(BODY);
  });

  test('a connection cut mid-file resumes where it stopped', async () => {
    handler = (req, res, n) => {
      if (n === 1) {
        res.writeHead(200, { 'Content-Length': BODY.length });
        res.write(BODY.subarray(0, 12));
        return setTimeout(() => res.socket.destroy(), 50);
      }
      serveRanges(req, res);
    };
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(requests[1].range).toBe('bytes=12-');
    expect(read(dest())).toEqual(BODY);
  });

  test('a final failure keeps the .part, and the next start resumes it', async () => {
    handler = (req, res, n) => {
      if (n === 1) {
        res.writeHead(200, { 'Content-Length': BODY.length });
        res.write(BODY.subarray(0, 12));
        return setTimeout(() => res.socket.destroy(), 50);
      }
      res.writeHead(503); res.end();
    };
    await expect(md.downloadModelFile(base + '/m', dest(), null, FAST)).rejects.toThrow('HTTP 503');
    expect(read(dest() + '.part')).toEqual(BODY.subarray(0, 12));
    expect(fs.existsSync(dest() + '.lock')).toBe(false);
    handler = serveRanges;
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(read(dest())).toEqual(BODY);
  });

  test('a short file resumes; one longer than the server says starts over', async () => {
    fs.writeFileSync(dest() + '.part', BODY.subarray(0, 5));
    handler = (req, res, n) => {
      if (n === 1) { res.writeHead(206, { 'Content-Range': 'bytes 5-9/36', 'Content-Length': 5 }); return res.end(BODY.subarray(5, 10)); }
      if (n === 2) { res.writeHead(206, { 'Content-Range': 'bytes 10-14/12', 'Content-Length': 5 }); return res.end(BODY.subarray(10, 15)); }
      serveRanges(req, res);
    };
    await md.downloadModelFile(base + '/m', dest(), null, Object.assign({}, FAST, { attempts: 3 }));
    expect(requests.map((r) => r.range)).toEqual(['bytes=5-', 'bytes=10-', undefined]);
    expect(read(dest())).toEqual(BODY);
  });

  test('a response with no length is taken as it comes', async () => {
    handler = (req, res) => { res.writeHead(200); res.write(BODY.subarray(0, 4)); res.end(BODY.subarray(4)); };
    const pct = [];
    await md.downloadModelFile(base + '/m', dest(), (p) => pct.push(p), FAST);
    expect(read(dest())).toEqual(BODY);
    expect(pct.every((p) => p === null)).toBe(true);
  });

  test('follows redirects, asking each hop for the rest', async () => {
    fs.writeFileSync(dest() + '.part', BODY.subarray(0, 3));
    handler = (req, res) => {
      if (req.url === '/m') { res.writeHead(302, { Location: '/cdn/m' }); return res.end(); }
      serveRanges(req, res);
    };
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(requests).toEqual([{ url: '/m', range: 'bytes=3-' }, { url: '/cdn/m', range: 'bytes=3-' }]);
    expect(read(dest())).toEqual(BODY);
  });

  test('gives up on a redirect loop, and on a redirect with nowhere to go', async () => {
    handler = (req, res) => { res.writeHead(302, { Location: '/again' }); res.end(); };
    await expect(md.downloadModelFile(base + '/m', dest(), null, FAST)).rejects.toThrow('too many redirects');
    handler = (req, res) => { res.writeHead(302); res.end(); };
    await expect(md.downloadModelFile(base + '/m', dest(), null, Object.assign({}, FAST, { attempts: 1 }))).rejects.toThrow('HTTP 302');
  });

  test('a stalled transfer is retried', async () => {
    handler = (req, res, n) => {
      if (n === 1) { res.writeHead(200, { 'Content-Length': BODY.length }); return res.write(BODY.subarray(0, 2)); }
      serveRanges(req, res);
    };
    await md.downloadModelFile(base + '/m', dest(), null, Object.assign({}, FAST, { stallMs: 100 }));
    expect(requests[1].range).toBe('bytes=2-');
    expect(read(dest())).toEqual(BODY);
  });

  test('a failed rename is reported', async () => {
    jest.spyOn(fs, 'renameSync').mockImplementation(() => { throw new Error('EPERM'); });
    await expect(md.downloadModelFile(base + '/m', dest(), null, FAST)).rejects.toThrow('EPERM');
  });

  test('a folder it cannot write fails at once', async () => {
    await expect(md.downloadModelFile(base + '/m', path.join(tmp, 'no', 'm.gguf'), null, FAST)).rejects.toThrow(/ENOENT/);
  });

  test('a file another instance finished while we took the lock is used', async () => {
    const real = fs.existsSync;
    let calls = 0;
    jest.spyOn(fs, 'existsSync').mockImplementation((p) => (p === dest() ? ++calls > 1 : real(p)));
    await expect(md.downloadModelFile(base + '/m', dest(), null, FAST)).resolves.toBe(dest());
    expect(requests).toHaveLength(0);
  });

  test('keeps its lock fresh while it downloads, and leaves a lock taken over alone', async () => {
    handler = (req, res) => {
      res.writeHead(200, { 'Content-Length': BODY.length });
      res.write(BODY.subarray(0, 4));
      setTimeout(() => res.end(BODY.subarray(4)), 200);
    };
    const lock = dest() + '.lock';
    const old = new Date(Date.now() - 3600e3);
    const run = md.downloadModelFile(base + '/m', dest(), null, Object.assign({}, FAST, { stallMs: 2000 }));
    await new Promise((r) => setTimeout(r, 40));
    fs.utimesSync(lock, old, old);
    await new Promise((r) => setTimeout(r, 30));
    expect(fs.statSync(lock).mtimeMs).toBeGreaterThan(old.getTime() + 1000);
    fs.unlinkSync(lock);
    await run;
    expect(read(dest())).toEqual(BODY);
  });
});

describe('the lock', () => {
  const lock = () => path.join(tmp, 'm.gguf.lock');
  const me = () => JSON.stringify({ pid: process.pid, host: os.hostname() });

  test('a second instance waits for the first, then uses its file', async () => {
    fs.writeFileSync(lock(), me());
    const run = md.downloadModelFile(base + '/m', dest(), null, FAST);
    await new Promise((r) => setTimeout(r, 40));
    fs.writeFileSync(dest(), BODY);
    fs.unlinkSync(lock());
    await expect(run).resolves.toBe(dest());
    expect(requests).toHaveLength(0);
  });

  test('a lock from a process gone from this machine is taken over', async () => {
    fs.writeFileSync(lock(), JSON.stringify({ pid: 2147483646, host: os.hostname() }));
    await md.downloadModelFile(base + '/m', dest(), null, FAST);
    expect(read(dest())).toEqual(BODY);
  });

  test('what counts as stale', () => {
    expect(md.lockIsStale(lock(), 1000)).toBe(false);                 // no lock
    const write = (text, ageMs) => {
      fs.writeFileSync(lock(), text);
      const t = new Date(Date.now() - ageMs);
      fs.utimesSync(lock(), t, t);
    };
    write('', 0);
    expect(md.lockIsStale(lock(), 1000)).toBe(false);                 // being written
    write('', 5000);
    expect(md.lockIsStale(lock(), 1000)).toBe(true);                  // never written
    write('null', 0);
    expect(md.lockIsStale(lock(), 1000)).toBe(false);
    write(JSON.stringify({ pid: 2147483646, host: 'other-box' }), 0);
    expect(md.lockIsStale(lock(), 1000)).toBe(false);                 // can't check another box
    write(JSON.stringify({ pid: 2147483646, host: 'other-box' }), 5000);
    expect(md.lockIsStale(lock(), 1000)).toBe(true);                  // not touched
    write(JSON.stringify({ pid: 0, host: os.hostname() }), 0);
    expect(md.lockIsStale(lock(), 1000)).toBe(false);
    write(me(), 0);
    expect(md.lockIsStale(lock(), 1000)).toBe(false);                 // we run
  });

  test('two waiters clearing one stale lock: the loser leaves it be', () => {
    fs.writeFileSync(lock(), JSON.stringify({ pid: 2147483646, host: os.hostname() }));
    jest.spyOn(fs, 'renameSync').mockImplementationOnce(() => { throw new Error('ENOENT'); });
    expect(md.takeLock(lock(), 1000)).toBe(false);
    expect(fs.existsSync(lock())).toBe(true);
    expect(md.takeLock(lock(), 1000)).toBe(false);                    // cleared now
    expect(md.takeLock(lock(), 1000)).toBe(true);
  });

  test('release deletes only our own lock', () => {
    md.releaseLock(lock());                                           // nothing there
    fs.writeFileSync(lock(), 'someone else');
    md.releaseLock(lock());
    expect(fs.existsSync(lock())).toBe(true);
  });
});

describe('certificate trouble', () => {
  function load(caResult) {
    let mod, io, httpsMock;
    jest.isolateModules(() => {
      jest.doMock('https', () => ({ get: jest.fn() }));
      httpsMock = require('https');
      io = require('../src/main/io');
      jest.spyOn(io, 'trustRecoveryCa').mockResolvedValue(caResult);
      mod = require('../src/main/modelDownload');
    });
    const { EventEmitter } = require('events');
    httpsMock.get.mockImplementation((url, opts, cb) => {
      const req = new EventEmitter();
      req.setTimeout = jest.fn();
      if (!opts.ca) {
        setImmediate(() => req.emit('error', Object.assign(new Error('unable to verify the first certificate'), { code: 'UNABLE_TO_VERIFY_LEAF_SIGNATURE' })));
      } else {
        // Trusted now: send it on to the local server.
        setImmediate(() => cb({ statusCode: 302, headers: { location: base + '/m' }, resume: () => {} }));
      }
      return req;
    });
    return { mod, io, httpsMock };
  }

  afterEach(() => jest.dontMock('https'));

  test('retries once with more trust anchors', async () => {
    const { mod, io, httpsMock } = load(['CA']);
    await expect(mod.downloadModelFile('https://hf/m', dest(), null, FAST)).resolves.toBe(dest());
    expect(io.trustRecoveryCa).toHaveBeenCalledWith('https://hf/m');
    expect(httpsMock.get.mock.calls[1][1].ca).toEqual(['CA']);
    expect(read(dest())).toEqual(BODY);
  });

  test('with nothing to add, the error stands', async () => {
    const { mod } = load(null);
    await expect(mod.downloadModelFile('https://hf/m', dest(), null, FAST)).rejects.toThrow('unable to verify');
  });

  test('other errors are not retried with more anchors', async () => {
    const { mod, io, httpsMock } = load(['CA']);
    httpsMock.get.mockImplementation(() => {
      const { EventEmitter } = require('events');
      const req = new EventEmitter();
      req.setTimeout = jest.fn();
      setImmediate(() => req.emit('error', new Error('ECONNREFUSED')));
      return req;
    });
    await expect(mod.downloadModelFile('https://hf/m', dest(), null, Object.assign({}, FAST, { attempts: 1 }))).rejects.toThrow('ECONNREFUSED');
    expect(io.trustRecoveryCa).not.toHaveBeenCalled();
  });
});
