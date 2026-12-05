'use strict';

const { createServeGate } = require('../src/main/autoGate');

describe('createServeGate', () => {
  function mkServe(over = {}) {
    return createServeGate(Object.assign({
      port: 0, upstreamPort: 8080, modelName: 'M', isLlmReady: () => true,
    }, over));
  }

  test('starts SERVING, because the model is already loaded', () => {
    // MINING would be a lie that /health reports until the first request happens
    // to correct it.
    expect(mkServe().gate.state).toBe('SERVING');
  });

  test('never hands the card back, however long it stays quiet', () => {
    // There is no miner to hand it TO, and releasing would report MINING while
    // the model is loaded and answering.
    const g = mkServe().gate;
    let t = 0;
    g.now = () => t;
    g.lastRequestAt = 0;
    t = 86400000;                      // a day of silence
    expect(g.quietFor()).toBe(86400000);
    expect(g.shouldRelease()).toBe(false);
  });

  test('takes a new context size for its passive answers', () => {
    const a = mkServe({ ctxSize: 262144 });
    a.setCtxSize(131072);
    expect(a.server.ctxSize).toBe(131072);
  });

  test('starts and stops its server', async () => {
    const a = mkServe().start();
    await new Promise((r) => a.server.server.once('listening', r));
    expect(a.server.server.listening).toBe(true);
    a.stop();
  });

  test('defaults the log to a no-op', () => {
    expect(() => createServeGate({ port: 0, isLlmReady: () => false })).not.toThrow();
  });

  test('hands a port it cannot bind to onListenError', async () => {
    // The desktop app's network switch shows this on screen, so the error has to
    // reach the caller, not only the log.
    const blocker = require('http').createServer();
    await new Promise((r) => blocker.listen(0, '0.0.0.0', r));
    const onListenError = jest.fn();
    const a = mkServe({ port: blocker.address().port, onListenError }).start();
    await new Promise((r) => { onListenError.mockImplementation(r); });
    expect(onListenError.mock.calls[0][0].code).toBe('EADDRINUSE');
    a.stop();
    await new Promise((r) => blocker.close(r));
  });

  test('constructs with no options at all', () => {
    const a = createServeGate();
    expect(a.gate.state).toBe('SERVING');
    expect(() => a.server.log('anything')).not.toThrow();
  });
});
