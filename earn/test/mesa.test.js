'use strict';

const { parseMesaVersion, isAmdDevice, mesaAdvice, MESA_MIN } = require('../src/shared/mesa');

describe('parseMesaVersion', () => {
  test('reads what each package manager prints', () => {
    expect(parseMesaVersion('25.0.7-2')).toBe('25.0.7');
    expect(parseMesaVersion('1:25.0.7-2+deb13u1')).toBe('25.0.7');
    expect(parseMesaVersion('26.1.6')).toBe('26.1.6');
    expect(parseMesaVersion('vulkan-radeon 26.1.6-1')).toBe('26.1.6');
    expect(parseMesaVersion('25.2')).toBe('25.2');
  });
  test('null when there is no version', () => {
    expect(parseMesaVersion('')).toBeNull();
    expect(parseMesaVersion(null)).toBeNull();
    expect(parseMesaVersion(undefined)).toBeNull();
    expect(parseMesaVersion('package mesa-vulkan-drivers is not installed')).toBeNull();
  });
});

describe('isAmdDevice', () => {
  test('AMD and Radeon cards, as llama-server lists them', () => {
    expect(isAmdDevice({ device: 'Vulkan0', name: 'AMD Radeon AI PRO R9700 (RADV GFX1201)' })).toBe(true);
    expect(isAmdDevice({ device: 'Vulkan0', name: 'Radeon RX 7900 XTX' })).toBe(true);
    expect(isAmdDevice({ device: 'Vulkan0', name: 'NVIDIA GeForce RTX 4090' })).toBe(false);
    expect(isAmdDevice({ device: 'Vulkan0' })).toBe(false);
    expect(isAmdDevice(null)).toBe(false);
  });
});

describe('mesaAdvice', () => {
  test('below 25.2 it says how to get a newer Mesa', () => {
    expect(MESA_MIN).toEqual([25, 2]);
    const line = mesaAdvice('25.0.7-2');
    expect(line).toBe('LLM: this system\'s Mesa (25.0.7) is old for AMD cards; Mesa 26 prefills prompts 35-75% faster. '
      + 'Debian 13: sudo apt install -t trixie-backports mesa-vulkan-drivers. '
      + 'Ubuntu: a newer Mesa from the kisak-mesa PPA. Then restart the miner');
    expect(mesaAdvice('24.3.4')).toContain('Mesa (24.3.4)');
    expect(mesaAdvice('25.1')).toContain('Mesa (25.1)');
  });
  test('nothing from 25.2 on, or when the version is unknown', () => {
    expect(mesaAdvice('25.2.0')).toBeNull();
    expect(mesaAdvice('25.3.1')).toBeNull();
    expect(mesaAdvice('26.1.6')).toBeNull();
    expect(mesaAdvice(null)).toBeNull();
  });
});
