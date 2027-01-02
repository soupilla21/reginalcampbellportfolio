/* A small drum machine. Every sound is synthesised here, so there is no sample or song to license. */
window.Groove = (() => {
  const sets = {
    house: { bpm: 122, swing: 0, root: 43.65,
      kick: [0, 4, 8, 12], clap: [4, 12], hat: [2, 6, 10, 14], bass: [2, 3, 6, 10, 11, 14], keys: [3, 6, 11] , notes: [0, 0, 3, 0, 5, 7], chord: [12, 15, 19, 22] },
    hiphop: { bpm: 90, swing: 0.12, root: 41.2,
      kick: [0, 7, 10], clap: [4, 12], hat: [0, 2, 4, 6, 8, 10, 12, 14, 15], bass: [0, 7, 10], keys: [0, 6], notes: [0, 0, 5], chord: [12, 15, 19, 26] },
    steppers: { bpm: 96, swing: 0.3, root: 49,
      kick: [0, 6, 8], clap: [4, 12], hat: [0, 3, 4, 7, 8, 11, 12, 15], bass: [0, 3, 8, 11, 14], keys: [2, 10], notes: [0, 7, 5, 7, 10], chord: [12, 16, 19, 23] },
  };
  const rows = ['kick', 'clap', 'hat', 'bass', 'keys'];
  let ctx, out, noise, timer, step = 0, next = 0, name = 'house', grid, playing = false, onStep = () => {};
  const load = (n) => { name = n; grid = Object.fromEntries(rows.map((r) => [r, Array.from({ length: 16 }, (_, i) => sets[n][r].includes(i))])); };
  load('house');
  const env = (t, peak, len) => { const g = ctx.createGain(); g.gain.setValueAtTime(peak, t); g.gain.exponentialRampToValueAtTime(0.0008, t + len); g.connect(out); return g; };
  const hz = (semi) => sets[name].root * 2 ** (semi / 12);
  const hiss = (t, type, freq, peak, len) => { const s = ctx.createBufferSource(), f = ctx.createBiquadFilter(); s.buffer = noise; f.type = type; f.frequency.value = freq; s.connect(f).connect(env(t, peak, len)); s.start(t); s.stop(t + len); };
  const play = {
    kick(t) { const o = ctx.createOscillator(); o.frequency.setValueAtTime(150, t); o.frequency.exponentialRampToValueAtTime(46, t + 0.11); o.connect(env(t, 0.9, 0.34)); o.start(t); o.stop(t + 0.36); },
    clap(t) { [0, 0.012, 0.024].forEach((d) => hiss(t + d, 'bandpass', 1500, 0.4, 0.16)); },
    hat(t) { hiss(t, 'highpass', 8200, 0.16, name === 'house' ? 0.12 : 0.05); },
    bass(t, i) { const o = ctx.createOscillator(), f = ctx.createBiquadFilter(), n = sets[name].notes; o.type = 'sawtooth'; o.frequency.value = hz(n[sets[name].bass.indexOf(i)] ?? 0) * 1; f.type = 'lowpass'; f.frequency.setValueAtTime(620, t); f.frequency.exponentialRampToValueAtTime(130, t + 0.2); o.connect(f).connect(env(t, 0.5, 0.26)); o.start(t); o.stop(t + 0.28); },
    keys(t) { sets[name].chord.forEach((c) => { const o = ctx.createOscillator(); o.type = 'triangle'; o.frequency.value = hz(c + 12); o.connect(env(t, 0.075, name === 'house' ? 0.35 : 0.9)); o.start(t); o.stop(t + 0.95); }); },
  };
  const tick = () => {
    while (next < ctx.currentTime + 0.12) {
      const i = step, at = next, len = 60 / sets[name].bpm / 4, late = i % 2 ? sets[name].swing * len : 0;
      rows.forEach((r) => grid[r][i] && play[r](at + late, i));
      setTimeout(() => playing && onStep(i), Math.max(0, (at - ctx.currentTime) * 1000));
      next += len; step = (step + 1) % 16;
    }
  };
  const start = async () => {
    if (playing) return;
    if (!ctx) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      out = ctx.createDynamicsCompressor(); const v = ctx.createGain(); v.gain.value = 0.55; out.connect(v).connect(ctx.destination);
      noise = ctx.createBuffer(1, ctx.sampleRate * 0.4, ctx.sampleRate); const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    await ctx.resume(); playing = true; step = 0; next = ctx.currentTime + 0.06; timer = setInterval(tick, 30);
  };
  const stop = () => { playing = false; clearInterval(timer); onStep(-1); };
  document.addEventListener('visibilitychange', () => { if (document.hidden && playing) { stop(); document.dispatchEvent(new Event('groove-stop')); } });
  return { sets, rows, load, start, stop, get grid() { return grid; }, get name() { return name; }, get playing() { return playing; }, set onStep(f) { onStep = f; } };
})();
