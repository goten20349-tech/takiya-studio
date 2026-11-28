// TAKIYAXTOPCHART ACOUSTIC PROCESSOR & DOWNLOADER — Web Studio Version

document.addEventListener("DOMContentLoaded", () => {
  document.body.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    return false;
  });
});

// ==========================================
// 1. CORE DSP ENGINE (Acoustic Room Modeling)
// ==========================================
const DSP = (() => {
  const SOUND = 343;

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let j = 0; j < half; j++) {
          const a = i + j, b = a + half;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }

  function makeIR(sr, P) {
    const rt = 0.12 + P.room * 1.6, d = P.dist;
    const Lx = 3 + P.room * 14, Lz = 2.4 + P.room * 3.6, Ly = Math.max(2.6 + P.room * 9, d + 1.4);
    const V = Lx * Ly * Lz, S = 2 * (Lx * Ly + Lx * Lz + Ly * Lz);
    const alpha = Math.min(0.9, Math.max(0.03, 0.161 * V / (rt * S))), beta = Math.sqrt(1 - alpha);
    const rc = 0.057 * Math.sqrt(V / rt) * 1.41;
    const len = Math.ceil(sr * (rt * 1.25 + 0.05));
    const ir = new AudioBuffer({ length: len, numberOfChannels: 2, sampleRate: sr });
    const s = [Lx / 2, 0.45, 0.95];
    const img = (n, p, D) => (n % 2 === 0) ? n * D + p : (n + 1) * D - p;
    const ORD = 5, eTarget = Math.pow(Math.max(d, 0.2) / rc, 2) * 0.8;
    const kL = -6.9078 / (rt * 1.15), kM = -6.9078 / rt, kH = -6.9078 / (rt * 0.5);
    const aL = Math.exp(-2 * Math.PI * 350 / sr), aH = Math.exp(-2 * Math.PI * 3000 / sr);
    const tm = Math.min(0.08, 2 * Math.cbrt(V) / SOUND);

    for (let c = 0; c < 2; c++) {
      const out = ir.getChannelData(c);
      const m = [Lx / 2 + (c ? 0.07 : -0.07), s[1] + d, s[2] + 0.15];
      const r0 = Math.hypot(m[0] - s[0], m[1] - s[1], m[2] - s[2]);
      for (let i = -ORD; i <= ORD; i++) {
        for (let j = -ORD; j <= ORD; j++) {
          for (let k = -ORD; k <= ORD; k++) {
            const n = Math.abs(i) + Math.abs(j) + Math.abs(k);
            if (!n || n > ORD) continue;
            const r = Math.hypot(img(i, s[0], Lx) - m[0], img(j, s[1], Ly) - m[1], img(k, s[2], Lz) - m[2]);
            const w = Math.max(1, Math.round(sr * 0.00012 * n)), tot = (w + 1) * (w + 1);
            const idx = Math.round((r - r0) / SOUND * sr);
            if (idx < w || idx >= len - w) continue;
            const a = Math.pow(beta, n) * r0 / r;
            for (let q = -w; q <= w; q++) out[idx + q] += a * (w + 1 - Math.abs(q)) / tot;
          }
        }
      }
      let eE = 0;
      for (let i = 0; i < len; i++) eE += out[i] * out[i];
      const tail = new Float32Array(len);
      let l = 0, h = 0, eT = 0;
      for (let i = 0; i < len; i++) {
        const t = i / sr, w = (Math.random() + Math.random() + Math.random() - 1.5) * 1.15;
        l = aL * l + (1 - aL) * w;
        h = aH * h + (1 - aH) * w;
        const fade = t < tm * 0.3 ? 0 : t < tm ? 0.5 - 0.5 * Math.cos(Math.PI * (t - tm * 0.3) / (tm * 0.7)) : 1;
        const v = fade * (l * Math.exp(kL * t) + (h - l) * Math.exp(kM * t) + (w - h) * Math.exp(kH * t) * 0.9);
        tail[i] = v;
        eT += v * v;
      }
      const g = Math.sqrt(Math.max(eTarget - eE, eTarget * 0.35) / Math.max(eT, 1e-12));
      for (let i = 0; i < len; i++) out[i] += tail[i] * g;
    }
    return ir;
  }

  function noiseBuffer(sr, len) {
    const b = new AudioBuffer({ length: len, numberOfChannels: 2, sampleRate: sr });
    for (let c = 0; c < 2; c++) {
      const d = b.getChannelData(c);
      let b0 = 0, b1 = 0, b2 = 0, e = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.99765 * b0 + w * 0.099046;
        b1 = 0.963 * b1 + w * 0.2965164;
        b2 = 0.57 * b2 + w * 1.0526913;
        const v = b0 + b1 + b2 + w * 0.43;
        d[i] = v;
        e += v * v;
      }
      const g = 1 / Math.sqrt(e / len);
      for (let i = 0; i < len; i++) d[i] *= g;
    }
    return b;
  }

  function shaperCurve(drive) {
    const n = 4096, c = new Float32Array(n), g = 1 + drive * 5, t = 0.6;
    for (let i = 0; i < n; i++) {
      const u = (i / (n - 1) * 2 - 1) * 4, a = Math.abs(u);
      const y = a < t ? a : t + (1 - t) * Math.tanh((a - t) / (1 - t));
      c[i] = Math.sign(u) * y / (g * 0.5);
    }
    return c;
  }

  function buildChain(ctx, src, P, A) {
    const ny = ctx.sampleRate * 0.49;
    const bq = (type, f, q = 0.707, g = 0) => {
      const b = ctx.createBiquadFilter();
      b.type = type;
      b.frequency.value = Math.min(f, ny);
      b.Q.value = q;
      b.gain.value = g;
      return b;
    };
    const gain = v => {
      const g = ctx.createGain();
      g.gain.value = v;
      return g;
    };
    const link = (...n) => {
      for (let i = 0; i < n.length - 1; i++) n[i].connect(n[i + 1]);
      return n[n.length - 1];
    };
    const extra = [];

    const sp = ctx.createChannelSplitter(2), mg = ctx.createChannelMerger(2);
    const a = (1 + P.width) / 2, b = (1 - P.width) / 2;
    const ll = gain(a), lr = gain(b), rl = gain(b), rr = gain(a);
    src.connect(sp);
    sp.connect(ll, 0); sp.connect(lr, 0);
    sp.connect(rl, 1); sp.connect(rr, 1);
    ll.connect(mg, 0, 0); rl.connect(mg, 0, 0);
    lr.connect(mg, 0, 1); rr.connect(mg, 0, 1);

    let n = link(mg, bq('highpass', P.spkLow, P.boxQ), bq('highpass', P.spkLow * 0.7, 0.6));
    if (P.drive > 0.005) {
      const ws = ctx.createWaveShaper();
      ws.curve = shaperCurve(P.drive);
      ws.oversample = '4x';
      n = link(n, gain(0.5 * (1 + P.drive * 5) / 4), ws);
    }
    for (const [f, g, q] of P.peaks) n = link(n, bq('peaking', f, q, g));
    const spk = link(n, bq('lowpass', P.spkHigh, 0.707));

    const mic = gain(1);
    link(spk, bq('highshelf', 5000, 0.707, -Math.min(9, P.dist * 1.6)), mic);
    const conv = ctx.createConvolver();
    conv.normalize = false;
    conv.buffer = A.ir;
    link(spk, conv, gain(1 + P.wall * 1.5), mic);

    let m = mic;
    if (P.wall > 0.01) {
      const f = 18000 * Math.pow(300 / 18000, P.wall);
      m = link(m, bq('lowpass', f, 0.6), bq('lowpass', f * 1.4, 0.6));
    }
    const rec = gain(1);
    m.connect(rec);

    if (A.noise && P.noise > 0) {
      const ns = ctx.createBufferSource();
      ns.buffer = A.noise;
      ns.loop = !!A.loop;
      link(ns, gain(Math.pow(10, (-74 + P.noise * 44) / 20)), rec);
      extra.push(ns);
    }

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -12 - P.agc * 24;
    comp.knee.value = 8;
    comp.ratio.value = 1 + P.agc * 5;
    comp.attack.value = 0.004;
    comp.release.value = 0.22;

    let o = link(rec, bq('highpass', P.micLow, 0.707), bq('peaking', 4200, 0.9, 2), bq('lowpass', P.micHigh, 0.707), comp);
    if (A.fir) {
      const fc = ctx.createConvolver();
      fc.normalize = false;
      fc.buffer = A.fir;
      o = link(o, fc);
    }
    return { out: o, extra };
  }

  async function render(buf, P, o) {
    const sr = buf.sampleRate, fd = o.fir ? o.fir.length / 2 : 0;
    const tail = o.tail ? Math.min(4, (0.12 + P.room * 1.6) * 1.3 + 0.1) : 0;
    const len = Math.ceil((o.dur + tail) * sr) + fd;
    const oc = new OfflineAudioContext(2, len, sr);
    const src = oc.createBufferSource();
    src.buffer = buf;
    const ch = buildChain(oc, src, P, { ir: o.ir, noise: P.noise > 0 ? noiseBuffer(sr, len) : null, loop: false, fir: o.fir });
    ch.out.connect(oc.destination);
    src.start(0, o.offset, o.dur);
    ch.extra.forEach(s => s.start(0));
    const r = await oc.startRendering();
    if (!fd) return r;
    const t = new AudioBuffer({ length: len - fd, numberOfChannels: 2, sampleRate: sr });
    for (let c = 0; c < 2; c++) t.copyToChannel(r.getChannelData(c).subarray(fd), c);
    return t;
  }

  function normalize(buf, db) {
    let pk = 0;
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c);
      for (let i = 0; i < d.length; i++) {
        const v = Math.abs(d[i]);
        if (v > pk) pk = v;
      }
    }
    if (!pk) return;
    const g = Math.pow(10, db / 20) / pk;
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c);
      for (let i = 0; i < d.length; i++) d[i] *= g;
    }
  }

  function wav(buf, bits) {
    const ch = buf.numberOfChannels, sr = buf.sampleRate, n = buf.length, bps = bits / 8, data = n * ch * bps;
    const out = new Uint8Array(44 + data), v = new DataView(out.buffer);
    const ws = (o, s) => { for (let i = 0; i < s.length; i++) out[o + i] = s.charCodeAt(i); };
    ws(0, 'RIFF'); v.setUint32(4, 36 + data, true); ws(8, 'WAVE'); ws(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, ch, true); v.setUint32(24, sr, true);
    v.setUint32(28, sr * ch * bps, true); v.setUint16(32, ch * bps, true); v.setUint16(34, bits, true);
    ws(36, 'data'); v.setUint32(40, data, true);
    const cs = [];
    for (let c = 0; c < ch; c++) cs.push(buf.getChannelData(c));
    let o = 44;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < ch; c++) {
        const s = Math.max(-1, Math.min(1, cs[c][i]));
        if (bits === 16) {
          let x = Math.round(s * 32767 + Math.random() - Math.random());
          x = Math.max(-32768, Math.min(32767, x));
          out[o++] = x & 255; out[o++] = (x >> 8) & 255;
        } else {
          const x = Math.round(s * 8388607);
          out[o++] = x & 255; out[o++] = (x >> 8) & 255; out[o++] = (x >> 16) & 255;
        }
      }
    }
    return new Blob([out], { type: 'audio/wav' });
  }

  function avgSpectrum(buf, N) {
    const len = buf.length, ch = buf.numberOfChannels, mono = new Float32Array(len);
    for (let c = 0; c < ch; c++) {
      const d = buf.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] += d[i] / ch;
    }
    const win = new Float64Array(N);
    for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
    const acc = new Float64Array(N / 2 + 1), re = new Float64Array(N), im = new Float64Array(N);
    const avail = len - N, frames = avail <= 0 ? 1 : Math.min(400, Math.floor(avail / (N / 4)) + 1);
    const hop = frames > 1 ? Math.floor(avail / (frames - 1)) : 0;
    let used = 0;
    for (let f = 0; f < frames; f++) {
      const st = f * hop;
      let e = 0;
      for (let i = 0; i < N; i++) {
        const x = st + i < len ? mono[st + i] : 0;
        e += x * x; re[i] = x * win[i]; im[i] = 0;
      }
      if (e / N < 1e-7) continue;
      fft(re, im);
      for (let k = 0; k <= N / 2; k++) acc[k] += re[k] * re[k] + im[k] * im[k];
      used++;
    }
    return used ? acc : null;
  }

  function smoothDb(p) {
    const K = p.length, cs = new Float64Array(K + 1);
    for (let k = 0; k < K; k++) cs[k + 1] = cs[k] + p[k];
    const o = new Float64Array(K), r = Math.pow(2, 1 / 6);
    for (let k = 1; k < K; k++) {
      const lo = Math.max(1, Math.floor(k / r)), hi = Math.min(K - 1, Math.ceil(k * r));
      o[k] = 10 * Math.log10((cs[hi + 1] - cs[lo]) / (hi - lo + 1) + 1e-30);
    }
    o[0] = o[1];
    return o;
  }

  function matchCurve(ref, out) {
    const N = 8192, sr = out.sampleRate, K = N / 2 + 1;
    const a = avgSpectrum(ref, N), b = avgSpectrum(out, N);
    if (!a || !b) throw new Error('ไฟล์เงียบเกินไป วิเคราะห์ไม่ได้');
    const ra = smoothDb(a), rb = smoothDb(b), diff = new Float64Array(K), bin = f => Math.round(f * N / sr);
    for (let k = 0; k < K; k++) diff[k] = ra[k] - rb[k];
    let m = 0, cnt = 0;
    for (let f = 150; f <= 6000; f *= 1.12) {
      m += diff[bin(f)]; cnt++;
    }
    m /= cnt;
    const kLo = bin(40), kHi = Math.min(K - 1, bin(Math.min(18000, sr * 0.45)));
    for (let k = 0; k < K; k++) diff[k] = Math.max(-24, Math.min(12, diff[k] - m));
    for (let k = 0; k < kLo; k++) diff[k] = diff[kLo];
    for (let k = kHi + 1; k < K; k++) diff[k] = diff[kHi];
    let mx = 0;
    for (let k = kLo; k <= kHi; k++) mx = Math.max(mx, Math.abs(diff[k]));
    return { diff, N, sr, max: mx };
  }

  function designFIR(mc, amt) {
    const M = 4096, { diff, N, sr } = mc, re = new Float64Array(M), im = new Float64Array(M);
    for (let k = 0; k <= M / 2; k++) {
      const x = k * N / M, i0 = Math.min(Math.floor(x), diff.length - 1),
        i1 = Math.min(i0 + 1, diff.length - 1), fr = x - i0, g = Math.pow(10, (diff[i0] * (1 - fr) + diff[i1] * fr) * amt / 20);
      re[k] = g;
      if (k > 0 && k < M / 2) re[M - k] = g;
    }
    fft(re, im);
    const h = new Float32Array(M);
    for (let n = 0; n < M; n++) h[n] = re[(n + M / 2) % M] / M * (0.5 - 0.5 * Math.cos(2 * Math.PI * n / M));
    const b = new AudioBuffer({ length: M, numberOfChannels: 1, sampleRate: sr });
    b.copyToChannel(h, 0);
    return b;
  }

  return { makeIR, noiseBuffer, buildChain, render, normalize, wav, matchCurve, designFIR };
})();

// ==========================================
// 2. PRESETS & PARAMETERS CONFIGURATION
// ==========================================
const pct = k => ({ to: v => ({ [k]: v / 100 }), from: p => p[k] * 100, fmt: p => Math.round(p[k] * 100) + '%' });

const PRESETS = [
  { name: 'ลำโพงบลูทูธในห้อง', p: { spkLow: 110, boxQ: 1.25, spkHigh: 15000, peaks: [[200, 1.5, 1.2], [2800, 1.5, 1.2], [8000, -2, 1.5]], drive: .12, room: .22, dist: 1.2, wall: 0, agc: .55, noise: .25, width: .15, micLow: 90, micHigh: 16000 } },
  { name: 'ลำโพงมือถือวางโต๊ะ', p: { spkLow: 550, boxQ: 1.5, spkHigh: 12000, peaks: [[1200, 2, 1], [3500, 3.5, 1.3], [7000, -3, 2]], drive: .15, room: .22, dist: .6, wall: 0, agc: .5, noise: .2, width: 0, micLow: 90, micHigh: 16000 } },
  { name: 'ลำโพงใหญ่ ห้องกว้าง / ปาร์ตี้', p: { spkLow: 50, boxQ: 1.2, spkHigh: 14000, peaks: [[85, 3, 1.2], [2500, 1.5, 1]], drive: .3, room: .7, dist: 3.5, wall: 0, agc: .75, noise: .35, width: .4, micLow: 80, micHigh: 15000 } },
  { name: 'เปิดในห้องข้างๆ', p: { spkLow: 65, boxQ: 1.3, spkHigh: 14000, peaks: [[90, 3, 1.2]], drive: .15, room: .35, dist: 2, wall: .75, agc: .6, noise: .3, width: .2, micLow: 50, micHigh: 16000 } },
  { name: 'ลำโพงโน้ตบุ๊ก', p: { spkLow: 320, boxQ: 1.4, spkHigh: 13000, peaks: [[650, 2, 1.3], [3000, 3, 1.2]], drive: .08, room: .25, dist: .7, wall: 0, agc: .45, noise: .2, width: .35, micLow: 90, micHigh: 16000 } },
  { name: 'ในรถ', p: { spkLow: 45, boxQ: 1.1, spkHigh: 12000, peaks: [[70, 4, 1], [350, 1.5, 1], [3000, -1.5, 1]], drive: .12, room: .03, dist: .9, wall: 0, agc: .5, noise: .4, width: .6, micLow: 70, micHigh: 15000 } },
];

const SL = [
  { k: 'size', name: 'ขนาดลำโพง (เบส)', to: v => ({ spkLow: 600 * Math.pow(40 / 600, v / 100) }), from: p => 100 * Math.log(p.spkLow / 600) / Math.log(40 / 600), fmt: p => Math.round(p.spkLow) + ' Hz' },
  { k: 'room', name: 'ขนาดห้อง / เสียงก้อง', to: v => ({ room: v / 100 }), from: p => p.room * 100, fmt: p => (0.12 + p.room * 1.6).toFixed(2) + ' วิ' },
  { k: 'dist', name: 'ระยะไมค์ถึงลำโพง', to: v => ({ dist: 0.2 * Math.pow(30, v / 100) }), from: p => 100 * Math.log(p.dist / 0.2) / Math.log(30), fmt: p => p.dist.toFixed(1) + ' ม.' },
  { k: 'drive', name: 'เปิดดัง / เสียงแตก', ...pct('drive') },
  { k: 'agc', name: 'ฟีลมือถืออัด (บีบเสียง)', ...pct('agc') },
  { k: 'wall', name: 'อู้อี้ (ผ่านประตู/กำแพง)', ...pct('wall') },
  { k: 'noise', name: 'เสียงบรรยากาศห้อง', ...pct('noise') },
  { k: 'width', name: 'ความกว้างสเตอริโอ', ...pct('width') },
];

let P = JSON.parse(JSON.stringify(PRESETS[0].p));
let activePresetIdx = 0;

let ctx = null, bus = null, song = null, songName = "output", ref = null, mc = null, fir = null, liveNoise = null, irKey = "", irBuf = null;
let live = null, playing = false, t0 = 0, off = 0, bypass = false, token = 0, seeking = false, timer = 0, downloadUrl = null;

function appendLog(tag, message, type = "info") {
  const term = document.getElementById("terminal");
  if (!term) return;
  const line = document.createElement("div");
  line.className = `log-entry ${type}`;
  const timestamp = new Date().toTimeString().split(" ")[0];
  line.innerHTML = `<span class="k">[${timestamp}] [${tag}]</span> ${message}`;
  term.appendChild(line);
  term.scrollTop = term.scrollHeight;
}

function ensureCtx() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -1.5;
    lim.knee.value = 0;
    lim.ratio.value = 20;
    lim.attack.value = 0.002;
    lim.release.value = 0.08;
    bus = ctx.createGain();
    bus.gain.value = 0.9;
    bus.connect(lim);
    lim.connect(ctx.destination);
  }
  if (ctx.state === "suspended") ctx.resume();
}

function getIR() {
  const k = ctx.sampleRate + '|' + (P.room || 0).toFixed(3) + '|' + (P.dist || 0).toFixed(3);
  if (k !== irKey) {
    irKey = k;
    irBuf = DSP.makeIR(ctx.sampleRate, P);
  }
  return irBuf;
}

function pos() {
  return playing && ctx ? Math.min(song.duration, off + ctx.currentTime - t0) : off;
}

function stopLive() {
  if (!live) return;
  token++;
  live.srcs.forEach(s => { try { s.stop(); } catch (e) { } });
  live.wet.disconnect();
  live.dry.disconnect();
  live = null;
}

function startLive(at) {
  stopLive();
  const my = token;
  const src = ctx.createBufferSource();
  src.buffer = song;
  const ch = DSP.buildChain(ctx, src, P, { ir: getIR(), noise: liveNoise, loop: true, fir: fir });
  const wet = ctx.createGain(), dry = ctx.createGain();
  wet.gain.value = bypass ? 0 : 1;
  dry.gain.value = bypass ? 0.5 : 0;
  ch.out.connect(wet);
  src.connect(dry);
  wet.connect(bus);
  dry.connect(bus);
  src.onended = () => {
    if (my === token) {
      playing = false;
      off = 0;
      stopLive();
      setPlayIcon();
    }
  };
  src.start(0, at);
  ch.extra.forEach(s => s.start(0));
  live = { srcs: [src, ...ch.extra], wet, dry };
  t0 = ctx.currentTime;
  off = at;
}

function setPlayIcon() {
  const playText = document.getElementById("play-text");
  if (playText) playText.textContent = playing ? "หยุด" : "เล่น";
}

function updateTelemetryCard() {
  document.getElementById("tele-preset").textContent = PRESETS[activePresetIdx]?.name || "Custom Tuning";
  document.getElementById("tele-rt").textContent = (0.12 + P.room * 1.6).toFixed(2) + " วิ (3D Image)";
  document.getElementById("tele-dist").textContent = P.dist.toFixed(1) + " ม. (Air Loss)";
  document.getElementById("tele-drive").textContent = Math.round(P.drive * 100) + "% Tanh Soft";
  document.getElementById("tele-agc").textContent = `Active (${Math.round(P.agc * 100)}%)`;
  document.getElementById("tele-match").textContent = mc ? `Active (${mc.max.toFixed(1)} dB)` : "Inactive";
}

function changed() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (playing) startLive(pos());
    updateTelemetryCard();
  }, 120);
}

const slidersContainer = document.getElementById("sliders-container");
SL.forEach(s => {
  const box = document.createElement("div");
  box.className = "slider-box";
  box.innerHTML = `
    <div class="slider-header">
      <span>${s.name}</span>
      <b id="v_${s.k}"></b>
    </div>
    <input type="range" min="0" max="100" step="0.5" id="s_${s.k}">
  `;
  slidersContainer.appendChild(box);
  const inputEl = box.querySelector("input");
  inputEl.oninput = () => {
    Object.assign(P, s.to(+inputEl.value));
    document.getElementById("v_" + s.k).textContent = s.fmt(P);
    [...document.getElementById("presets-container").children].forEach(c => c.classList.remove("active"));
  };
  inputEl.onchange = changed;
});

function syncSliders() {
  SL.forEach(s => {
    document.getElementById("s_" + s.k).value = s.from(P);
    document.getElementById("v_" + s.k).textContent = s.fmt(P);
  });
  updateTelemetryCard();
}

const presetsContainer = document.getElementById("presets-container");
PRESETS.forEach((pr, i) => {
  const b = document.createElement("button");
  b.className = "chip-btn" + (i === 0 ? " active" : "");
  b.textContent = pr.name;
  b.onclick = () => {
    activePresetIdx = i;
    P = JSON.parse(JSON.stringify(pr.p));
    [...presetsContainer.children].forEach((c, j) => c.classList.toggle("active", i === j));
    syncSliders();
    changed();
    appendLog("PRESET", `Loaded preset: ${pr.name}`);
  };
  presetsContainer.appendChild(b);
});
syncSliders();

async function decodeAudioBuffer(arrayBuffer) {
  ensureCtx();
  let b = await ctx.decodeAudioData(arrayBuffer);
  if (b.numberOfChannels === 1) {
    const s = new AudioBuffer({ length: b.length, numberOfChannels: 2, sampleRate: b.sampleRate });
    const d = b.getChannelData(0);
    s.copyToChannel(d, 0);
    s.copyToChannel(d, 1);
    b = s;
  }
  return b;
}

function setSourceAudio(audioBuffer, filename) {
  if (playing) {
    playing = false;
    stopLive();
    setPlayIcon();
  }
  song = audioBuffer;
  songName = filename.replace(/\.[^.]+$/, "");
  off = 0;
  if (!liveNoise) liveNoise = DSP.noiseBuffer(ctx.sampleRate, ctx.sampleRate * 12);

  document.getElementById("file-label").textContent = `${filename} (${Math.floor(song.duration / 60)}:${Math.floor(song.duration % 60).toString().padStart(2, '0')} • ${song.sampleRate} Hz)`;
  ["play-btn", "seek-bar", "ab-btn", "btn-export-master"].forEach(id => {
    document.getElementById(id).disabled = false;
  });
  if (ref) document.getElementById("btn-match-apply").disabled = false;
  appendLog("AUDIO", `Source loaded: ${filename}`, "success");
}

document.getElementById("file-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  document.getElementById("file-label").textContent = `กำลังโหลด ${f.name}...`;
  try {
    const b = await decodeAudioBuffer(await f.arrayBuffer());
    setSourceAudio(b, f.name);
  } catch (err) {
    document.getElementById("file-label").textContent = `เปิดไฟล์ไม่ได้: ${err.message}`;
  }
});

document.getElementById("ref-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  document.getElementById("ref-label").textContent = `กำลังโหลดตัวอย่าง ${f.name}...`;
  try {
    ref = await decodeAudioBuffer(await f.arrayBuffer());
    document.getElementById("ref-label").textContent = `${f.name} (เลือกไฟล์ใหม่ได้)`;
    document.getElementById("btn-match-apply").disabled = !song;
    appendLog("REF", `Reference audio loaded: ${f.name}`, "spec");
  } catch (err) {
    document.getElementById("ref-label").textContent = `เปิดไฟล์ตัวอย่างไม่ได้`;
  }
});

const playBtn = document.getElementById("play-btn");
playBtn.addEventListener("click", () => {
  if (!song) return;
  ensureCtx();
  if (playing) {
    off = pos();
    playing = false;
    stopLive();
  } else {
    if (off >= song.duration - 0.05) off = 0;
    startLive(off);
    playing = true;
  }
  setPlayIcon();
});

const seekBar = document.getElementById("seek-bar");
seekBar.oninput = () => {
  seeking = true;
  const cur = (seekBar.value / 1000) * song.duration;
  document.getElementById("time-display").textContent = `${Math.floor(cur / 60)}:${Math.floor(cur % 60).toString().padStart(2, '0')} / ${Math.floor(song.duration / 60)}:${Math.floor(song.duration % 60).toString().padStart(2, '0')}`;
};
seekBar.onchange = () => {
  seeking = false;
  off = (seekBar.value / 1000) * song.duration;
  if (playing) startLive(off);
};

const abBtn = document.getElementById("ab-btn");
abBtn.addEventListener("click", () => {
  bypass = !bypass;
  abBtn.classList.toggle("bypass", bypass);
  document.getElementById("ab-text").textContent = bypass ? "ตอนนี้: เพลงต้นฉบับ (Original Raw)" : "ตอนนี้: เสียงที่แปลงแล้ว (Speaker DSP)";
  if (live) {
    const t = ctx.currentTime;
    live.wet.gain.setTargetAtTime(bypass ? 0 : 1, t, 0.02);
    live.dry.gain.setTargetAtTime(bypass ? 0.5 : 0, t, 0.02);
  }
});

const fmtTime = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
(function loop() {
  if (song && !seeking) {
    const p = pos();
    seekBar.value = (p / song.duration) * 1000;
    document.getElementById("time-display").textContent = fmtTime(p) + " / " + fmtTime(song.duration);
  }
  requestAnimationFrame(loop);
})();

const amtSlider = document.getElementById("amt-slider");
amtSlider.oninput = () => { document.getElementById("v_amt").textContent = amtSlider.value + "%"; };
amtSlider.onchange = () => {
  if (mc) {
    fir = DSP.designFIR(mc, amtSlider.value / 100);
    if (playing) startLive(pos());
  }
};

document.getElementById("btn-match-apply").addEventListener("click", async () => {
  const st = document.getElementById("match-status");
  st.textContent = "กำลังวิเคราะห์ย่านเสียง (8192-pt FFT)...";
  try {
    const dur = Math.min(40, song.duration);
    const offset = Math.max(0, (song.duration - dur) / 2);
    const ex = await DSP.render(song, P, { ir: getIR(), fir: null, offset, dur, tail: false });
    mc = DSP.matchCurve(ref, ex);
    fir = DSP.designFIR(mc, amtSlider.value / 100);
    st.textContent = `ปรับเสียงตามตัวอย่างแล้ว (สูงสุด ${mc.max.toFixed(1)} dB)`;
    document.getElementById("btn-match-cancel").disabled = false;
    if (playing) startLive(pos());
    updateTelemetryCard();
  } catch (err) {
    st.textContent = "วิเคราะห์ไม่สำเร็จ: " + err.message;
  }
});

document.getElementById("btn-match-cancel").addEventListener("click", () => {
  mc = null;
  fir = null;
  document.getElementById("btn-match-cancel").disabled = true;
  document.getElementById("match-status").textContent = "ยกเลิกการปรับตามตัวอย่างแล้ว";
  if (playing) startLive(pos());
  updateTelemetryCard();
});

document.getElementById("btn-export-master").addEventListener("click", async () => {
  if (!song) return;
  const btn = document.getElementById("btn-export-master");
  const st = document.getElementById("export-status");
  const dl = document.getElementById("download-link");
  const resultAudio = document.getElementById("result-audio");

  btn.disabled = true;
  dl.hidden = true;
  resultAudio.hidden = true;
  st.textContent = "กำลังเรนเดอร์มาสเตอร์...";

  try {
    const fmtSelect = document.getElementById("export-format").value;
    const isMp3 = fmtSelect === "mp3";
    const bits = isMp3 ? 16 : +fmtSelect;
    const ext = isMp3 ? "mp3" : "wav";
    const outFilename = `${songName} (Speaker DSP).${ext}`;

    const out = await DSP.render(song, P, { ir: getIR(), fir, offset: 0, dur: song.duration, tail: true });
    DSP.normalize(out, -1);

    const blob = DSP.wav(out, bits);
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = URL.createObjectURL(blob);

    dl.href = downloadUrl;
    dl.download = outFilename;
    dl.hidden = false;

    resultAudio.src = downloadUrl;
    resultAudio.hidden = false;

    st.textContent = `เรนเดอร์เสร็จสิ้น (${(blob.size / 1048576).toFixed(1)} MB)! กดปุ่มดาวน์โหลดด้านบนได้เลย`;
    appendLog("RENDER", "Master export completed successfully.", "success");
  } catch (err) {
    st.textContent = "เกิดข้อผิดพลาด: " + err.message;
  }
  btn.disabled = false;
});