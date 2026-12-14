/* Live Long and Contract, in-browser inference (port of inference/core.py and inference/preprocess.py).
   Needs OpenCV.js (`cv`) and onnxruntime-web (`ort`). Works in the browser (globals) and in Node (require) for testing. Research use only. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.LLC = factory();
})(typeof self !== "undefined" ? self : this, function () {
  const S = 112, T = 25;

  // ---------- preprocessing (preprocess.py)
  function square112(cv, gray, h, w) { // gray: Float32Array(h*w) -> Float32Array(112*112), zero-padded to square, INTER_AREA
    const s = Math.max(h, w), ph = Math.floor((s - h) / 2), pw = Math.floor((s - w) / 2);
    const src = cv.matFromArray(h, w, cv.CV_32F, gray), pad = new cv.Mat(), dst = new cv.Mat();
    cv.copyMakeBorder(src, pad, ph, s - h - ph, pw, s - w - pw, cv.BORDER_CONSTANT, new cv.Scalar(0));
    cv.resize(pad, dst, new cv.Size(S, S), 0, 0, cv.INTER_AREA);
    const out = Float32Array.from(dst.data32F); src.delete(); pad.delete(); dst.delete(); return out;
  }
  function resampleTime(frames, n) { // linear interpolation along time
    const t = frames.length, out = [];
    for (let i = 0; i < n; i++) {
      const pos = (t - 1) * i / (n - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, t - 1), a = pos - lo, f = new Float32Array(S * S);
      for (let p = 0; p < S * S; p++) f[p] = (1 - a) * frames[lo][p] + a * frames[hi][p];
      out.push(f);
    }
    return out;
  }
  function zscore(frames) {
    let s = 0, s2 = 0, n = 0;
    for (const f of frames) for (const v of f) { s += v; s2 += v * v; n++; }
    const m = s / n, sd = Math.sqrt(Math.max(s2 / n - m * m, 0)) + 1e-6;
    return frames.map(f => f.map(v => (v - m) / sd));
  }
  function makeWindow(frames112, ed, es) { return zscore(resampleTime(frames112.slice(ed, es + 1), T)); }

  // ---------- optical flow deficit score (core.flow_area_ratio)
  function percentile(sorted, q) { const pos = (sorted.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.min(lo + 1, sorted.length - 1); return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]); }
  function toU8(win) {
    const all = new Float32Array(win.length * S * S); win.forEach((f, i) => all.set(f, i * S * S)); const so = Float32Array.from(all).sort();
    const lo = percentile(so, 1), hi = percentile(so, 99);
    return win.map(f => Uint8Array.from(f, v => Math.trunc(255 * Math.min(Math.max((v - lo) / (hi - lo + 1e-6), 0), 1))));
  }
  function flowAreaRatio(cv, win, mask, windowSize = 15) {
    const w = toU8(win), gx = new cv.Mat(S, S, cv.CV_32F), gy = new cv.Mat(S, S, cv.CV_32F);
    let cur = cv.matFromArray(S, S, cv.CV_32F, Float32Array.from(mask, v => (v ? 1 : 0)));
    const area0 = mask.reduce((a, v) => a + (v ? 1 : 0), 0);
    for (let t = 1; t < w.length; t++) {
      const a = cv.matFromArray(S, S, cv.CV_8U, w[t]), b = cv.matFromArray(S, S, cv.CV_8U, w[t - 1]), fb = new cv.Mat();
      cv.calcOpticalFlowFarneback(a, b, fb, 0.5, 3, windowSize, 3, 5, 1.2, 0); // flow from frame t back to t-1
      const f = fb.data32F, mx = gx.data32F, my = gy.data32F;
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const p = y * S + x; mx[p] = x + f[2 * p]; my[p] = y + f[2 * p + 1]; }
      const nxt = new cv.Mat(); cv.remap(cur, nxt, gx, gy, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0));
      cur.delete(); cur = nxt; a.delete(); b.delete(); fb.delete();
    }
    const s = cur.data32F.reduce((p, v) => p + v, 0); cur.delete(); gx.delete(); gy.delete(); return s / area0;
  }

  // ---------- wedges and ring (core.wedges, core.ring)
  function wedgesA4C(mask) { // 3 slabs along the long axis x 2 walls (src/metrics/strain.segment_masks)
    const pts = []; for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (mask[y * S + x]) pts.push([x, y]);
    const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    let sxx = 0, sxy = 0, syy = 0; for (const [x, y] of pts) { sxx += (x - cx) ** 2; sxy += (x - cx) * (y - cy); syy += (y - cy) ** 2; }
    const tr = sxx + syy, det = sxx * syy - sxy * sxy, l1 = tr / 2 + Math.sqrt(Math.max(tr * tr / 4 - det, 0));
    let u = Math.abs(sxy) > 1e-12 ? [l1 - syy, sxy] : (sxx >= syy ? [1, 0] : [0, 1]); const nu = Math.hypot(u[0], u[1]); u = [u[0] / nu, u[1] / nu];
    if (u[1] < 0) u = [-u[0], -u[1]]; const v = [-u[1], u[0]];
    let lo = Infinity, hi = -Infinity; for (const [x, y] of pts) { const pu = (x - cx) * u[0] + (y - cy) * u[1]; lo = Math.min(lo, pu); hi = Math.max(hi, pu); }
    const out = Array.from({ length: 6 }, () => new Float32Array(S * S));
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const p = y * S + x; if (!mask[p]) continue;
      const pu = (x - cx) * u[0] + (y - cy) * u[1], pv = (x - cx) * v[0] + (y - cy) * v[1];
      const slab = Math.min(Math.max(Math.trunc((pu - lo) / Math.max(hi - lo, 1e-6) * 3), 0), 2); out[(pv > 0 ? 3 : 0) + slab][p] = 1;
    }
    return out;
  }
  function wedgesSAX(mask) { // 6 angular sectors around the centroid (src/metrics/segfeatures.ring_segments)
    let cx = 0, cy = 0, n = 0; for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (mask[y * S + x]) { cx += x; cy += y; n++; } cx /= n; cy /= n;
    const out = Array.from({ length: 6 }, () => new Float32Array(S * S));
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const p = y * S + x; if (!mask[p]) continue; let a = Math.atan2(y - cy, x - cx); a = ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      out[Math.min(Math.trunc(a / (2 * Math.PI) * 6), 5)][p] = 1;
    }
    return out;
  }
  function ringMask(cv, mask, k = 7) {
    const m = cv.matFromArray(S, S, cv.CV_8U, Uint8Array.from(mask, v => (v ? 1 : 0))), d = new cv.Mat();
    const ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(2 * k + 1, 2 * k + 1)); cv.dilate(m, d, ker);
    const out = Float32Array.from(d.data, (v, i) => (v && !mask[i] ? 1 : 0)); m.delete(); d.delete(); ker.delete(); return out;
  }

  // ---------- models
  async function loadModels(ort, base) {
    const opt = { executionProviders: ["wasm"] };
    const [unet, motion, st] = await Promise.all([ort.InferenceSession.create(base + "/unet.onnx", opt), ort.InferenceSession.create(base + "/motion.onnx", opt),
      (typeof window !== "undefined" ? fetch(base + "/stats.json").then(r => r.json()) : Promise.resolve(JSON.parse(require("fs").readFileSync(base + "/stats.json", "utf8"))))]);
    return { unet, motion, meta: st.meta, stats: st.stats };
  }
  async function outline(cv, ort, models, frame) { // U-Net ED outline, largest connected component
    const r = await models.unet.run({ frame: new ort.Tensor("float32", Float32Array.from(frame), [1, 1, S, S]) });
    const p = Uint8Array.from(r.logits.data, v => (v > 0 ? 1 : 0)), m = cv.matFromArray(S, S, cv.CV_8U, p), lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat();
    const n = cv.connectedComponentsWithStats(m, lab, st, ce); let best = 0, ba = -1;
    for (let i = 1; i < n; i++) { const a = st.intAt(i, cv.CC_STAT_AREA); if (a > ba) { ba = a; best = i; } }
    const out = n > 1 ? Uint8Array.from(lab.data32S, v => (v === best ? 1 : 0)) : p; m.delete(); lab.delete(); st.delete(); ce.delete(); return out;
  }
  async function score(cv, ort, models, win, mask) { // core.Bundle.score
    const area = mask.reduce((a, v) => a + (v ? 1 : 0), 0); if (area < 50) throw new Error("ED outline too small (< 50 pixels)");
    const st = models.stats, view = models.meta.view, wd = view === "a4c" ? wedgesA4C(mask) : wedgesSAX(mask);
    const flat = new Float32Array(T * S * S); win.forEach((f, i) => flat.set(f, i * S * S)); const wf = new Float32Array(6 * S * S); wd.forEach((f, i) => wf.set(f, i * S * S));
    const r = await models.motion.run({ win: new ort.Tensor("float32", flat, [T, S, S]), ed: new ort.Tensor("float32", Float32Array.from(mask, v => (v ? 1 : 0)), [S, S]),
      wedges: new ort.Tensor("float32", wf, [6, S, S]), ring: new ort.Tensor("float32", ringMask(cv, mask, models.meta.ring_width || 7), [S, S]) });
    const b = r.breaks.data, nt = r.breaks.dims[1], wz = [];
    for (let w = 0; w < 6; w++) { let mx = -Infinity; for (let t = 0; t < nt; t++) mx = Math.max(mx, b[w * nt + t]); wz.push(-(mx - st.peak_mu[w]) / st.peak_sd[w]); }
    const a = 1 - flowAreaRatio(cv, win, mask), vtr = [1 - r.ratio.data[0], r.ring_px.data[0] >= 10 ? r.absdiv.data[0] : NaN];
    const z = [(vtr[0] - st.dev_mu[0]) / st.dev_sd[0], (vtr[1] - st.dev_mu[1]) / st.dev_sd[1]], C = st.dev_cov, det = C[0][0] * C[1][1] - C[0][1] * C[1][0];
    const dev = Math.sqrt((z[0] * (C[1][1] * z[0] - C[0][1] * z[1]) + z[1] * (-C[1][0] * z[0] + C[0][0] * z[1])) / det);
    const pct = 100 * st.flow_area_change.filter(x => x < a).length / st.flow_area_change.length, mean = wz.reduce((p, v) => p + v, 0) / 6;
    return { area_change_flow: a, deficit: -a, deficit_percentile_in_normals: pct, wedge_z: wz, wedge_z_relative: wz.map(v => v - mean), deviation: dev,
      deviation_threshold_95: st.dev_q95[0], wedges: wd, ed_mask: mask };
  }
  return { S, T, square112, resampleTime, zscore, makeWindow, flowAreaRatio, wedgesA4C, wedgesSAX, ringMask, loadModels, outline, score };
});
