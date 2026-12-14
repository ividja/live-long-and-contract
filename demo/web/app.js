/* Page logic for the in-browser demo: read frames from the video, build the ED->ES window, score with llc.js, draw the result. */
let models = null, cvOK = false, outlineImg = null, cv = null, sprite = null, exampleReady = null; // sprite: lossless frame strip of an example (frames stacked vertically)
const $ = id => document.getElementById(id), video = $("video"), status = s => ($("status").textContent = s);
const EXAMPLES = [["patient_A_EF50", 0, 21, "Patient A, EF 50 %"], ["patient_B_EF36", 0, 14, "Patient B, EF 36 %"]]; // CAMUS half sequences: ED = first, ES = last frame, written at 15 fps

function cvReady() { // poll instead of awaiting: the OpenCV.js module is a thenable that resolves to itself
  const c = window.cv; if (c && c.Mat && c.calcOpticalFlowFarneback) { cv = c; cvOK = true; maybeReady(); } else setTimeout(cvReady, 100);
}
window.cvReady = cvReady;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
LLC.loadModels(ort, "models/camus").then(m => { models = m; maybeReady(); }).catch(e => status("Could not load models: " + e));
let chosen = null; // "example" or "own"
function maybeReady() { if (models && cvOK) { $("run").disabled = !chosen; status(chosen ? "Ready." : "Ready. Choose a heart above."); } }

function choose(tile, kind) {
  document.querySelectorAll(".tile").forEach(t => t.setAttribute("aria-pressed", t === tile ? "true" : "false"));
  chosen = kind; $("step-input").classList.remove("hidden"); $("step3-num").textContent = "3";
  $("example-summary").classList.toggle("hidden", kind !== "example"); $("own-fields").classList.toggle("hidden", kind !== "own");
  $("results").classList.add("hidden"); maybeReady();
}
document.querySelectorAll(".tile[data-example]").forEach(t => (t.onclick = () => {
  const [name, ed, es] = EXAMPLES[+t.dataset.example]; choose(t, "example"); loadExample(name, ed, es);
  $("sum-frames").textContent = `One complete contraction of the left ventricle, from full relaxation (frame ${ed}) to maximum contraction (frame ${es}).`;
}));
$("own-tile").onclick = () => {
  choose($("own-tile"), "own"); sprite = null; outlineImg = null; exampleReady = null; video.removeAttribute("crossorigin"); video.removeAttribute("src"); video.load();
  $("fps").value = 30; $("ed").value = 0; $("es").value = 10; $("video-file").value = ""; $("outline-file").value = "";
};
function loadExample(name, ed, es) {
  // large files are served from the hub CDN: request them with CORS so that canvas reads are allowed
  video.crossOrigin = "anonymous"; video.src = `examples/${name}.mp4`; $("fps").value = 15; $("ed").value = ed; $("es").value = es; sprite = null;
  const load = (src, set) => new Promise((res, rej) => { const im = new Image(); im.crossOrigin = "anonymous"; im.onload = () => { set(im); res(); }; im.onerror = () => rej(new Error("could not load " + src)); im.src = src; });
  exampleReady = Promise.all([load(`examples/${name}_frames.png`, im => (sprite = im)), load(`examples/${name}_ED_outline.png`, im => (outlineImg = im))]);
}
$("video-file").onchange = e => { const f = e.target.files[0]; if (f) { video.removeAttribute("crossorigin"); video.src = URL.createObjectURL(f); outlineImg = null; sprite = null; exampleReady = null; } };
$("outline-file").onchange = e => { const f = e.target.files[0]; if (!f) return; const img = new Image(); img.onload = () => (outlineImg = img); img.src = URL.createObjectURL(f); };
const frameAt = () => Math.round(video.currentTime * +$("fps").value - 0.5);
$("set-ed").onclick = () => ($("ed").value = Math.max(0, frameAt()));
$("set-es").onclick = () => ($("es").value = Math.max(1, frameAt()));

function seek(t) { return new Promise(r => { video.onseeked = () => r(); video.currentTime = t; }); }
function grayOf(src, w, h, sy = 0) { // same weights as OpenCV BGR2GRAY; sy: row offset in a frame strip
  const c = document.createElement("canvas"); c.width = w; c.height = h; const g = c.getContext("2d", { willReadFrequently: true });
  if (sy || src instanceof HTMLImageElement && src.height > h) g.drawImage(src, 0, sy, w, h, 0, 0, w, h); else g.drawImage(src, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h).data, out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = Math.round(0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]);
  return out;
}

$("run").onclick = async () => {
  try {
    $("run").disabled = true; if (exampleReady) { status("Loading example..."); await exampleReady; }
    const fps = +$("fps").value, ed = +$("ed").value, es = +$("es").value;
    if (!sprite && (!video.src || !video.videoWidth)) throw new Error("load a video first");
    if (es <= ed) throw new Error("ES frame must come after the ED frame");
    const W = sprite ? sprite.width : video.videoWidth, H = sprite ? sprite.height / (EXAMPLES.find(e => sprite.src.includes(e[0]))[2] + 1) : video.videoHeight, frames = [];
    status("Reading frames...");
    for (let i = ed; i <= es; i++) {
      if (sprite) frames.push(LLC.square112(cv, grayOf(sprite, W, H, i * H), H, W));
      else { await seek((i + 0.5) / fps); frames.push(LLC.square112(cv, grayOf(video, W, H), H, W)); }
    }
    const win = LLC.makeWindow(frames, 0, frames.length - 1);
    let mask;
    if (outlineImg) { const g = grayOf(outlineImg, W, H); mask = Uint8Array.from(LLC.square112(cv, g, H, W), v => (v > 127 ? 1 : 0)); }
    else { status("Finding the ED outline..."); mask = await LLC.outline(cv, ort, models, win[0]); }
    status("Scoring (optical flow, tracker, circuit); about 30 s..."); await new Promise(r => setTimeout(r, 50)); const r = await LLC.score(cv, ort, models, win, mask);
    draw(win[0], r); table(r, ed, es, !!outlineImg); $("results").classList.remove("hidden"); status("Done.");
  } catch (e) { status("Error: " + e.message); } finally { $("run").disabled = false; }
};

function draw(frame, r) {
  const c = $("out"), g = c.getContext("2d"), S = 112, k = c.width / S, img = g.createImageData(S, S);
  let lo = Infinity, hi = -Infinity; for (const v of frame) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const zr = r.wedge_z_relative, zm = Math.max(1e-3, ...zr.map(Math.abs));
  for (let p = 0; p < S * S; p++) {
    let v = 255 * (frame[p] - lo) / (hi - lo + 1e-6), R = v, G = v, B = v;
    for (let w = 0; w < 6; w++) if (r.wedges[w][p] > 0.5) { const t = zr[w] / zm, a = 0.55; const col = t > 0 ? [200, 32, 47] : [31, 78, 158], s = Math.abs(t); R = (1 - a * s) * R + a * s * col[0]; G = (1 - a * s) * G + a * s * col[1]; B = (1 - a * s) * B + a * s * col[2]; }
    const y = Math.floor(p / S), x = p % S, m = r.ed_mask[p], edge = m && (x === 0 || y === 0 || x === S - 1 || y === S - 1 || !r.ed_mask[p - 1] || !r.ed_mask[p + 1] || !r.ed_mask[p - S] || !r.ed_mask[p + S]);
    if (edge) { R = 240; G = 193; B = 75; } img.data.set([R, G, B, 255], 4 * p);
  }
  const tmp = document.createElement("canvas"); tmp.width = S; tmp.height = S; tmp.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false; g.drawImage(tmp, 0, 0, S * k, S * k);
}
function table(r, ed, es, given) {
  $("kpi-area").textContent = r.area_change_flow.toFixed(2); $("kpi-pct").textContent = r.deficit_percentile_in_normals.toFixed(0) + " %";
  $("kpi-dev").textContent = r.deviation.toFixed(2); $("kpi-dev-thr").textContent = r.deviation_threshold_95.toFixed(2);
  const rows = [["ED outline", given ? "given" : "U-Net (automatic)"], ["ED / ES frame", `${ed} / ${es}`], ["Area change under optical flow", r.area_change_flow.toFixed(3)],
    ["Normal training hearts that contract less", r.deficit_percentile_in_normals.toFixed(0) + " %"], ["Deviation score (95th percentile of normal hearts)", `${r.deviation.toFixed(2)} (${r.deviation_threshold_95.toFixed(2)})`],
    ["Wedge scores, z vs normal (higher = less motion)", r.wedge_z.map(v => v.toFixed(1)).join(", ")]];
  $("scores").innerHTML = rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
}
