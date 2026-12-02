// Face24 browser test page: photo -> MediaPipe landmarks -> Face24 crop -> int8 codecs -> raw-byte QR,
// and QR (upload or camera) -> bytes -> face. Everything runs locally; nothing is uploaded.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/vision_bundle.mjs";
import { readBarcodes, writeBarcode } from "https://cdn.jsdelivr.net/npm/zxing-wasm@3.1.6/dist/es/full/index.js";
import { alignFace } from "./align.js";
import { toBytes } from "./face24.js";
import { decodeAvif } from "./avif.js";
import { LABEL_PRINTER_URL, createLabelGridUrl, symbolToModules } from "./label-transfer.js";
import { payloadToHex, payloadToBase64, parsePayload } from "./payload.js";

const $ = id => document.getElementById(id);
const LANDMARKER = "../weights/mediapipe/face_landmarker.task";
const PHASE = { 64: "64 bytes", 128: "128 bytes", 256: "256 bytes (RVQ)" };

// ---------------------------------------------------------------- worker RPC
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let nextId = 0;
const pending = new Map();
let modelBytes = 0;
worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    modelBytes += data.bytes;
    setStatus("models", `Codecs: loaded ${data.size}-byte model (${(modelBytes / 1e6).toFixed(1)} MB so far)`);
    return;
  }
  const p = pending.get(data.id);
  pending.delete(data.id);
  data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
};
const call = (op, payload = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  worker.postMessage({ id, op, ...payload });
});

function setStatus(key, text, state = "") {
  const el = $(`status-${key}`);
  el.textContent = text;
  el.dataset.state = state;
}

// ---------------------------------------------------------------- startup
let landmarker;
const startup = performance.now();
call("ready").then(() => setStatus("models", `Codecs ready · ${(modelBytes / 1e6).toFixed(1)} MB int8 weights`, "ok"))
  .catch(e => setStatus("models", "Codecs failed: " + e.message, "error"));
// Every photo needs the AVIF encoder, so start its 3.5 MB download now instead of on the first photo.
setStatus("avif", "AVIF encoder: downloading (about 3.5 MB)…");
call("avifLoad")
  .then(() => { if (!$("status-avif").dataset.state)
    setStatus("avif", `AVIF encoder ready (${((performance.now() - startup) / 1000).toFixed(1)} s)`, "ok"); })
  .catch(e => setStatus("avif", "AVIF encoder failed to load: " + e.message + " (will retry on the first photo)", "error"));
(async () => {
  try {
    const files = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm");
    landmarker = await FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: LANDMARKER },
      runningMode: "IMAGE", numFaces: 8, minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5,
    });
    setStatus("mediapipe", `Face landmarks ready (${((performance.now() - startup) / 1000).toFixed(1)} s)`, "ok");
    $("photo").disabled = false;
  } catch (e) {
    setStatus("mediapipe", "Face landmarker failed: " + e.message, "error");
  }
})();

// ---------------------------------------------------------------- drawing helpers
function drawGray(canvas, values) { // values: Uint8Array or Float32Array(0..1), 64x80
  const bytes = values instanceof Uint8Array ? values : toBytes(values);
  canvas.width = 64; canvas.height = 80;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(64, 80);
  bytes.forEach((v, i) => img.data.set([v, v, v, 255], 4 * i));
  ctx.putImageData(img, 0, 0);
}

// Header-stripped AVIF at each budget, shown next to the codec output.
let avifRun = 0;
async function showAvif(pixels) {
  const run = ++avifRun, sizes = [64, 128, 256];
  for (const size of sizes) { $(`avif-meta-${size}`).textContent = "encoding…"; $(`avif-${size}`).getContext("2d").clearRect(0, 0, 64, 80); }
  if (!$("status-avif").dataset.state) setStatus("avif", "AVIF encoder: downloading (about 3.5 MB)…");
  try {
    const { found, ms } = await call("avifAll", { pixels });
    if (run !== avifRun) return;
    setStatus("avif", `AVIF encoder ready · last search ${(ms / 1000).toFixed(1)} s`, "ok");
    for (const size of sizes) {
      const f = found[size];
      if (!f) { $(`avif-meta-${size}`).textContent = "no size found"; continue; }
      const grey = await decodeAvif(f.payload);
      drawGray($(`avif-${size}`), grey);
      $(`avif-meta-${size}`).textContent = `${f.payload.length} B`;
    }
  } catch (e) {
    console.error("[face24] AVIF failed:", e);
    if (run !== avifRun) return;
    setStatus("avif", "AVIF failed: " + e.message, "error");
    for (const size of sizes) $(`avif-meta-${size}`).textContent = "failed";
  }
}

async function makeQr(payload) {
  const out = await writeBarcode(payload, { format: "QRCode", ecLevel: "M", scale: 6 });
  if (out.error) throw new Error(out.error);
  // Verify like the Python app does: scan the generated pixels before showing them.
  const [check] = await readBarcodes(out.image, { formats: ["QRCode"] });
  if (!check || check.bytes.length !== payload.length || check.bytes.some((b, i) => b !== payload[i]))
    throw new Error("Generated QR did not scan back to the same bytes");
  // The module grid (one pixel per module, 0 = dark) goes to the label printer as-is.
  return { url: URL.createObjectURL(out.image), modules: symbolToModules(out.symbol), image: out.image };
}

// ---------------------------------------------------------------- print a label
const qrModules = {};
const qrFiles = {};
function canSharePng() {
  try {
    return window.isSecureContext && typeof navigator.share === "function" &&
      typeof navigator.canShare === "function" && navigator.canShare({ files: [new File([], "face24.png", { type: "image/png" })] });
  } catch { return false; }
}
const imageSharingAvailable = canSharePng();
$("share-help").hidden = !imageSharingAvailable;
for (const size of [64, 128, 256]) {
  const share = $(`share-${size}`);
  share.hidden = !imageSharingAvailable;
  share.addEventListener("click", async () => {
    const file = qrFiles[size];
    if (!file) return;
    share.disabled = true;
    const msg = $("encode-message");
    try {
      if (!navigator.canShare({ files: [file] })) throw new Error("Use Download instead.");
      // The File is prepared during encoding so this call keeps the click's user activation.
      await navigator.share({ files: [file] });
      msg.dataset.state = "";
      msg.textContent = "Share sheet closed. If you chose Save Image, find your QR code in Photos.";
    } catch (e) {
      if (e.name !== "AbortError") {
        msg.dataset.state = "error";
        msg.textContent = "Could not share the QR image. " + e.message;
      }
    } finally { share.disabled = !qrFiles[size]; }
  });
  const panel = document.createElement("details");
  panel.className = "raw-panel";
  const summary = document.createElement("summary");
  summary.textContent = "Raw binary · Hex / Base64";
  panel.append(summary);
  for (const [format, title] of [["hex", "Hex"], ["base64", "Base64"]]) {
    const label = document.createElement("label");
    label.className = "payload-field";
    label.htmlFor = `${format}-${size}`;
    label.textContent = title;
    const field = document.createElement("textarea");
    field.id = label.htmlFor;
    field.readOnly = true;
    field.rows = 3;
    field.spellcheck = false;
    field.setAttribute("aria-label", `${size}-byte payload as ${title}`);
    panel.append(label, field);
  }
  $(`print-${size}`).closest(".card").append(panel);
  $(`print-${size}`).addEventListener("click", () => {
    const msg = $("encode-message");
    try {
      const url = createLabelGridUrl(LABEL_PRINTER_URL, qrModules[size], `Face24 ${size} B`);
      window.open(url, "_blank", "noopener");
    } catch (e) {
      msg.dataset.state = "error";
      msg.textContent = "Could not open the label editor: " + e.message;
    }
  });
}

// ---------------------------------------------------------------- encode a photo
$("photo").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  const msg = $("encode-message");
  $("results").hidden = true;
  for (const size of [64, 128, 256]) { delete qrModules[size]; delete qrFiles[size]; $(`print-${size}`).disabled = true; $(`share-${size}`).disabled = true; }
  msg.textContent = "Detecting face…"; msg.dataset.state = "";
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" });
    const canvas = $("original");
    canvas.width = bitmap.width; canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;

    let t = performance.now();
    const result = landmarker.detect(canvas);
    const detectMs = performance.now() - t;
    const count = result.faceLandmarks.length;
    if (count === 0) throw new Error("No face was detected. Try a clear, well-lit image with the face visible.");
    if (count > 1) throw new Error(`Detected ${count} faces. Please use an image containing exactly one face.`);
    const mesh = result.faceLandmarks[0].map(p => [p.x, p.y]);
    t = performance.now();
    const { pixels } = alignFace(rgba, bitmap.width, bitmap.height, mesh);
    const alignMs = performance.now() - t;
    drawGray($("aligned"), pixels);

    msg.textContent = "Encoding with all three codecs…";
    t = performance.now();
    const results = await call("encodeAll", { pixels });
    const codecMs = performance.now() - t;
    for (const size of [256, 128, 64]) { // same left-to-right order as the cards
      const r = results[size];
      drawGray($(`recon-${size}`), r.recon);
      $(`psnr-${size}`).textContent = `${size} B`;
      $(`hex-${size}`).value = payloadToHex(r.payload);
      $(`base64-${size}`).value = payloadToBase64(r.payload);
      const qr = await makeQr(r.payload);
      $(`qr-${size}`).src = qr.url;
      $(`dl-${size}`).href = qr.url;
      $(`dl-${size}`).download = `face24_${size}.png`;
      qrModules[size] = qr.modules;
      qrFiles[size] = new File([qr.image], `face24_${size}.png`, { type: "image/png" });
      $(`share-${size}`).disabled = false;
      $(`print-${size}`).disabled = false;
      $(`meta-${size}`).textContent = `${PHASE[size]} · encode ${r.encodeMs.toFixed(0)} ms · decode ${r.decodeMs.toFixed(0)} ms`;
    }
    $("results").hidden = false;
    msg.dataset.state = "ok";
    msg.textContent = `Done · landmarks ${detectMs.toFixed(0)} ms · alignment ${alignMs.toFixed(0)} ms · ` +
      `3 codecs ${codecMs.toFixed(0)} ms (in a background worker).`;
    showAvif(pixels);
  } catch (e) {
    msg.dataset.state = "error";
    msg.textContent = e.message;
  }
});

// ---------------------------------------------------------------- decode QR or raw bytes
async function decodePayload(payload, label) {
  const msg = $("decode-message");
  $("decoded-card").hidden = true;
  msg.dataset.state = "";
  msg.textContent = "Decoding…";
  try {
    const { recon, decodeMs } = await call("decode", { payload });
    drawGray($("decoded"), recon);
    $("decoded-card").hidden = false;
    msg.dataset.state = "ok";
    msg.textContent = `${label}: ${payload.length} raw bytes → ${PHASE[payload.length]} decoder · ${decodeMs.toFixed(0)} ms`;
  } catch (e) {
    showDecodeError(e.message);
  }
}

function showDecodeError(message) {
  $("decoded-card").hidden = true;
  $("decode-message").dataset.state = "error";
  $("decode-message").textContent = message;
}

async function decodeQr(source, label) {
  const [code] = await readBarcodes(source, { formats: ["QRCode"] });
  if ($("qr-input").hidden) return false;
  if (!code) return false;
  await decodePayload(new Uint8Array(code.bytes), label);
  return true;
}

$("binary-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  try {
    const payload = parsePayload($("binary-input").value, $("binary-format").value);
    await decodePayload(payload, $("binary-format").value === "hex" ? "Hex input" : "Base64 input");
  } catch (e) {
    showDecodeError(e.message);
  } finally {
    button.disabled = false;
  }
});

$("qr-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (!(await decodeQr(file, "Uploaded QR"))) showDecodeError("No QR code found in that image.");
  } catch (e) {
    showDecodeError(e.message);
  }
});

let stream;
function stopCamera() {
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  $("video").srcObject = null;
  $("video").hidden = true;
  $("camera").textContent = "Scan with camera";
}
document.querySelectorAll('input[name="decode-source"]').forEach(input => {
  input.addEventListener("change", () => {
    const binary = input.value === "binary";
    $("qr-input").hidden = binary;
    $("binary-form").hidden = !binary;
    stopCamera();
  });
});
$("camera").addEventListener("click", async () => {
  const video = $("video"), button = $("camera");
  if (stream) { stopCamera(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    if ($("qr-input").hidden) { stopCamera(); return; }
  } catch (e) {
    $("decode-message").dataset.state = "error";
    $("decode-message").textContent = "Camera unavailable: " + e.message;
    return;
  }
  video.srcObject = stream; video.hidden = false; await video.play();
  button.textContent = "Stop camera";
  const grab = document.createElement("canvas"), ctx = grab.getContext("2d", { willReadFrequently: true });
  const tick = async () => {
    if (!stream) return;
    grab.width = video.videoWidth; grab.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    const found = await decodeQr(ctx.getImageData(0, 0, grab.width, grab.height), "Camera");
    if (found) { stopCamera(); return; }
    setTimeout(tick, 150);
  };
  tick();
});
