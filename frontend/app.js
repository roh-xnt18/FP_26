/* ─────────────────────────────────────────────────────────────
   app.js  —  SatSeg AI Frontend Logic (redesigned)
   ───────────────────────────────────────────────────────────── */

const API = "";  // same origin

/* ── Particle canvas ────────────────────────────────────────── */
(function initParticles() {
  const canvas = document.getElementById("particle-canvas");
  const ctx    = canvas.getContext("2d");
  let W, H, particles = [];

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }
  window.addEventListener("resize", resize);
  resize();

  for (let i = 0; i < 80; i++) {
    particles.push({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      r: Math.random() * 1.2 + 0.3,
      vx: (Math.random() - .5) * 0.2,
      vy: (Math.random() - .5) * 0.2,
      a: Math.random() * 0.5 + 0.1,
    });
  }

  (function loop() {
    ctx.clearRect(0, 0, W, H);
    particles.forEach(p => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(96,165,250,${p.a})`;
      ctx.fill();
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = W; if (p.x > W) p.x = 0;
      if (p.y < 0) p.y = H; if (p.y > H) p.y = 0;
    });
    requestAnimationFrame(loop);
  })();
})();

/* ── DOM refs ─────────────────────────────────────────────── */
const uploadZone     = document.getElementById("upload-zone");
const fileInput      = document.getElementById("file-input");
const previewWrap    = document.getElementById("preview-wrap");
const previewImg     = document.getElementById("preview-img");
const previewInfo    = document.getElementById("preview-info");
const predictBtn     = document.getElementById("predict-btn");
const btnSpinner     = document.getElementById("btn-spinner");
const btnIcon        = document.getElementById("btn-icon");
const btnLabel       = document.getElementById("btn-label");
const statusPill     = document.getElementById("status-pill");
const statusText     = document.getElementById("status-text");
const progressBar    = document.getElementById("progress-bar");
const toast          = document.getElementById("toast");
const placeholder    = document.getElementById("results-placeholder");
const resultsContent = document.getElementById("results-content");

const ttaToggle      = document.getElementById("tta-toggle");
const swToggle       = document.getElementById("sw-toggle");
const patchSlider    = document.getElementById("patch-slider");
const patchVal       = document.getElementById("patch-val");
const overlapSlider  = document.getElementById("overlap-slider");
const overlapVal     = document.getElementById("overlap-val");

const ckptInput      = document.getElementById("ckpt-input");
const cfgInput       = document.getElementById("cfg-input");

let currentFile = null;

/* ── Toast ─────────────────────────────────────────────────── */
let toastTimer;
function showToast(msg, type = "info") {
  toast.textContent = msg;
  toast.className   = `show ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 4000);
}

/* ── Progress ───────────────────────────────────────────────── */
function setProgress(pct) {
  progressBar.style.width = pct + "%";
  if (pct >= 100) setTimeout(() => progressBar.style.width = "0%", 700);
}

/* ── Status ─────────────────────────────────────────────────── */
async function refreshStatus() {
  try {
    const r = await fetch(`${API}/api/status`);
    const d = await r.json();
    if (d.loaded) {
      statusPill.className = "status-pill loaded";
      statusText.textContent = `${d.model_name.toUpperCase()} · ${d.device}`;
    } else {
      statusPill.className = "status-pill unloaded";
      statusText.textContent = "No model loaded";
    }
  } catch {
    statusPill.className = "status-pill unloaded";
    statusText.textContent = "Server offline";
  }
}

/* ── Upload ─────────────────────────────────────────────────── */
uploadZone.addEventListener("click", () => fileInput.click());
uploadZone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });

uploadZone.addEventListener("dragover",  e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

fileInput.addEventListener("change", () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });

function setFile(f) {
  const ext = f.name.split(".").pop().toLowerCase();
  if (!["jpg","jpeg","png","tif","tiff"].includes(ext)) {
    showToast("Unsupported file type. Use JPG, PNG or TIF.", "error");
    return;
  }
  currentFile = f;
  previewImg.src = URL.createObjectURL(f);
  previewInfo.textContent = `${f.name} · ${(f.size / 1024).toFixed(1)} KB`;
  previewWrap.style.display = "block";
  predictBtn.disabled = false;
  placeholder.style.display = "flex";
  resultsContent.style.display = "none";
}

document.getElementById("preview-remove").addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  previewWrap.style.display = "none";
  predictBtn.disabled = true;
});

/* ── Sliders ────────────────────────────────────────────────── */
patchSlider.addEventListener("input",   () => patchVal.textContent   = patchSlider.value);
overlapSlider.addEventListener("input", () => overlapVal.textContent = parseFloat(overlapSlider.value).toFixed(1));

/* ── Tabs ───────────────────────────────────────────────────── */
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => { b.classList.remove("active"); b.setAttribute("aria-selected","false"); });
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected","true");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

/* ── Predict ────────────────────────────────────────────────── */
predictBtn.addEventListener("click", runPredict);

async function runPredict() {
  if (!currentFile) return;

  predictBtn.disabled    = true;
  btnSpinner.style.display = "block";
  btnIcon.style.display    = "none";
  btnLabel.textContent   = "Analysing…";
  setProgress(15);

  try {
    const fd = new FormData();
    fd.append("image",          currentFile);
    fd.append("tta",            ttaToggle.checked);
    fd.append("sliding_window", swToggle.checked);
    fd.append("patch_size",     patchSlider.value);
    fd.append("overlap",        overlapSlider.value);

    setProgress(40);
    const res  = await fetch(`${API}/api/predict`, { method: "POST", body: fd });
    setProgress(85);
    const data = await res.json();

    if (!res.ok) { showToast(data.error || "Inference failed", "error"); return; }

    setProgress(100);
    renderResults(data);
    showToast(`✓ Done in ${data.inference_time_s}s`, "success");

  } catch (err) {
    showToast("Network error: " + err.message, "error");
    setProgress(0);
  } finally {
    predictBtn.disabled    = false;
    btnSpinner.style.display = "none";
    btnIcon.style.display    = "";
    btnLabel.textContent   = "Run Segmentation";
  }
}

/* ── Render results ─────────────────────────────────────────── */
function renderResults(data) {
  placeholder.style.display    = "none";
  resultsContent.style.display = "block";

  document.getElementById("stat-time").textContent = data.inference_time_s + "s";
  document.getElementById("stat-size").textContent = `${data.image_size[0]}×${data.image_size[1]}`;
  document.getElementById("stat-tta").textContent  = data.used_tta ? "ON" : "OFF";
  document.getElementById("stat-sw").textContent   = data.used_sliding_window ? "ON" : "OFF";
  document.getElementById("stat-file").textContent = data.filename;

  const ts = Date.now();
  document.getElementById("grid-img").src    = data.grid_url    + "?t=" + ts;
  document.getElementById("heatmap-img").src = data.heatmap_url + "?t=" + ts;

  const grid = document.getElementById("class-grid");
  grid.innerHTML = "";
  data.class_stats.forEach(cls => {
    const [r, g, b] = cls.color;
    const card = document.createElement("div");
    card.className = "class-card";
    card.innerHTML = `
      <div class="class-swatch" style="background:rgb(${r},${g},${b})"></div>
      <div style="flex:1;min-width:0">
        <div class="class-name">${cls.name}</div>
        <div class="class-pct">${cls.percent}% · ${(cls.pixels / 1000).toFixed(1)}K px</div>
        <div class="class-bar-wrap">
          <div class="class-bar" style="width:${cls.percent}%;background:rgb(${r},${g},${b})"></div>
        </div>
      </div>`;
    grid.appendChild(card);
  });

  document.querySelector('.tab-btn[data-tab="tab-grid"]').click();

  // Smooth scroll to results
  document.getElementById("results-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ── Checkpoint modal ───────────────────────────────────────── */
const ckptModal   = document.getElementById("ckpt-modal");
const openCkpt    = document.getElementById("open-ckpt-btn");
const loadCkptBtn = document.getElementById("load-ckpt-btn");

function openModal()  { ckptModal.classList.add("open"); }
function closeModal() { ckptModal.classList.remove("open"); }

openCkpt.addEventListener("click", openModal);
document.getElementById("close-ckpt").addEventListener("click",   closeModal);
document.getElementById("close-ckpt-2").addEventListener("click", closeModal);
ckptModal.addEventListener("click", e => { if (e.target === ckptModal) closeModal(); });
document.addEventListener("keydown", e => { if (e.key === "Escape") closeModal(); });

loadCkptBtn.addEventListener("click", async () => {
  const ckpt = ckptInput.value.trim();
  const cfg  = cfgInput.value.trim() || "configs/segformer_b2.yaml";
  if (!ckpt) { showToast("Enter a checkpoint path", "error"); return; }

  const orig = loadCkptBtn.innerHTML;
  loadCkptBtn.textContent = "Loading…";
  loadCkptBtn.disabled    = true;

  try {
    const res  = await fetch(`${API}/api/load_checkpoint`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checkpoint: ckpt, config: cfg }),
    });
    const data = await res.json();
    if (data.loaded) {
      showToast(`✓ Model loaded on ${data.device}`, "success");
      closeModal();
      refreshStatus();
    } else {
      showToast(data.error || "Load failed", "error");
    }
  } catch (err) {
    showToast("Request failed: " + err.message, "error");
  } finally {
    loadCkptBtn.innerHTML = orig;
    loadCkptBtn.disabled  = false;
  }
});

/* ── Init ───────────────────────────────────────────────────── */
refreshStatus();
setInterval(refreshStatus, 10000);
