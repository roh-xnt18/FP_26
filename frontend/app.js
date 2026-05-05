/* ─────────────────────────────────────────────────────────────
   app.js  —  SatSeg AI Frontend Logic
   ───────────────────────────────────────────────────────────── */

const API = "";   // same origin

/* ── DOM refs ──────────────────────────────────────────────── */
const uploadZone    = document.getElementById("upload-zone");
const fileInput     = document.getElementById("file-input");
const previewWrap   = document.getElementById("preview-wrap");
const previewImg    = document.getElementById("preview-img");
const previewInfo   = document.getElementById("preview-info");
const predictBtn    = document.getElementById("predict-btn");
const btnSpinner    = document.getElementById("btn-spinner");
const btnLabel      = document.getElementById("btn-label");
const statusPill    = document.getElementById("status-pill");
const progressBar   = document.getElementById("progress-bar");
const toast         = document.getElementById("toast");
const resultsPanel  = document.getElementById("results-panel");
const placeholder   = document.getElementById("results-placeholder");
const resultsContent= document.getElementById("results-content");

// Inference options
const ttaToggle     = document.getElementById("tta-toggle");
const swToggle      = document.getElementById("sw-toggle");
const patchSlider   = document.getElementById("patch-slider");
const patchVal      = document.getElementById("patch-val");
const overlapSlider = document.getElementById("overlap-slider");
const overlapVal    = document.getElementById("overlap-val");

// Checkpoint modal
const ckptInput     = document.getElementById("ckpt-input");
const cfgInput      = document.getElementById("cfg-input");

let currentFile = null;

/* ── Toast ─────────────────────────────────────────────────── */
let toastTimer;
function showToast(msg, type = "info") {
  toast.textContent = msg;
  toast.className = `show ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 4000);
}

/* ── Progress ───────────────────────────────────────────────── */
function setProgress(pct) {
  progressBar.style.width = pct + "%";
  if (pct >= 100) setTimeout(() => { progressBar.style.width = "0%"; }, 600);
}

/* ── Status pill ────────────────────────────────────────────── */
async function refreshStatus() {
  try {
    const r = await fetch(`${API}/api/status`);
    const d = await r.json();
    if (d.loaded) {
      statusPill.className = "status-pill loaded";
      statusPill.innerHTML = `<span class="status-dot"></span>${d.model_name.toUpperCase()} · ${d.device}`;
    } else {
      statusPill.className = "status-pill unloaded";
      statusPill.innerHTML = `<span class="status-dot"></span>No model loaded`;
    }
  } catch {
    statusPill.className = "status-pill unloaded";
    statusPill.innerHTML = `<span class="status-dot"></span>Server offline`;
  }
}

/* ── Drag-and-drop upload ───────────────────────────────────── */
uploadZone.addEventListener("click", () => fileInput.click());

uploadZone.addEventListener("dragover", e => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(f) {
  const allowed = ["image/jpeg", "image/png", "image/tiff", "image/tif"];
  // tif mime is inconsistent across browsers, also check extension
  const ext = f.name.split(".").pop().toLowerCase();
  if (!allowed.includes(f.type) && !["jpg","jpeg","png","tif","tiff"].includes(ext)) {
    showToast("Unsupported file type. Use JPG, PNG or TIF.", "error");
    return;
  }
  currentFile = f;
  const url = URL.createObjectURL(f);
  previewImg.src = url;
  const kb = (f.size / 1024).toFixed(1);
  previewInfo.textContent = `${f.name} · ${kb} KB`;
  previewWrap.style.display = "block";
  predictBtn.disabled = false;
  // reset results
  placeholder.style.display = "flex";
  resultsContent.style.display = "none";
}

document.getElementById("preview-remove").addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  previewWrap.style.display = "none";
  predictBtn.disabled = true;
});

/* ── Range sliders ──────────────────────────────────────────── */
patchSlider.addEventListener("input", () => patchVal.textContent = patchSlider.value);
overlapSlider.addEventListener("input", () => overlapVal.textContent = parseFloat(overlapSlider.value).toFixed(1));

/* ── Tab switching ──────────────────────────────────────────── */
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

/* ── Predict ────────────────────────────────────────────────── */
predictBtn.addEventListener("click", runPredict);

async function runPredict() {
  if (!currentFile) return;

  // UI loading state
  predictBtn.disabled = true;
  btnSpinner.style.display = "block";
  btnLabel.textContent = "Analysing…";
  setProgress(15);

  try {
    const fd = new FormData();
    fd.append("image", currentFile);
    fd.append("tta", ttaToggle.checked);
    fd.append("sliding_window", swToggle.checked);
    fd.append("patch_size", patchSlider.value);
    fd.append("overlap", overlapSlider.value);

    setProgress(35);
    const res = await fetch(`${API}/api/predict`, { method: "POST", body: fd });
    setProgress(80);

    const data = await res.json();

    if (!res.ok) {
      showToast(data.error || "Inference failed", "error");
      return;
    }

    setProgress(100);
    renderResults(data);
    showToast(`Done in ${data.inference_time_s}s 🎉`, "success");

  } catch (err) {
    showToast("Network error: " + err.message, "error");
    setProgress(0);
  } finally {
    predictBtn.disabled = false;
    btnSpinner.style.display = "none";
    btnLabel.textContent = "Run Segmentation";
  }
}

/* ── Render Results ─────────────────────────────────────────── */
function renderResults(data) {
  placeholder.style.display = "none";
  resultsContent.style.display = "block";

  // Stats chips
  document.getElementById("stat-time").textContent = data.inference_time_s + "s";
  document.getElementById("stat-size").textContent = `${data.image_size[0]}×${data.image_size[1]}`;
  document.getElementById("stat-tta").textContent  = data.used_tta ? "ON" : "OFF";
  document.getElementById("stat-sw").textContent   = data.used_sliding_window ? "ON" : "OFF";
  document.getElementById("stat-file").textContent = data.filename;

  // Grid image (add cache-bust)
  const ts = Date.now();
  document.getElementById("grid-img").src    = data.grid_url + "?t=" + ts;
  document.getElementById("heatmap-img").src = data.heatmap_url + "?t=" + ts;

  // Class legend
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
        <div class="class-pct">${cls.percent}% · ${(cls.pixels/1e3).toFixed(1)}K px</div>
        <div class="class-bar-wrap">
          <div class="class-bar" style="width:${cls.percent}%;background:rgb(${r},${g},${b})"></div>
        </div>
      </div>`;
    grid.appendChild(card);
  });

  // Switch to first tab
  document.querySelector('.tab-btn[data-tab="tab-grid"]').click();
}

/* ── Checkpoint Modal ───────────────────────────────────────── */
const ckptModal  = document.getElementById("ckpt-modal");
const openCkpt   = document.getElementById("open-ckpt-btn");
const closeCkpt  = document.getElementById("close-ckpt");
const loadCkptBtn= document.getElementById("load-ckpt-btn");

openCkpt.addEventListener("click",  () => ckptModal.classList.add("open"));
closeCkpt.addEventListener("click", () => ckptModal.classList.remove("open"));
ckptModal.addEventListener("click", e => { if (e.target === ckptModal) ckptModal.classList.remove("open"); });

loadCkptBtn.addEventListener("click", async () => {
  const ckpt = ckptInput.value.trim();
  const cfg  = cfgInput.value.trim() || "configs/segformer_b2.yaml";
  if (!ckpt) { showToast("Enter a checkpoint path", "error"); return; }

  loadCkptBtn.textContent = "Loading…";
  loadCkptBtn.disabled = true;

  try {
    const res  = await fetch(`${API}/api/load_checkpoint`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checkpoint: ckpt, config: cfg }),
    });
    const data = await res.json();
    if (data.loaded) {
      showToast(`Model loaded on ${data.device} ✓`, "success");
      ckptModal.classList.remove("open");
      refreshStatus();
    } else {
      showToast(data.error || "Load failed", "error");
    }
  } catch (err) {
    showToast("Request failed: " + err.message, "error");
  } finally {
    loadCkptBtn.textContent = "Load";
    loadCkptBtn.disabled = false;
  }
});

/* ── Init ───────────────────────────────────────────────────── */
refreshStatus();
setInterval(refreshStatus, 10000);   // poll every 10 s
