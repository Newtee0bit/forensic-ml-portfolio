// Project 02: Photo Geolocation — Haulix-Style 3D Globe Command View.

import { escHtml, predictGeolocation } from "../api.js";
import { GlobeCanvas } from "../components/globe_canvas.js";

const GEO_MODELS = [
  { id: "geomlp_spherical", label: "ViT-B/32 Spherical (Default, ~161 ms)", badge: "ViT-B/32 Spherical" },
  { id: "geomlp_vitl14", label: "ViT-L/14 Geodesic tau=75 km (Lazy, ~2s CPU)", badge: "ViT-L/14 Geodesic" },
  { id: "geomlp_top1", label: "ViT-B/32 Top-1 Cell (Ablation)", badge: "ViT-B/32 Top-1" },
  { id: "majority_baseline", label: "Majority-Cell Baseline", badge: "Majority Baseline" },
];

async function stripExifToJpeg(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 1280 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Canvas export failed"))), "image/jpeg", 0.94);
  });
}

export async function renderGeolocation(root) {
  let selectedFile = null;
  let selectedModel = "geomlp_spherical";
  let objectUrl = null;
  let webcamStream = null;
  let lastResult = null;
  let showRadius = true;
  let showTop5 = true;

  root.innerHTML = `
    <header class="page-header">
      <div>
        <p class="page-eyebrow">Project 02 &bull; Live Local CPU</p>
        <h1 class="page-title">Photo Geolocation</h1>
        <p class="page-sub">
          Upload or snap a street photo to locate it on the tactical map with offline country probabilities and top-5 spherical cells.
        </p>
      </div>
      <div class="header-actions">
        <span class="pill pill-live">EXIF Stripped Locally</span>
      </div>
    </header>

    <div class="ribbon">
      <div class="model-select-wrap">
        <label class="model-select-label" for="geo-model-select">Model</label>
        <div class="model-select-shell">
          <select id="geo-model-select" class="model-select" aria-label="Select geolocation model">
            ${GEO_MODELS.map(
              (m, i) => `<option value="${m.id}" ${i === 0 ? "selected" : ""}>${escHtml(m.label)}</option>`
            ).join("")}
          </select>
          <span class="model-select-chevron" aria-hidden="true">
            <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="5 8 10 13 15 8" />
            </svg>
          </span>
        </div>
      </div>

      <div class="toggle-group">
        <label class="switch-label">
          <span>Show 500km radius</span>
          <input class="switch-input" type="checkbox" id="toggle-radius" checked />
          <span class="switch-track"></span>
        </label>
        <label class="switch-label">
          <span>Show top-5 cells</span>
          <input class="switch-input" type="checkbox" id="toggle-top5" checked />
          <span class="switch-track"></span>
        </label>
      </div>
    </div>

    <!-- Haulix Full-Canvas 3D Globe Command Stage -->
    <div class="geo-stage">
      <div class="geo-map-layer" id="geo-map-layer"></div>

      <div class="geo-compass" aria-hidden="true">
        <svg viewBox="0 0 64 64" width="60" height="60" fill="none">
          <circle cx="32" cy="32" r="29" fill="rgba(11,12,14,0.88)" stroke="rgba(255,255,255,0.16)" stroke-width="1.2" />
          <circle cx="32" cy="32" r="23" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="0.9" stroke-dasharray="2 3" />
          <polygon points="32,16 35.5,30 28.5,30" fill="#D4FF3F" />
          <polygon points="32,48 35.5,34 28.5,34" fill="rgba(255,255,255,0.32)" />
          <circle cx="32" cy="32" r="2.2" fill="#0B0C0E" stroke="rgba(255,255,255,0.45)" stroke-width="0.9" />
          <text x="32" y="13" text-anchor="middle" font-family="JetBrains Mono,Consolas,monospace" font-size="8.5" font-weight="700" fill="#D4FF3F">N</text>
          <text x="32" y="57.5" text-anchor="middle" font-family="JetBrains Mono,Consolas,monospace" font-size="7.5" font-weight="600" fill="#9CA3AF">S</text>
          <text x="53.5" y="34.5" text-anchor="middle" font-family="JetBrains Mono,Consolas,monospace" font-size="7.5" font-weight="600" fill="#9CA3AF">E</text>
          <text x="10.5" y="34.5" text-anchor="middle" font-family="JetBrains Mono,Consolas,monospace" font-size="7.5" font-weight="600" fill="#9CA3AF">W</text>
        </svg>
      </div>

      <!-- Left Docked Glass Control Card -->
      <section class="glass-card geo-dock" aria-label="Photo upload and model controls">
        <div class="card-head">
          <h2 class="card-title">Input Photo</h2>
          <span class="pill pill-lime" id="geo-model-pill">ViT-B/32 Spherical</span>
        </div>

        <div class="inline-notice" id="geo-vitl14-notice" hidden>
          First use downloads ~1.71 GB OpenCLIP ViT-L/14 backbone and runs ~2s on CPU. Loaded lazily on demand.
        </div>

        <label class="dropzone" id="geo-dropzone">
          <input type="file" id="geo-file" accept="image/jpeg,image/png,image/webp" />
          <span class="dropzone-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 16V4M7 9l5-5 5 5" />
              <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
            </svg>
          </span>
          <strong>Drop photo or click to browse</strong>
          <span>JPEG, PNG, WebP &bull; max 10 MB</span>
        </label>

        <div class="capture-row">
          <label class="btn btn-sm" style="cursor:pointer;">
            <input type="file" id="geo-camera-file" accept="image/*" capture="environment" hidden />
            Take Photo
          </label>
          <button class="btn btn-sm" id="geo-webcam-open" type="button">Live Webcam</button>
        </div>

        <img id="geo-preview" class="preview-media" alt="Selected street photo preview" hidden />

        <div style="margin-top:12px;">
          <label class="field-label" for="geo-radius">Spherical Radius (km)</label>
          <input class="text-input" id="geo-radius" type="number" min="50" max="5000" step="50" value="500" />
        </div>

        <div class="action-row">
          <button class="btn btn-lime btn-block" id="geo-run" type="button" disabled>Run Prediction</button>
          <span class="timer-text" id="geo-timer"></span>
        </div>
        <div id="geo-error"></div>
      </section>

      <!-- Center Map Breathing Room (shows tactical map clearly on desktop) -->
      <div class="geo-dock-spacer">
        <div class="geo-map-hud" id="geo-map-hud">
          <span class="t-dot t-dot-lime"></span>
          <span>Drag globe to rotate &bull; 1,000 spherical cells</span>
        </div>
      </div>

      <!-- Right Docked Glass Inspector Card -->
      <section class="glass-card geo-dock" id="geo-output" aria-label="Geolocation prediction inspector">
        <div class="card-head">
          <h2 class="card-title">Prediction Inspector</h2>
          <span class="pill">Idle</span>
        </div>
        <div class="empty-state">
          Upload or snap a street photo, then press <strong>Run Prediction</strong> to inspect coordinates, country probabilities, and top-5 cells.
        </div>
        <div class="caveat-card">
          <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3l10 18H2L12 3Z" />
            <line x1="12" y1="9" x2="12" y2="14" />
            <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
          </svg>
          <div>
            <span class="caveat-title">Calibrated Selective Prediction</span>
            <p>ViT-B/32 default is temperature-scaled (T=1.191, country ECE 2.61%) with entropy abstention. Optional ViT-L/14 Geodesic (tau=75 km) reaches 48.69% country acc (2,562.28 Geoscore, 816.51 km median). Never treat a pin as standalone proof.</p>
          </div>
        </div>
      </section>
    </div>

    <!-- Webcam Modal -->
    <div class="modal-backdrop" id="geo-webcam-modal" hidden role="dialog" aria-modal="true" aria-labelledby="geo-webcam-title">
      <div class="modal-card">
        <div class="card-head">
          <h3 class="card-title" id="geo-webcam-title">Capture Photo from Webcam</h3>
          <button class="btn btn-sm" id="geo-webcam-close" type="button">Close</button>
        </div>
        <video class="webcam-video" id="geo-webcam-video" autoplay playsinline muted></video>
        <div id="geo-webcam-error"></div>
        <div class="action-row" style="justify-content:flex-end;">
          <button class="btn btn-lime" id="geo-webcam-snap" type="button">Snap Photo</button>
        </div>
      </div>
    </div>
  `;

  const mapLayer = root.querySelector("#geo-map-layer");
  const mapHud = root.querySelector("#geo-map-hud");
  const modelPill = root.querySelector("#geo-model-pill");
  const fileInput = root.querySelector("#geo-file");
  const cameraFileInput = root.querySelector("#geo-camera-file");
  const dropzone = root.querySelector("#geo-dropzone");
  const preview = root.querySelector("#geo-preview");
  const radiusInput = root.querySelector("#geo-radius");
  const runBtn = root.querySelector("#geo-run");
  const errBox = root.querySelector("#geo-error");
  const outBox = root.querySelector("#geo-output");
  const timerEl = root.querySelector("#geo-timer");

  const webcamOpen = root.querySelector("#geo-webcam-open");
  const webcamModal = root.querySelector("#geo-webcam-modal");
  const webcamVideo = root.querySelector("#geo-webcam-video");
  const webcamSnap = root.querySelector("#geo-webcam-snap");
  const webcamClose = root.querySelector("#geo-webcam-close");
  const webcamErr = root.querySelector("#geo-webcam-error");

  const globe = new GlobeCanvas(mapLayer);

  function redrawMap({ flyToTarget = false } = {}) {
    if (lastResult) {
      globe.update(
        {
          lat: lastResult.lat,
          lon: lastResult.lon,
          topK: lastResult.top_k,
          radiusKm: lastResult.radius_km || Number(radiusInput.value) || 500,
          showRadius,
          showTop5,
          hasPrediction: true,
        },
        { flyToTarget }
      );
      mapHud.innerHTML = `<span class="t-dot t-dot-lime"></span><span>${escHtml(lastResult.top_country)} &bull; ${lastResult.lat.toFixed(3)}, ${lastResult.lon.toFixed(3)}</span>`;
    } else {
      globe.update({ hasPrediction: false, showRadius, showTop5 });
    }
  }

  function stopWebcam() {
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    webcamVideo.srcObject = null;
    webcamModal.hidden = true;
  }

  function selectFile(file) {
    if (!file) return;
    selectedFile = file;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    preview.src = objectUrl;
    preview.hidden = false;
    runBtn.disabled = false;
    errBox.innerHTML = "";
  }

  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
  cameraFileInput.addEventListener("change", () => selectFile(cameraFileInput.files[0]));
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("is-dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    selectFile(e.dataTransfer.files[0]);
  });

  const modelSelect = root.querySelector("#geo-model-select");
  const vitl14Notice = root.querySelector("#geo-vitl14-notice");
  modelSelect.addEventListener("change", () => {
    selectedModel = modelSelect.value;
    const meta = GEO_MODELS.find((m) => m.id === selectedModel);
    modelPill.textContent = meta ? meta.badge : selectedModel;
    radiusInput.disabled = selectedModel !== "geomlp_spherical" && selectedModel !== "geomlp_vitl14";
    if (vitl14Notice) vitl14Notice.hidden = selectedModel !== "geomlp_vitl14";
  });

  root.querySelector("#toggle-radius").addEventListener("change", (e) => {
    showRadius = e.target.checked;
    redrawMap();
  });
  root.querySelector("#toggle-top5").addEventListener("change", (e) => {
    showTop5 = e.target.checked;
    redrawMap();
  });

  webcamOpen.addEventListener("click", async () => {
    webcamErr.innerHTML = "";
    webcamSnap.disabled = true;
    webcamModal.hidden = false;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      webcamErr.innerHTML = `<div class="error-box">Live webcam is unavailable here (requires localhost/HTTPS). Use Upload or Take Photo instead.</div>`;
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      webcamVideo.srcObject = webcamStream;
      webcamSnap.disabled = false;
    } catch (err) {
      webcamErr.innerHTML = `<div class="error-box">Camera permission denied (${escHtml(err.message)}).</div>`;
    }
  });

  webcamClose.addEventListener("click", stopWebcam);
  webcamModal.addEventListener("click", (e) => { if (e.target === webcamModal) stopWebcam(); });

  webcamSnap.addEventListener("click", () => {
    if (!webcamVideo.videoWidth || !webcamVideo.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = webcamVideo.videoWidth;
    canvas.height = webcamVideo.videoHeight;
    canvas.getContext("2d").drawImage(webcamVideo, 0, 0);
    canvas.toBlob((blob) => {
      if (blob) selectFile(new File([blob], "webcam-capture.jpg", { type: "image/jpeg" }));
      stopWebcam();
    }, "image/jpeg", 0.94);
  });

  runBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    errBox.innerHTML = "";
    runBtn.disabled = true;
    runBtn.innerHTML = `<span class="spinner"></span> Running...`;
    const started = performance.now();
    const tick = setInterval(() => {
      timerEl.textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
    }, 100);

    try {
      const stripped = await stripExifToJpeg(selectedFile);
      const radiusKm = Number(radiusInput.value) || 500;
      const data = await predictGeolocation(stripped, 5, radiusKm, selectedModel);
      lastResult = data;
      redrawMap({ flyToTarget: true });

      const topProb = data.calibrated_country_probability ?? data.country_probs?.[0]?.probability ?? 0;
      const isAbstained = Boolean(data.abstained);
      const hasCal = data.norm_entropy_conf !== null && data.norm_entropy_conf !== undefined && data.abstention_threshold !== null && data.abstention_threshold !== undefined;
      const abstainCardHtml = isAbstained
        ? `<div class="caveat-card caveat-abstain" style="margin-top:0;margin-bottom:10px;">
            <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M12 3l10 18H2L12 3Z" />
              <line x1="12" y1="9" x2="12" y2="14" />
              <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
            </svg>
            <div>
              <span class="caveat-title">${escHtml(data.abstention_label || "Low Confidence / Abstain — High Entropy")}</span>
              <p>${hasCal ? `Entropy conf ${(data.norm_entropy_conf * 100).toFixed(1)}% is below threshold ${(data.abstention_threshold * 100).toFixed(1)}% (H=${Number(data.entropy || 0).toFixed(2)}). Top candidate cells remain inspectable below.` : "Non-learned baseline output shown for educational contrast only."}</p>
            </div>
          </div>`
        : "";
      const calMetaHtml = hasCal
        ? `<div style="font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:8px;display:flex;flex-wrap:wrap;gap:6px 12px;">
             <span>T=${Number(data.temperature || 1).toFixed(3)}</span>
             <span>H=${Number(data.entropy || 0).toFixed(2)}</span>
             <span>Conf=${(data.norm_entropy_conf * 100).toFixed(1)}% / ${(data.abstention_threshold * 100).toFixed(1)}%</span>
             <span class="${isAbstained ? "text-amber" : "text-emerald"}">${isAbstained ? "ABSTAIN" : "ACCEPTED"}</span>
           </div>`
        : "";

      const barsHtml = data.country_probs
        .map(
          (c) => `
          <div class="bar-row">
            <span class="bar-code">${escHtml(c.country)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, c.probability * 100).toFixed(1)}%;"></div></div>
            <span class="bar-pct">${(c.probability * 100).toFixed(1)}%</span>
          </div>`
        )
        .join("");

      const rowsHtml = data.top_k
        .map(
          (c) => `
          <tr class="row-clickable ${c.included_in_average ? "row-highlight" : ""}" data-cell-lat="${c.lat}" data-cell-lon="${c.lon}" data-cell-country="${escHtml(c.country)}" data-cell-rank="${c.rank}" title="Click to fly globe to #${c.rank} ${escHtml(c.country)}">
            <td>#${c.rank}</td>
            <td><strong>${escHtml(c.country)}</strong></td>
            <td>${(c.probability * 100).toFixed(1)}%</td>
            <td>${c.distance_from_top_km.toFixed(0)} km</td>
          </tr>`
        )
        .join("");

      outBox.innerHTML = `
        <div class="card-head">
          <div>
            <span class="card-kicker" style="color:var(--lime);">${escHtml(data.architecture)}</span>
            <h2 class="card-title">${escHtml(data.top_country)} &bull; #${data.top_cell}</h2>
          </div>
          <span class="pill ${isAbstained ? "pill-amber" : "pill-live"}">${Math.round(data.inference_ms)} ms</span>
        </div>

        ${abstainCardHtml}

        <div class="kpi-grid">
          <div class="kpi-tile"><span class="kpi-label">Country</span><span class="kpi-value">${escHtml(data.top_country)}</span></div>
          <div class="kpi-tile"><span class="kpi-label">Cal. Prob</span><span class="kpi-value" style="color:var(--lime);">${(topProb * 100).toFixed(1)}%</span></div>
          <div class="kpi-tile"><span class="kpi-label">Radius</span><span class="kpi-value">${Math.round(data.radius_km)} km</span></div>
        </div>

        ${calMetaHtml}

        <div style="font-family:var(--mono);font-size:11.5px;color:var(--muted);margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>GPS ${data.lat.toFixed(3)}, ${data.lon.toFixed(3)}</span>
          <a class="pill pill-lime" href="${escHtml(data.maps_url)}" target="_blank" rel="noopener noreferrer">Google Maps</a>
        </div>

        <span class="field-label">Country Probabilities</span>
        <div class="bar-list">${barsHtml}</div>

        <div style="margin-top:12px;">
          <span class="field-label">Top-5 Geo-Cells</span>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Rank</th><th>ISO</th><th>Prob</th><th>Dist</th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>

        <div class="caveat-card">
          <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3l10 18H2L12 3Z" />
            <line x1="12" y1="9" x2="12" y2="14" />
            <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
          </svg>
          <div>
            <span class="caveat-title">Forensic Caveat</span>
            <p>${escHtml(data.warning)}</p>
          </div>
        </div>
      `;

      outBox.querySelectorAll("tr[data-cell-lat]").forEach((row) => {
        row.addEventListener("click", () => {
          const tLat = Number(row.getAttribute("data-cell-lat"));
          const tLon = Number(row.getAttribute("data-cell-lon"));
          const tCountry = row.getAttribute("data-cell-country");
          const tRank = row.getAttribute("data-cell-rank");
          if (Number.isFinite(tLat) && Number.isFinite(tLon)) {
            globe.flyTo(tLat, tLon);
            mapHud.innerHTML = `<span class="t-dot t-dot-lime"></span><span>#${escHtml(tRank)} ${escHtml(tCountry)} &bull; ${tLat.toFixed(3)}, ${tLon.toFixed(3)}</span>`;
          }
        });
      });
    } catch (err) {
      errBox.innerHTML = `<div class="error-box">${escHtml(err.message)}</div>`;
    } finally {
      clearInterval(tick);
      runBtn.disabled = false;
      runBtn.textContent = "Run Prediction";
    }
  });

  return () => {
    stopWebcam();
    globe.destroy();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  };
}
