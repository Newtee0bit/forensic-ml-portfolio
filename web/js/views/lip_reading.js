// Project 01: Read Lips — Signal & Filmstrip Inspector.

import { escHtml, predictLipReading } from "../api.js";

const LIP_MODELS = [
  { id: "lip_track2b", label: "MS-TCN 16-Spk (Track 2B Default)", badge: "MS-TCN 16-Spk" },
  { id: "multispeaker_aug", label: "10-Spk + Aug BiLSTM (Track 1A)", badge: "10-Spk + Aug" },
  { id: "3spk", label: "3-Spk Frozen Baseline", badge: "3-Spk Baseline" },
];

const LIP_DECODERS = [
  { id: "grid_grammar", label: "GRID Grammar Viterbi (Default)", badge: "GRID Viterbi" },
  { id: "beam10", label: "CTC Beam (w=10)", badge: "Beam w=10" },
  { id: "greedy", label: "CTC Greedy", badge: "Greedy" },
];

const LIP_REF_STATS = {
  lip_track2b: {
    grid_grammar: { wer: "49.08%", cer: "30.21%" },
    beam10: { wer: "56.75%", cer: "29.71%" },
    greedy: { wer: "56.83%", cer: "29.83%" },
  },
  multispeaker_aug: {
    grid_grammar: { wer: "63.00%", cer: "43.51%" },
    beam10: { wer: "79.67%", cer: "43.65%" },
    greedy: { wer: "80.83%", cer: "43.73%" },
  },
  "3spk": {
    grid_grammar: { wer: "70.42%", cer: "52.84%" },
    beam10: { wer: "90.67%", cer: "55.80%" },
    greedy: { wer: "91.83%", cer: "56.75%" },
  },
};

export async function renderLipReading(root) {
  let selectedFile = null;
  let selectedModel = LIP_MODELS[0];
  let selectedDecoder = LIP_DECODERS[0];
  let objectUrl = null;
  let showRoi = true;

  function refBadgeText() {
    const stat = LIP_REF_STATS[selectedModel.id]?.[selectedDecoder.id];
    return stat
      ? `s7/s8 Test: ${stat.wer} WER &bull; ${stat.cer} CER`
      : "Pilot checkpoint &bull; s7/s8 WER not benchmarked";
  }

  root.innerHTML = `
    <header class="page-header">
      <div>
        <p class="page-eyebrow">Project 01 &bull; Live Local CPU</p>
        <h1 class="page-title">Read Lips From Silent Video</h1>
        <p class="page-sub">
          Inspect silent speech motion with extracted 100&times;50 mouth-crop filmstrips and GRID Grammar Viterbi / CTC decoders.
        </p>
      </div>
      <div class="header-actions">
        <span class="pill pill-live" id="lip-ref-badge">${refBadgeText()}</span>
      </div>
    </header>

    <div class="ribbon">
      <div class="ribbon-selects">
        <div class="model-select-wrap">
          <label class="model-select-label" for="lip-model-select">Model</label>
          <div class="model-select-shell">
            <select id="lip-model-select" class="model-select" aria-label="Select lip reading model">
              ${LIP_MODELS.map(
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

        <div class="model-select-wrap">
          <label class="model-select-label" for="lip-decoder-select">Decoder</label>
          <div class="model-select-shell">
            <select id="lip-decoder-select" class="model-select" aria-label="Select decoding strategy">
              ${LIP_DECODERS.map(
                (d, i) => `<option value="${d.id}" ${i === 0 ? "selected" : ""}>${escHtml(d.label)}</option>`
              ).join("")}
            </select>
            <span class="model-select-chevron" aria-hidden="true">
              <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="5 8 10 13 15 8" />
              </svg>
            </span>
          </div>
        </div>
      </div>

      <div class="toggle-group">
        <label class="switch-label">
          <span>Show mouth ROI</span>
          <input class="switch-input" type="checkbox" id="toggle-roi" checked />
          <span class="switch-track"></span>
        </label>
      </div>
    </div>

    <div class="lab-split">
      <!-- Left Input Panel -->
      <section class="card">
        <div class="card-head">
          <h2 class="card-title">Input Clip</h2>
          <span class="pill pill-lime" id="lip-model-pill">MS-TCN 16-Spk &bull; GRID Viterbi</span>
        </div>

        <label class="dropzone" id="lip-dropzone">
          <input type="file" id="lip-file" accept="video/*,.mpg,.mpeg,.mp4,.webm,.mov,.avi" />
          <span class="dropzone-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <rect x="2" y="6" width="14" height="12" rx="2" />
              <path d="M16 10l6-3v10l-6-3" />
            </svg>
          </span>
          <strong>Drop silent video or click to browse</strong>
          <span>MP4, MPG, WebM, MOV, AVI &bull; max 25 MB</span>
        </label>

        <div class="capture-row">
          <label class="btn btn-sm" style="cursor:pointer;">
            <input type="file" id="lip-camera-file" accept="video/*" capture="user" hidden />
            Record Clip (Front Camera)
          </label>
        </div>

        <div style="margin-top:12px;">
          <label class="field-label" for="lip-ref">Optional Reference Text (CER / WER)</label>
          <input class="text-input" id="lip-ref" type="text" placeholder="e.g. set red by i zero again" />
        </div>

        <div class="action-row">
          <button class="btn btn-lime btn-block" id="lip-run" type="button" disabled>Decode Silent Video</button>
          <span class="timer-text" id="lip-timer"></span>
        </div>
        <div id="lip-error"></div>
      </section>

      <!-- Right Signal & Filmstrip Stage -->
      <section class="card" id="lip-stage">
        <div class="card-head">
          <h2 class="card-title">Signal &amp; Filmstrip Inspector</h2>
          <span class="pill" id="lip-stage-status">Awaiting Clip</span>
        </div>

        <video id="lip-preview" class="preview-media" style="margin-top:0;max-height:260px;" controls muted hidden></video>

        <div id="lip-output">
          <div class="empty-state">
            Upload or record a short frontal clip (2–5 seconds, well-lit), then press <strong>Decode Silent Video</strong> to inspect the mouth-crop filmstrip and transcript.
          </div>
        </div>

        <div class="caveat-card">
          <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3l10 18H2L12 3Z" />
            <line x1="12" y1="9" x2="12" y2="14" />
            <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
          </svg>
          <div>
            <span class="caveat-title">GRID Studio Caveat</span>
            <p>Trained on a controlled GRID corpus subset (6-word fixed grammar, studio lighting). Track 2B MS-TCN 16-spk unseen test (s7+s8, 200 clips): <strong>49.08% WER / 30.21% CER</strong> with GRID Viterbi (-42.75 pts WER vs baseline 3-spk greedy 91.83%). Educational demo only, never CCTV evidence.</p>
          </div>
        </div>
      </section>
    </div>
  `;

  const fileInput = root.querySelector("#lip-file");
  const cameraFileInput = root.querySelector("#lip-camera-file");
  const dropzone = root.querySelector("#lip-dropzone");
  const preview = root.querySelector("#lip-preview");
  const runBtn = root.querySelector("#lip-run");
  const refInput = root.querySelector("#lip-ref");
  const errBox = root.querySelector("#lip-error");
  const outBox = root.querySelector("#lip-output");
  const timerEl = root.querySelector("#lip-timer");
  const modelPill = root.querySelector("#lip-model-pill");
  const stageStatus = root.querySelector("#lip-stage-status");

  function selectFile(file) {
    if (!file) return;
    selectedFile = file;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    preview.src = objectUrl;
    preview.hidden = false;
    runBtn.disabled = false;
    stageStatus.textContent = "Clip Loaded";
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

  const modelSelect = root.querySelector("#lip-model-select");
  const decoderSelect = root.querySelector("#lip-decoder-select");
  const refBadge = root.querySelector("#lip-ref-badge");

  function syncLipSelection() {
    modelPill.textContent = `${selectedModel.badge} • ${selectedDecoder.badge}`;
    if (refBadge) refBadge.innerHTML = refBadgeText();
  }

  modelSelect.addEventListener("change", () => {
    selectedModel = LIP_MODELS.find((m) => m.id === modelSelect.value) || LIP_MODELS[0];
    syncLipSelection();
  });

  decoderSelect.addEventListener("change", () => {
    selectedDecoder = LIP_DECODERS.find((d) => d.id === decoderSelect.value) || LIP_DECODERS[0];
    syncLipSelection();
  });

  root.querySelector("#toggle-roi").addEventListener("change", (e) => {
    showRoi = e.target.checked;
    const strip = root.querySelector("#lip-filmstrip-wrap");
    if (strip) strip.hidden = !showRoi;
  });

  runBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    errBox.innerHTML = "";
    runBtn.disabled = true;
    runBtn.innerHTML = `<span class="spinner"></span> Decoding...`;
    const started = performance.now();
    const tick = setInterval(() => {
      timerEl.textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
    }, 100);

    try {
      const data = await predictLipReading(selectedFile, selectedModel.id, selectedDecoder.id, refInput.value);
      stageStatus.textContent = `${Math.round(data.inference_ms)} ms • ${data.device.toUpperCase()}`;
      stageStatus.className = "pill pill-live";

      const metricsHtml =
        data.cer !== null && data.wer !== null
          ? `<div class="kpi-grid">
               <div class="kpi-tile"><span class="kpi-label">CER</span><span class="kpi-value" style="color:var(--lime);">${data.cer.toFixed(1)}%</span></div>
               <div class="kpi-tile"><span class="kpi-label">WER</span><span class="kpi-value">${data.wer.toFixed(1)}%</span></div>
               <div class="kpi-tile"><span class="kpi-label">Frames</span><span class="kpi-value">${data.mouth_frames}/${data.total_frames}</span></div>
             </div>`
          : `<div class="kpi-grid">
               <div class="kpi-tile"><span class="kpi-label">Mouth Frames</span><span class="kpi-value">${data.mouth_frames}/${data.total_frames}</span></div>
               <div class="kpi-tile"><span class="kpi-label">Detect Rate</span><span class="kpi-value" style="color:var(--emerald);">${(data.detection_rate * 100).toFixed(1)}%</span></div>
               <div class="kpi-tile"><span class="kpi-label">Device</span><span class="kpi-value">${escHtml(data.device.toUpperCase())}</span></div>
             </div>`;

      const filmstrip = data.crop_previews
        .map((src, i) => `<img src="${src}" alt="Mouth crop frame ${i + 1}" />`)
        .join("");

      outBox.innerHTML = `
        <div class="transcript-box">
          <span class="transcript-label">Decoded Transcript &bull; ${escHtml(data.model_name || data.model_file)} (${escHtml(data.decoder)})</span>
          <div class="transcript-text">${escHtml(data.prediction || "(empty output)")}</div>
        </div>
        ${metricsHtml}
        <div id="lip-filmstrip-wrap" ${showRoi ? "" : "hidden"}>
          <span class="field-label">Mouth-Crop Filmstrip (100&times;50 Grayscale ROI)</span>
          <div class="filmstrip">${filmstrip}</div>
        </div>
      `;
    } catch (err) {
      errBox.innerHTML = `<div class="error-box">${escHtml(err.message)}</div>`;
    } finally {
      clearInterval(tick);
      runBtn.disabled = false;
      runBtn.textContent = "Decode Silent Video";
    }
  });
}
