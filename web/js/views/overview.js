// Overview view: Focused Operations Command Center showing the 2 live Forensic ML models.

import { escHtml, fetchJson, fetchModels } from "../api.js";

export async function renderOverview(root, ctx = {}) {
  root.innerHTML = `<div class="empty-state">Loading command center...</div>`;
  let models = [];
  let roadmap = { core_rules: [] };
  try {
    [models, roadmap] = await Promise.all([
      fetchModels(),
      fetchJson("data/suite_roadmap.json"),
    ]);
  } catch (err) {
    root.innerHTML = `<div class="error-box">Could not load suite metadata: ${escHtml(err.message)}</div>`;
    return;
  }

  const liveModels = models.filter((m) => m.status === "live");
  const backendLabel = ctx.health?.status === "ok" ? "Local CPU Ready" : ctx.health ? "Partial" : "API Offline";

  root.innerHTML = `
    <header class="page-header">
      <div>
        <p class="page-eyebrow">Command Center &bull; Forensic ML Lab</p>
        <h1 class="page-title">Operations Dashboard</h1>
        <p class="page-sub">
          Two live local CPU models for silent-video lip reading and calibrated photo geolocation. Outputs are investigative leads, never standalone proof.
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-lime" href="#/geolocation">Open 02 Geolocation</a>
        <a class="btn" href="#/lip-reading">Open 01 Read Lips</a>
      </div>
    </header>

    <section class="fleet-stats" aria-label="Live model summary metrics">
      <div class="stat-card">
        <span class="stat-label">Live Models</span>
        <span class="stat-value" style="color:var(--lime);">${liveModels.length}</span>
        <span class="stat-sub">${escHtml(backendLabel)}</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">01 Read Lips (MS-TCN 16-Spk)</span>
        <span class="stat-value">49.08%</span>
        <span class="stat-sub">WER (-42.75 pts vs baseline) &bull; CER 30.21%</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">02 Geolocation (L/14 Geodesic)</span>
        <span class="stat-value">48.69%</span>
        <span class="stat-sub">Geoscore 2,562.28 &bull; Median 816.51 km</span>
      </div>
      <div class="stat-card">
        <span class="stat-label">02 Calibration (B/32)</span>
        <span class="stat-value">2.61%</span>
        <span class="stat-sub">Country ECE (10.45% &rarr; 2.61%) &bull; T=1.191</span>
      </div>
    </section>

    <section class="fleet-grid" aria-label="Live projects">
      ${liveModels
        .map(
          (m) => `
            <article class="project-card is-live">
              <div class="card-head" style="margin-bottom:0;">
                <span class="card-kicker">PROJECT 0${m.number}</span>
                <span class="pill pill-live">${m.available ? "LIVE CPU" : "WEIGHTS MISSING"}</span>
              </div>
              <h3>${escHtml(m.name)}</h3>
              <p>${escHtml(m.task)}</p>
              <div class="project-meta">
                ${escHtml(m.metrics_summary)}
              </div>
              <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:auto;">
                <span style="font-size:11.5px;color:var(--muted-2);">${escHtml(m.model_summary)}</span>
                <a class="btn btn-sm btn-lime" href="${escHtml(m.route)}">Launch Lab</a>
              </div>
            </article>`
        )
        .join("")}
    </section>

    <section class="rules-strip" aria-label="Core Forensic ML Principles">
      ${roadmap.core_rules
        .map(
          (r, i) => `
          <article class="card">
            <span class="card-kicker" style="color:var(--lime);">RULE 0${i + 1}</span>
            <h3 style="margin:4px 0 4px;font-size:14px;color:var(--text-strong);">${escHtml(r.title)}</h3>
            <p style="margin:0;font-size:12.5px;color:var(--muted);">${escHtml(r.detail)}</p>
          </article>`
        )
        .join("")}
    </section>
  `;
}
