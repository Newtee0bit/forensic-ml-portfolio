// Suite Roadmap view: Projects 3-5 blueprints in Haulix matte-carbon styling.

import { escHtml, fetchJson } from "../api.js";

export async function renderRoadmap(root) {
  root.innerHTML = `<div class="empty-state">Loading roadmap blueprints...</div>`;
  let data;
  try {
    data = await fetchJson("data/suite_roadmap.json");
  } catch (err) {
    root.innerHTML = `<div class="error-box">Could not load suite roadmap: ${escHtml(err.message)}</div>`;
    return;
  }

  root.innerHTML = `
    <header class="page-header">
      <div>
        <p class="page-eyebrow">Suite Roadmap &bull; Projects 03–05</p>
        <h1 class="page-title">Planned Forensic Modules</h1>
        <p class="page-sub">
          Scoped blueprints from <em>${escHtml(data.source)}</em> with API endpoint slots ready to plug into this command center.
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-sm" href="#/">Back to Overview</a>
      </div>
    </header>

    <div class="roadmap-grid">
      ${data.planned_projects
        .map(
          (p) => `
          <article class="card">
            <div class="card-head">
              <span class="card-kicker" style="color:var(--lime);">PROJECT 0${p.number}</span>
              <span class="pill pill-planned">SLOT &bull; ${escHtml(p.endpoint)}</span>
            </div>
            <h2 style="margin:0 0 4px;font-size:18px;color:var(--text-strong);">${escHtml(p.title)}</h2>
            <p style="margin:0 0 12px;color:var(--muted);font-size:13px;">${escHtml(p.task)}</p>

            <div class="table-wrap">
              <table>
                <tbody>
                  <tr><th style="width:160px;">Model</th><td style="white-space:normal;">${escHtml(p.model)}</td></tr>
                  <tr><th>Dataset</th><td style="white-space:normal;"><a href="${escHtml(p.dataset.url)}" target="_blank" rel="noopener noreferrer" style="color:var(--lime);text-decoration:underline;">${escHtml(p.dataset.name)}</a> &mdash; ${escHtml(p.dataset.size)}</td></tr>
                  <tr><th>License</th><td style="white-space:normal;">${escHtml(p.dataset.license)}</td></tr>
                  <tr><th>Target Metric</th><td style="white-space:normal;">${escHtml(p.metric)}</td></tr>
                </tbody>
              </table>
            </div>

            <div style="margin-top:12px;">
              <span class="field-label">Build Checklist</span>
              <ol style="margin:0;padding-left:18px;font-size:12.5px;color:#d1d5db;">
                ${p.build_steps.map((s) => `<li style="margin-bottom:3px;">${escHtml(s)}</li>`).join("")}
              </ol>
            </div>

            <div class="caveat-card">
              <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M12 3l10 18H2L12 3Z" />
                <line x1="12" y1="9" x2="12" y2="14" />
                <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
              </svg>
              <div>
                <span class="caveat-title">Key Caveat</span>
                <p>${escHtml(p.caveat)}</p>
              </div>
            </div>
          </article>`
        )
        .join("")}
    </div>
  `;
}
