// Paper & Knowledge Reader: matte-carbon reader with pill category filters,
// PDF/DOCX download pills, and Light/Dark reading mode toggle.

import { escHtml, fetchJson } from "../api.js";

function renderMarkdown(md) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inCode = false;
  let inList = false;

  const inline = (txt) =>
    escHtml(txt)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  for (const raw of lines) {
    if (raw.trim().startsWith("```")) {
      if (inList) { out.push("</ul>"); inList = false; }
      if (!inCode) { out.push("<pre><code>"); inCode = true; }
      else { out.push("</code></pre>"); inCode = false; }
      continue;
    }
    if (inCode) { out.push(escHtml(raw)); continue; }
    const line = raw.trim();
    if (!line) {
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }
    if (line.startsWith("### ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<h3>${inline(line.slice(4))}</h3>`); continue; }
    if (line.startsWith("## ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<h2>${inline(line.slice(3))}</h2>`); continue; }
    if (line.startsWith("# ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<h1>${inline(line.slice(2))}</h1>`); continue; }
    if (line.startsWith("> ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`); continue; }
    if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${inline(line.slice(2))}</li>`);
      continue;
    }
    if (inList) { out.push("</ul>"); inList = false; }
    out.push(`<p>${inline(line)}</p>`);
  }
  if (inList) out.push("</ul>");
  if (inCode) out.push("</code></pre>");
  return out.join("\n");
}

function categoryOf(item) {
  if (item.slug === "master-paper") return "master";
  if (item.slug === "study-guide-th") return "thai";
  if (item.kind === "research_digest") return "digests";
  return "papers";
}

export async function renderPapers(root, initialSlug = null) {
  root.innerHTML = `<div class="empty-state">Loading paper catalog...</div>`;
  let catalog = [];
  let digestsData = { digests: [] };

  try {
    [catalog, digestsData] = await Promise.all([
      fetchJson("/api/papers"),
      fetchJson("data/research_digests.json"),
    ]);
  } catch (err) {
    root.innerHTML = `<div class="error-box">Could not load papers: ${escHtml(err.message)}</div>`;
    return;
  }

  const availablePapers = catalog.filter((c) => c.available);
  const digestItems = digestsData.digests.map((d) => ({
    slug: `digest-${d.id}`,
    kind: "research_digest",
    title: `${d.number}. ${d.title}`,
    subtitle: d.authors,
    digest: d,
  }));
  const allItems = [...availablePapers, ...digestItems];

  let activeCat = "all";
  let lightReader = false;
  let activeSlug =
    initialSlug && allItems.some((i) => i.slug === initialSlug)
      ? initialSlug
      : allItems[0]?.slug || null;

  function visibleItems() {
    if (activeCat === "all") return allItems;
    if (activeCat === "master") return allItems.filter((i) => categoryOf(i) === "master" || categoryOf(i) === "papers");
    return allItems.filter((i) => categoryOf(i) === activeCat);
  }

  root.innerHTML = `
    <header class="page-header">
      <div>
        <p class="page-eyebrow">Papers &amp; Knowledge Reader</p>
        <h1 class="page-title">Technical Papers &amp; Guides</h1>
        <p class="page-sub">
          Read the Master Paper, Thai Study Companion, and curated AI research digests linked to forensic ML reliability.
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-sm btn-lime" href="/reports/forensic-ml-master-paper.pdf" target="_blank" rel="noopener noreferrer">Download PDF</a>
        <a class="btn btn-sm" href="/reports/forensic-ml-master-paper.docx" download>Download DOCX</a>
      </div>
    </header>

    <div class="ribbon">
      <div class="pill-group" role="tablist" aria-label="Filter documents">
        <button type="button" class="filter-pill is-active" data-cat="all">All <span class="pill-count">${allItems.length}</span></button>
        <button type="button" class="filter-pill" data-cat="master">Master Paper</button>
        <button type="button" class="filter-pill" data-cat="thai">Thai Guide</button>
        <button type="button" class="filter-pill" data-cat="digests">Research Digests <span class="pill-count">${digestItems.length}</span></button>
      </div>
      <div class="toggle-group">
        <label class="switch-label">
          <span>Light reader</span>
          <input class="switch-input" type="checkbox" id="reader-theme-toggle" />
          <span class="switch-track"></span>
        </label>
      </div>
    </div>

    <div class="reader-layout">
      <nav class="reader-nav" id="reader-nav" aria-label="Paper list"></nav>
      <article class="card paper-body" id="reader-pane">
        <div class="empty-state">Select a paper or research digest from the left.</div>
      </article>
    </div>
  `;

  const navEl = root.querySelector("#reader-nav");
  const pane = root.querySelector("#reader-pane");
  const themeToggle = root.querySelector("#reader-theme-toggle");

  function renderList() {
    const items = visibleItems();
    navEl.innerHTML = items
      .map(
        (item) => `
        <button type="button" class="reader-item ${item.slug === activeSlug ? "is-active" : ""}" data-slug="${escHtml(item.slug)}">
          <span class="reader-item-kind">${escHtml(item.kind.replace("_", " "))}</span>
          <span class="reader-item-title">${escHtml(item.title)}</span>
        </button>`
      )
      .join("");

    navEl.querySelectorAll(".reader-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSlug = btn.getAttribute("data-slug");
        location.hash = `#/papers/${activeSlug}`;
        renderList();
        openItem(activeSlug);
      });
    });
  }

  async function openItem(slug) {
    const digestEntry = digestItems.find((d) => d.slug === slug);
    if (digestEntry) {
      const d = digestEntry.digest;
      pane.innerHTML = `
        <span class="pill pill-lime">Research Digest ${escHtml(d.number)}</span>
        <h1 style="margin-top:10px;">${escHtml(d.title)}</h1>
        <p style="color:var(--muted);font-size:13px;">
          ${escHtml(d.authors)}<br />
          <span>${escHtml(d.venue || "arXiv preprint")}${d.posted_date ? ` &bull; First posted ${escHtml(d.posted_date)}` : ""} &bull; <a href="${escHtml(d.url)}" target="_blank" rel="noopener noreferrer">arXiv:${escHtml(d.arxiv)}</a></span>
        </p>
        <div class="kpi-tile" style="margin:14px 0;">
          <span class="kpi-label">Key Finding</span>
          <span class="kpi-value" style="font-size:14px;white-space:normal;">${escHtml(d.headline_stat)}</span>
        </div>
        <p>${escHtml(d.summary)}</p>
        <div class="caveat-card">
          <svg class="caveat-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3l10 18H2L12 3Z" />
            <line x1="12" y1="9" x2="12" y2="14" />
            <circle cx="12" cy="17.5" r="0.6" fill="currentColor" stroke="none" />
          </svg>
          <div>
            <span class="caveat-title">Connection to Forensic ML</span>
            <p>${escHtml(d.forensic_link)}</p>
          </div>
        </div>
      `;
      return;
    }

    pane.innerHTML = `<div class="empty-state">Loading paper text...</div>`;
    try {
      const paper = await fetchJson(`/api/papers/${encodeURIComponent(slug)}`);
      const downloadsHtml =
        slug === "master-paper"
          ? `<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px;">
               <a class="btn btn-sm btn-lime" href="/reports/forensic-ml-master-paper.pdf" target="_blank" rel="noopener noreferrer">Download PDF</a>
               <a class="btn btn-sm" href="/reports/forensic-ml-master-paper.docx" download>Download DOCX</a>
             </div>`
          : "";
      pane.innerHTML = `
        <div style="margin-bottom:10px;font-family:var(--mono);font-size:11px;color:var(--muted);">
          Source: <code>${escHtml(paper.source_path)}</code>
        </div>
        ${downloadsHtml}
        ${renderMarkdown(paper.content)}
      `;
    } catch (err) {
      pane.innerHTML = `<div class="error-box">${escHtml(err.message)}</div>`;
    }
  }

  root.querySelectorAll("[data-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCat = btn.getAttribute("data-cat");
      root.querySelectorAll("[data-cat]").forEach((b) => b.classList.toggle("is-active", b === btn));
      const items = visibleItems();
      if (items.length && !items.some((i) => i.slug === activeSlug)) {
        activeSlug = items[0].slug;
        openItem(activeSlug);
      }
      renderList();
    });
  });

  themeToggle.addEventListener("change", () => {
    lightReader = themeToggle.checked;
    pane.classList.toggle("is-light", lightReader);
  });

  renderList();
  if (activeSlug) await openItem(activeSlug);
}
