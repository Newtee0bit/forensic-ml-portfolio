// App shell, hash router, quick-jump search, and live health telemetry.

import { fetchHealth } from "./api.js";
import { renderOverview } from "./views/overview.js";
import { renderLipReading } from "./views/lip_reading.js";
import { renderGeolocation } from "./views/geolocation.js";

const appRoot = document.getElementById("app-root");
const nav = document.getElementById("primary-nav");
const healthPill = document.getElementById("health-pill");
const healthText = document.getElementById("health-text");
const railStatusDot = document.getElementById("rail-status-dot");
const quickSearchForm = document.getElementById("quick-search-form");
const quickSearchInput = document.getElementById("quick-search-input");

let latestHealth = null;
let activeCleanup = null;

function parseRoute() {
  const raw = (location.hash || "#/").replace(/^#/, "");
  const clean = raw.startsWith("/") ? raw : "/" + raw;
  const parts = clean.split("/").filter(Boolean);
  if (parts.length === 0) return { path: "/" };
  if (parts[0] === "lip-reading") return { path: "/lip-reading" };
  if (parts[0] === "geolocation") return { path: "/geolocation" };
  return { path: "/" };
}

function updateActiveNav(path) {
  nav.querySelectorAll("a[data-route]").forEach((a) => {
    const isMatch = a.getAttribute("data-route") === path;
    a.classList.toggle("is-active", isMatch);
    if (isMatch) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
}

async function route() {
  if (typeof activeCleanup === "function") {
    try { activeCleanup(); } catch {}
    activeCleanup = null;
  }

  const { path } = parseRoute();
  updateActiveNav(path);

  const ctx = { health: latestHealth };
  if (path === "/lip-reading") {
    activeCleanup = (await renderLipReading(appRoot, ctx)) || null;
  } else if (path === "/geolocation") {
    activeCleanup = (await renderGeolocation(appRoot, ctx)) || null;
  } else {
    activeCleanup = (await renderOverview(appRoot, ctx)) || null;
  }
  window.scrollTo({ top: 0, behavior: "auto" });
}

async function refreshHealth() {
  try {
    latestHealth = await fetchHealth();
    healthPill.classList.remove("is-ok", "is-degraded", "is-offline");
    railStatusDot.classList.remove("is-ok", "is-degraded", "is-offline");
    if (latestHealth.status === "ok") {
      healthPill.classList.add("is-ok");
      railStatusDot.classList.add("is-ok");
      healthText.textContent = "Local CPU";
    } else {
      healthPill.classList.add("is-degraded");
      railStatusDot.classList.add("is-degraded");
      healthText.textContent = latestHealth.mode === "local_cpu" ? "Partial" : "Docs Only";
    }
  } catch {
    latestHealth = null;
    healthPill.classList.remove("is-ok", "is-degraded");
    railStatusDot.classList.remove("is-ok", "is-degraded");
    healthPill.classList.add("is-offline");
    railStatusDot.classList.add("is-offline");
    healthText.textContent = "Offline";
  }
}

if (quickSearchForm && quickSearchInput) {
  quickSearchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = quickSearchInput.value.trim().toLowerCase();
    if (!q) return;
    if (q.includes("lip") || q.includes("video") || q.includes("01")) {
      location.hash = "#/lip-reading";
    } else if (q.includes("geo") || q.includes("map") || q.includes("globe") || q.includes("photo") || q.includes("02")) {
      location.hash = "#/geolocation";
    } else {
      location.hash = "#/";
    }
    quickSearchInput.value = "";
    quickSearchInput.blur();
  });
}

window.addEventListener("hashchange", route);

(async () => {
  await refreshHealth();
  await route();
})();
