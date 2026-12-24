// Thin fetch wrapper for the local Forensic ML Suite API.

export async function fetchHealth() {
  const res = await fetch("/api/health", { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (HTTP ${res.status})`);
  return res.json();
}

export async function fetchModels() {
  const res = await fetch("/api/models", { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to load model registry (HTTP ${res.status})`);
  return res.json();
}

export async function fetchJson(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  return res.json();
}

export async function predictGeolocation(blob, topK = 5, radiusKm = 500, modelId = "geomlp_spherical") {
  const form = new FormData();
  form.append("image", blob, "upload.jpg");
  form.append("top_k", String(topK));
  form.append("radius_km", String(radiusKm));
  form.append("model_id", String(modelId));
  const res = await fetch("/api/geolocation/predict", { method: "POST", body: form });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export async function predictLipReading(
  file,
  model = "lip_track2b",
  decoder = "grid_grammar",
  reference = ""
) {
  const form = new FormData();
  form.append("video", file, file.name || "clip.mp4");
  form.append("model", model);
  form.append("decoder", decoder);
  if (reference.trim()) form.append("reference", reference.trim());
  const res = await fetch("/api/lip-reading/predict", { method: "POST", body: form });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
