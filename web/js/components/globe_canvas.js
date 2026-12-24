// Offline HTML5 Canvas 3D Orthographic Globe (Haulix matte-carbon aesthetic).
// Zero external scripts or textures. Supports pointer drag rotation, smooth fly-to
// animation, back-face clipping, spherical cap radius ring, and pulsing #D4FF3F pin.

const DEG = Math.PI / 180;
const EARTH_RADIUS_KM = 6371.0;

// Simplified [lon, lat] continental outlines for crisp offline 3D globe rendering.
const CONTINENTS = [
  // North America
  [
    [-168, 65], [-162, 70], [-140, 70], [-125, 70], [-110, 68], [-95, 69],
    [-82, 65], [-78, 56], [-64, 60], [-56, 52], [-66, 44], [-72, 41],
    [-76, 35], [-81, 25], [-83, 30], [-90, 29], [-97, 26], [-96, 19],
    [-88, 21], [-86, 16], [-83, 9], [-78, 8], [-82, 10], [-87, 13],
    [-95, 16], [-105, 20], [-110, 28], [-117, 32], [-124, 40], [-125, 49],
    [-135, 58], [-152, 60], [-162, 55], [-168, 65],
  ],
  // Greenland
  [
    [-52, 60], [-42, 60], [-24, 70], [-20, 81], [-45, 83], [-62, 79],
    [-70, 76], [-56, 68], [-52, 60],
  ],
  // South America
  [
    [-78, 9], [-70, 11], [-60, 8], [-50, 1], [-36, -6], [-39, -15],
    [-42, -23], [-52, -33], [-62, -40], [-68, -54], [-74, -52], [-73, -38],
    [-71, -20], [-81, -5], [-78, 9],
  ],
  // Europe (mainland)
  [
    [-9, 37], [-9, 43], [-2, 43], [-4, 48], [3, 51], [8, 54], [10, 58],
    [16, 62], [20, 69], [30, 70], [38, 67], [40, 58], [38, 48], [30, 46],
    [28, 41], [22, 37], [16, 40], [12, 44], [5, 43], [0, 38], [-5, 36], [-9, 37],
  ],
  // United Kingdom / Ireland
  [
    [-6, 50], [1, 51], [1, 54], [-3, 58], [-6, 57], [-5, 53], [-6, 50],
  ],
  // Africa
  [
    [-17, 15], [-16, 22], [-10, 32], [0, 36], [10, 37], [20, 32], [32, 31],
    [40, 18], [50, 12], [44, 2], [40, -10], [35, -24], [28, -33], [18, -34],
    [14, -22], [11, -8], [8, 4], [-2, 5], [-12, 8], [-17, 15],
  ],
  // Madagascar
  [
    [44, -25], [47, -25], [50, -13], [48, -14], [44, -20], [44, -25],
  ],
  // Asia (mainland)
  [
    [28, 41], [35, 37], [36, 31], [44, 13], [58, 22], [52, 29], [60, 25],
    [72, 20], [77, 8], [84, 16], [90, 22], [98, 16], [102, 2], [104, 10],
    [109, 12], [109, 20], [118, 24], [122, 31], [121, 39], [128, 35],
    [131, 42], [140, 48], [142, 58], [162, 62], [176, 66], [160, 70],
    [125, 73], [92, 74], [65, 70], [45, 67], [40, 58], [38, 48], [30, 46], [28, 41],
  ],
  // Japan
  [
    [130, 31], [136, 34], [141, 38], [145, 44], [141, 45], [139, 39], [133, 35], [130, 31],
  ],
  // Indonesia / Borneo / Sumatra (simplified cluster)
  [
    [96, 5], [104, -5], [108, -7], [115, -8], [118, -5], [114, 1], [108, 2], [100, 1], [96, 5],
  ],
  // Australia
  [
    [114, -22], [122, -16], [134, -12], [142, -11], [148, -19], [153, -27],
    [149, -37], [138, -35], [126, -33], [115, -34], [113, -27], [114, -22],
  ],
  // New Zealand
  [
    [167, -46], [172, -42], [178, -37], [175, -36], [170, -43], [167, -46],
  ],
];

// Deterministic subtle backdrop stars for depth
const STARS = Array.from({ length: 68 }, (_, i) => {
  const s1 = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  const s2 = Math.sin(i * 269.5 + 183.3) * 43758.5453;
  const s3 = Math.sin(i * 419.2 + 97.1) * 43758.5453;
  return {
    x: s1 - Math.floor(s1),
    y: s2 - Math.floor(s2),
    r: 0.5 + (s3 - Math.floor(s3)) * 1.1,
    a: 0.08 + (s3 - Math.floor(s3)) * 0.22,
  };
});

function toViewVec(latDeg, lonDeg, cLatRad, cLonRad) {
  const lat = latDeg * DEG;
  const dLon = (lonDeg * DEG) - cLonRad;
  const cosLat = Math.cos(lat);
  const sinLat = Math.sin(lat);
  const cosD = Math.cos(dLon);
  const sinD = Math.sin(dLon);
  const x = cosLat * sinD;
  const y = Math.cos(cLatRad) * sinLat - Math.sin(cLatRad) * cosLat * cosD;
  const z = Math.sin(cLatRad) * sinLat + Math.cos(cLatRad) * cosLat * cosD;
  return [x, y, z];
}

// Sutherland-Hodgman clip against z >= 0 (front hemisphere), projecting clipped points to limb.
function clipFrontHemisphere(pts) {
  if (pts.length < 3) return [];
  const out = [];
  for (let i = 0; i < pts.length; i++) {
    const cur = pts[i];
    const prev = pts[(i + pts.length - 1) % pts.length];
    const curIn = cur[2] >= 0;
    const prevIn = prev[2] >= 0;
    if (curIn !== prevIn) {
      const denom = prev[2] - cur[2];
      const t = Math.abs(denom) > 1e-9 ? prev[2] / denom : 0;
      const ix = prev[0] + t * (cur[0] - prev[0]);
      const iy = prev[1] + t * (cur[1] - prev[1]);
      const len = Math.hypot(ix, iy) || 1;
      out.push([ix / len, iy / len, 0]);
    }
    if (curIn) out.push(cur);
  }
  return out;
}

function sphericalCapPoints(latDeg, lonDeg, radiusKm, steps = 72) {
  const ang = Math.max(0.005, Math.min(Math.PI / 2, radiusKm / EARTH_RADIUS_KM));
  const lat1 = latDeg * DEG;
  const lon1 = lonDeg * DEG;
  const sinL1 = Math.sin(lat1);
  const cosL1 = Math.cos(lat1);
  const sinA = Math.sin(ang);
  const cosA = Math.cos(ang);
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const az = (i / steps) * Math.PI * 2;
    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinL1 * cosA + cosL1 * sinA * Math.cos(az))));
    const lon2 = lon1 + Math.atan2(Math.sin(az) * sinA * cosL1, cosA - sinL1 * Math.sin(lat2));
    pts.push([lon2 / DEG, lat2 / DEG]);
  }
  return pts;
}

function normalizeLonDelta(target, current) {
  return ((((target - current) % 360) + 540) % 360) - 180;
}

export class GlobeCanvas {
  constructor(container) {
    this.container = container;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "geo-globe-canvas";
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", "Interactive 3D orthographic globe — drag to rotate");
    this.ctx = this.canvas.getContext("2d");
    this.container.innerHTML = "";
    this.container.appendChild(this.canvas);

    this.centerLat = 22;
    this.centerLon = 10;
    this.state = {
      lat: 39.8,
      lon: -98.5,
      topK: [],
      radiusKm: 500,
      showRadius: true,
      showTop5: true,
      hasPrediction: false,
    };

    this._dragging = false;
    this._lastPtr = null;
    this._flyAnim = null;
    this._pulseRaf = null;
    this._destroyed = false;

    this._onResize = () => this._resizeAndRender();
    this._onPointerDown = (e) => this._handlePointerDown(e);
    this._onPointerMove = (e) => this._handlePointerMove(e);
    this._onPointerUp = (e) => this._handlePointerUp(e);

    this.canvas.style.touchAction = "none";
    this.canvas.style.cursor = "grab";
    this.canvas.addEventListener("pointerdown", this._onPointerDown);
    window.addEventListener("pointermove", this._onPointerMove);
    window.addEventListener("pointerup", this._onPointerUp);
    window.addEventListener("pointercancel", this._onPointerUp);
    window.addEventListener("resize", this._onResize);

    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this._resizeAndRender());
      this._ro.observe(this.container);
    }

    this._resizeAndRender();
    this._startPulseLoop();
  }

  _radiusPx(width, height) {
    const minSide = Math.min(width, height);
    return Math.max(76, minSide * 0.44);
  }

  _resizeAndRender() {
    if (this._destroyed) return;
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width || this.container.clientWidth || 640));
    const h = Math.max(200, Math.round(rect.height || this.container.clientHeight || 480));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.render();
  }

  _handlePointerDown(e) {
    if (e.button !== undefined && e.button !== 0 && e.pointerType === "mouse") return;
    this._dragging = true;
    this._flyAnim = null;
    this._lastPtr = { x: e.clientX, y: e.clientY };
    this.canvas.style.cursor = "grabbing";
    try { this.canvas.setPointerCapture(e.pointerId); } catch {}
  }

  _handlePointerMove(e) {
    if (!this._dragging || !this._lastPtr) return;
    const dx = e.clientX - this._lastPtr.x;
    const dy = e.clientY - this._lastPtr.y;
    this._lastPtr = { x: e.clientX, y: e.clientY };
    const r = this._radiusPx(this.width, this.height);
    const degPerPx = 140 / Math.max(180, r * Math.PI);
    this.centerLon = ((((this.centerLon - dx * degPerPx) % 360) + 540) % 360) - 180;
    this.centerLat = Math.max(-75, Math.min(75, this.centerLat + dy * degPerPx));
    this.render();
  }

  _handlePointerUp(e) {
    if (!this._dragging) return;
    this._dragging = false;
    this._lastPtr = null;
    this.canvas.style.cursor = "grab";
    try { this.canvas.releasePointerCapture(e.pointerId); } catch {}
  }

  flyTo(lat, lon, durationMs = 700) {
    const startLat = this.centerLat;
    const startLon = this.centerLon;
    const targetLat = Math.max(-75, Math.min(75, lat));
    const deltaLon = normalizeLonDelta(lon, startLon);
    this._flyAnim = {
      startTime: performance.now(),
      duration: durationMs,
      startLat,
      startLon,
      deltaLat: targetLat - startLat,
      deltaLon,
    };
    this._tickFly();
  }

  _tickFly() {
    if (this._destroyed || !this._flyAnim) return;
    const a = this._flyAnim;
    const t = Math.min(1, (performance.now() - a.startTime) / a.duration);
    const ease = 1 - Math.pow(1 - t, 3);
    this.centerLat = a.startLat + a.deltaLat * ease;
    this.centerLon = ((((a.startLon + a.deltaLon * ease) % 360) + 540) % 360) - 180;
    this.render();
    if (t < 1) {
      requestAnimationFrame(() => this._tickFly());
    } else {
      this._flyAnim = null;
    }
  }

  _startPulseLoop() {
    const step = () => {
      if (this._destroyed) return;
      if (this.state.hasPrediction) this.render();
      this._pulseRaf = requestAnimationFrame(step);
    };
    this._pulseRaf = requestAnimationFrame(step);
  }

  update(nextState, { flyToTarget = false } = {}) {
    this.state = { ...this.state, ...nextState };
    if (flyToTarget && Number.isFinite(this.state.lat) && Number.isFinite(this.state.lon)) {
      this.flyTo(this.state.lat, this.state.lon);
    } else {
      this.render();
    }
  }

  render() {
    if (this._destroyed || !this.ctx) return;
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const dpr = this.dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Matte carbon space backdrop
    ctx.fillStyle = "#0B0C0E";
    ctx.fillRect(0, 0, w, h);

    // Subtle stars
    for (const s of STARS) {
      ctx.fillStyle = `rgba(255,255,255,${s.a.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    const cx = w / 2;
    const cy = h / 2 - (h >= 400 ? 6 : 0);
    const R = this._radiusPx(w, h);
    const cLat = this.centerLat * DEG;
    const cLon = this.centerLon * DEG;

    // 2. Atmospheric Lime #D4FF3F outer rim glow
    const halo = ctx.createRadialGradient(cx, cy, R * 0.92, cx, cy, R * 1.18);
    halo.addColorStop(0, "rgba(212, 255, 63, 0.16)");
    halo.addColorStop(0.55, "rgba(212, 255, 63, 0.04)");
    halo.addColorStop(1, "rgba(11, 12, 14, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.18, 0, Math.PI * 2);
    ctx.fill();

    // 3. Carbon sphere body shading
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.clip();

    const sphereGrad = ctx.createRadialGradient(cx - R * 0.32, cy - R * 0.32, R * 0.08, cx, cy, R);
    sphereGrad.addColorStop(0, "#1D2027");
    sphereGrad.addColorStop(0.62, "#111318");
    sphereGrad.addColorStop(1, "#08090B");
    ctx.fillStyle = sphereGrad;
    ctx.fillRect(cx - R, cy - R, R * 2, R * 2);

    // 4. Lat/Lon graticule lines (back-face clipped)
    const drawCurve = (degPts, stroke, width, dash = []) => {
      ctx.beginPath();
      ctx.setLineDash(dash);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      let penDown = false;
      for (const [lon, lat] of degPts) {
        const [vx, vy, vz] = toViewVec(lat, lon, cLat, cLon);
        if (vz >= 0) {
          const sx = cx + R * vx;
          const sy = cy - R * vy;
          if (!penDown) {
            ctx.moveTo(sx, sy);
            penDown = true;
          } else {
            ctx.lineTo(sx, sy);
          }
        } else {
          penDown = false;
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    for (let lon = -180; lon < 180; lon += 30) {
      const pts = [];
      for (let lat = -80; lat <= 80; lat += 4) pts.push([lon, lat]);
      drawCurve(pts, lon % 60 === 0 ? "rgba(255,255,255,0.08)" : "rgba(255,255,255,0.04)", 0.7);
    }
    for (let lat = -60; lat <= 60; lat += 30) {
      const pts = [];
      for (let lon = -180; lon <= 180; lon += 4) pts.push([lon, lat]);
      drawCurve(
        pts,
        lat === 0 ? "rgba(212,255,63,0.18)" : "rgba(255,255,255,0.055)",
        lat === 0 ? 1.0 : 0.7,
        lat === 0 ? [4, 4] : []
      );
    }

    // 5. Continents (3D view-space clipped polygons)
    ctx.fillStyle = "#1E222B";
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.lineWidth = 0.85;
    for (const poly of CONTINENTS) {
      const vecs = poly.map(([lon, lat]) => toViewVec(lat, lon, cLat, cLon));
      const clipped = clipFrontHemisphere(vecs);
      if (clipped.length < 3) continue;
      ctx.beginPath();
      clipped.forEach(([vx, vy], idx) => {
        const sx = cx + R * vx;
        const sy = cy - R * vy;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // 6. Optional spherical cap radius ring
    if (this.state.hasPrediction && this.state.showRadius && this.state.radiusKm > 0) {
      const cap = sphericalCapPoints(this.state.lat, this.state.lon, this.state.radiusKm, 72);
      const vecs = cap.map(([lon, lat]) => toViewVec(lat, lon, cLat, cLon));
      const clipped = clipFrontHemisphere(vecs);
      if (clipped.length >= 3) {
        ctx.beginPath();
        clipped.forEach(([vx, vy], idx) => {
          const sx = cx + R * vx;
          const sy = cy - R * vy;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.fillStyle = "rgba(212,255,63,0.12)";
        ctx.fill();
        ctx.strokeStyle = "#D4FF3F";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 7. Top-5 candidate cell pins
    if (this.state.showTop5 && this.state.topK?.length) {
      for (const c of this.state.topK) {
        const [vx, vy, vz] = toViewVec(c.lat, c.lon, cLat, cLon);
        if (vz < 0) continue;
        const sx = cx + R * vx;
        const sy = cy - R * vy;
        const active = Boolean(c.included_in_average);
        ctx.beginPath();
        ctx.arc(sx, sy, c.rank === 1 ? 5.2 : 3.8, 0, Math.PI * 2);
        ctx.fillStyle = active ? "#22C55E" : "#9CA3AF";
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = "#0B0C0E";
        ctx.stroke();

        if (c.rank <= 3) {
          ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
          ctx.fillStyle = active ? "#F3F4F6" : "#9CA3AF";
          ctx.fillText(`#${c.rank} ${c.country}`, sx + 7, sy + 3);
        }
      }
    }

    // 8. Pulsing #D4FF3F lime target pin
    if (this.state.hasPrediction) {
      const [vx, vy, vz] = toViewVec(this.state.lat, this.state.lon, cLat, cLon);
      if (vz >= 0) {
        const sx = cx + R * vx;
        const sy = cy - R * vy;
        const pulse = (Math.sin(performance.now() * 0.005) + 1) / 2;
        ctx.beginPath();
        ctx.arc(sx, sy, 9 + pulse * 11, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(212,255,63,${(0.65 - pulse * 0.45).toFixed(3)})`;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(sx, sy, 10, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(212,255,63,0.22)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
        ctx.fillStyle = "#D4FF3F";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#0B0C0E";
        ctx.stroke();
      }
    }

    // Inner limb vignette
    const limbShadow = ctx.createRadialGradient(cx, cy, R * 0.72, cx, cy, R);
    limbShadow.addColorStop(0, "rgba(0,0,0,0)");
    limbShadow.addColorStop(1, "rgba(0,0,0,0.48)");
    ctx.fillStyle = limbShadow;
    ctx.fillRect(cx - R, cy - R, R * 2, R * 2);
    ctx.restore();

    // 9. Crisp outer rim stroke
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(212, 255, 63, 0.34)";
    ctx.lineWidth = 1.15;
    ctx.stroke();
  }

  destroy() {
    this._destroyed = true;
    if (this._pulseRaf) cancelAnimationFrame(this._pulseRaf);
    if (this._ro) this._ro.disconnect();
    this.canvas.removeEventListener("pointerdown", this._onPointerDown);
    window.removeEventListener("pointermove", this._onPointerMove);
    window.removeEventListener("pointerup", this._onPointerUp);
    window.removeEventListener("pointercancel", this._onPointerUp);
    window.removeEventListener("resize", this._onResize);
  }
}
