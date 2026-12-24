// Haulix-style matte charcoal tactical SVG world map with Lime #D4FF3F pin,
// toggleable 500 km radius ring, top-5 cell markers, and minimal compass rose.

import { escHtml } from "../api.js";

function projX(lon, width) {
  return ((lon + 180) / 360) * width;
}

function projY(lat, height) {
  return ((90 - lat) / 180) * height;
}

// Simplified continental outlines (equirectangular 720x360) for crisp offline context.
const LAND_PATHS = [
  "M 25,22 L 175,18 L 195,45 L 155,75 L 128,108 L 106,120 L 92,102 L 72,82 L 42,60 Z",
  "M 218,12 L 266,10 L 258,34 L 222,38 Z",
  "M 118,128 L 158,136 L 176,162 L 154,205 L 132,248 L 120,235 L 116,182 L 108,150 Z",
  "M 318,46 L 380,40 L 402,60 L 388,82 L 352,88 L 320,84 L 310,68 Z",
  "M 316,96 L 372,96 L 402,126 L 392,175 L 368,218 L 348,215 L 336,174 L 314,132 Z",
  "M 382,36 L 560,32 L 620,62 L 605,98 L 548,124 L 492,138 L 434,118 L 398,90 Z",
  "M 610,74 L 626,70 L 622,92 L 606,96 Z",
  "M 526,138 L 570,136 L 584,158 L 538,162 Z",
  "M 556,176 L 622,174 L 634,208 L 598,224 L 558,210 Z",
];

export function renderGeoMapSvg({
  lat = 39.8,
  lon = -98.5,
  topK = [],
  radiusKm = 500,
  showRadius = true,
  showTop5 = true,
  hasPrediction = false,
} = {}) {
  const W = 960;
  const H = 480;
  const scaleX = W / 720;
  const scaleY = H / 360;
  const px = projX(lon, W);
  const py = projY(lat, H);
  const rPx = Math.max(14, Math.min(96, (radiusKm / 111.32) * (H / 180)));

  const gridLines = [];
  for (let gx = -150; gx <= 150; gx += 30) {
    const x = projX(gx, W);
    const major = gx % 60 === 0;
    gridLines.push(
      `<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="rgba(255,255,255,${major ? "0.06" : "0.03"})" stroke-width="${major ? "0.9" : "0.6"}" />`
    );
  }
  for (let gy = -60; gy <= 60; gy += 30) {
    const y = projY(gy, H);
    const eq = gy === 0;
    gridLines.push(
      `<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="rgba(255,255,255,${eq ? "0.09" : "0.045"})" stroke-width="${eq ? "1" : "0.6"}" ${eq ? 'stroke-dasharray="5 5"' : ""} />`
    );
  }

  const land = LAND_PATHS.map(
    (d) =>
      `<path d="${d}" transform="scale(${scaleX.toFixed(4)} ${scaleY.toFixed(4)})" fill="#181A1F" stroke="rgba(255,255,255,0.14)" stroke-width="0.9" stroke-linejoin="round" />`
  ).join("");

  const cells =
    showTop5 && topK.length
      ? topK
          .map((c) => {
            const cx = projX(c.lon, W);
            const cy = projY(c.lat, H);
            const active = Boolean(c.included_in_average);
            const fill = active ? "#22C55E" : "#6B7280";
            return `<g>
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${c.rank === 1 ? 6 : 4.2}" fill="${fill}" opacity="${active ? "0.95" : "0.7"}" stroke="#0E1014" stroke-width="1.2">
                <title>#${escHtml(c.rank)} ${escHtml(c.country)} (${(c.probability * 100).toFixed(2)}%)</title>
              </circle>
              ${
                c.rank <= 3
                  ? `<text x="${(cx + 8).toFixed(1)}" y="${(cy + 3).toFixed(1)}" font-family="JetBrains Mono,Consolas,monospace" font-size="10" fill="${active ? "#E5E7EB" : "#9CA3AF"}">#${escHtml(c.rank)} ${escHtml(c.country)}</text>`
                  : ""
              }
            </g>`;
          })
          .join("")
      : "";

  const radiusOverlay =
    hasPrediction && showRadius
      ? `<g>
          <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${rPx.toFixed(1)}" fill="rgba(212,255,63,0.09)" stroke="#D4FF3F" stroke-width="1.4" stroke-dasharray="5 4" />
          <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${(rPx * 0.45).toFixed(1)}" fill="none" stroke="rgba(212,255,63,0.28)" stroke-width="0.9" />
        </g>`
      : "";

  const pin = hasPrediction
    ? `<g filter="url(#lime-glow)">
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="12" fill="rgba(212,255,63,0.22)" />
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="5.5" fill="#D4FF3F" stroke="#0B0C0E" stroke-width="2">
          <title>Predicted Pin: ${lat.toFixed(4)}, ${lon.toFixed(4)}</title>
        </circle>
      </g>`
    : `<g opacity="0.55">
        <line x1="${W / 2 - 18}" y1="${H / 2}" x2="${W / 2 + 18}" y2="${H / 2}" stroke="rgba(212,255,63,0.45)" stroke-width="1" />
        <line x1="${W / 2}" y1="${H / 2 - 18}" x2="${W / 2}" y2="${H / 2 + 18}" stroke="rgba(212,255,63,0.45)" stroke-width="1" />
        <circle cx="${W / 2}" cy="${H / 2}" r="26" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1" stroke-dasharray="3 4" />
      </g>`;

  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid slice" role="img" aria-label="Tactical world map">
    <defs>
      <filter id="lime-glow" x="-60%" y="-60%" width="220%" height="220%">
        <feGaussianBlur stdDeviation="3.5" result="blur" />
        <feMerge>
          <feMergeNode in="blur" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
    </defs>
    <rect width="${W}" height="${H}" fill="#0E1014" />
    ${gridLines.join("")}
    ${land}
    ${radiusOverlay}
    ${cells}
    ${pin}
  </svg>`;
}
