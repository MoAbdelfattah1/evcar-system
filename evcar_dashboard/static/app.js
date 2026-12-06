/* EVCAR, example results. Charts and time bar start at the outage. Plain JavaScript, no build step.
 *
 * Charts: the curves of Figure 5 of the EVCAR paper (data/paper.js), the values the paper's own figure code plots.
 * Map: Figures 6 and 7 (24 h outage), built up every 30 minutes from the outage start with the paper's own rules, for
 * each setting from its own simulation: moved charging requests where the Redistribution Agent acts, charge allowed
 * where the District Charging Agents act; with both agents, at the end of the outage, they equal the paper's maps
 * (data/maps.js). One simulation per setting, as in the paper.
 */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const D = window.EVCAR_DATA, P = D.paper, M = D.maps;
  // six district map: the district outlines (data/maps.js) and, once `evcar dashboard-map` has built it from the user's
  // own copy of the six district dataset, the roads, charging stations, homes, workplaces and shops (data/maps_local.js)
  const LOCAL_MAP = !!D.maps_local; if (LOCAL_MAP) Object.assign(M, D.maps_local);
  const LOCALE = "en-GB";
  const NAME = { FULL: "Both agents", RA_ONLY: "Redistribution Agent only", DA_ONLY: "District Charging Agents only", NO_EVCAR: "No recovery system" };
  const COL = P.colors;
  const NORMAL_C = "#7F7F7F", OUTAGE_BG = "#EDEDED", BETTER = "rgba(0,114,178,0.30)", WORSE = "rgba(230,159,0,0.30)";
  const REF_GREY = "#b5b5b5";
  const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const LO = 0, HI = 72, DUR = P.outage_h, ONSET_CLOCK = P.onset_h_abs - 48;   // hours since Day 1 (Monday) 00:00
  const RECV = P.receiving_districts.map(Number);
  const S = { arm: "FULL", T: DUR, full: true, sel: 0, playing: false, timer: null, plots: [], morePlots: [] };

  const fmt = (v, d = 0) => Number.isFinite(v) ? v.toLocaleString(LOCALE, { minimumFractionDigits: d, maximumFractionDigits: d }) : "–";
  const pad = (v) => String(v).padStart(2, "0");
  const clockOf = (h) => { const m0 = Math.round(h * 60), d = Math.floor(m0 / 1440), m = m0 - d * 1440;
    return `Day ${d + 1}, ${DAYS[((d % 7) + 7) % 7]} ${pad(Math.floor(m / 60))}:${pad(m % 60)}`; };
  const dname = (d) => `D${d} · ${M.types[String(d)] || ""}`;
  const dlong = (d) => `District ${d} · ${M.types[String(d)] || ""}`;   // chart keys and selection box, as EVCN-Simulator
  const nn = (a) => a.map((v) => (v === null ? NaN : v));

  // ------------------------------------------------------------------ map
  const map = L.map("map", { crs: L.CRS.Simple, minZoom: -5, maxZoom: 4, zoomControl: true, attributionControl: true,
                             zoomAnimation: false, fadeAnimation: false, markerZoomAnimation: false, zoomSnap: 0.25 });
  map.attributionControl.setPrefix(false); map.attributionControl.setPosition("topright");   // source credit at the top right, clear of the legend
  map.attributionControl.addAttribution('Six district road layout adapted from the Sioux Falls test network (LeBlanc et al., 1975; <a href="https://github.com/bstabler/TransportationNetworks" target="_blank" rel="noopener">Transportation Networks for Research</a>, academic research use). It is not included in the software; the map draws it from your own copy of the six district dataset after you run evcar dashboard-map' + (LOCAL_MAP ? '.' : ', and shows the district outlines until then.') + ' Power grid: Roy Billinton Test System (<a href="https://doi.org/10.1109/59.32623" target="_blank" rel="noopener">Billinton et al., 1989</a>; <a href="https://doi.org/10.1109/59.76730" target="_blank" rel="noopener">Allan et al., 1991</a>; <a href="https://publications.lib.chalmers.se/records/fulltext/152475.pdf" target="_blank" rel="noopener">Bangalore, 2011</a>) · <a href="#" id="srcLink">How this example is built</a>');
  map.createPane("areaPane").style.zIndex = 350;
  const svgA = L.svg({ padding: 0.5, pane: "areaPane" }), svgR = L.svg({ padding: 0.5 }), canR = L.canvas({ padding: 0.5 });
  const L_ = {};
  for (const k of ["areas", "roads", "places", "stations", "arrows", "labels"]) L_[k] = L.layerGroup().addTo(map);
  const xy = (x, y) => [y * 100, x * 100];
  const AREA = new Map();
  for (const [d, ring] of Object.entries(M.areas)) {
    const p = L.polygon(ring.map(([x, y]) => xy(x, y)), { renderer: svgA, weight: 1.2, color: "#3d4a4d", fillColor: "#f7f8f6", fillOpacity: 0.92 });
    p.on("click", () => select(+d)); p.addTo(L_.areas); AREA.set(+d, p);
  }
  const node = new Map(M.nodes.map((n) => [n[0], n]));
  for (const [a, b] of M.edges) { const A = node.get(a), B = node.get(b); if (!A || !B) continue;
    L.polyline([xy(A[1], A[2]), xy(B[1], B[2])], { renderer: canR, color: "#6f7d80", weight: 1, opacity: 0.55, interactive: false }).addTo(L_.roads); }
  const PK = { home: "#3f6fa3", work: "#a34848", shop: "#7d5ba6" };
  for (const k of ["home", "work", "shop"]) {
    const counts = M.places[k] || {}, peak = Math.max(1, M.places_max[k] || Math.max(1, ...Object.values(counts)));
    for (const [nid, c] of Object.entries(counts)) { const n = node.get(+nid); if (!n) continue;
      L.circleMarker(xy(n[1], n[2]), { renderer: canR, radius: 2.5 + 8 * Math.sqrt(c / peak), color: PK[k], weight: 0.8, opacity: 0.6, fillColor: PK[k], fillOpacity: 0.16, interactive: false }).addTo(L_.places); }
  }
  for (const [x, y] of M.stations) L.circleMarker(xy(x, y), { renderer: canR, radius: 2.6, color: "#333", weight: 1, fillColor: "#fff", fillOpacity: 1, interactive: false }).addTo(L_.stations);
  const bounds = L.latLngBounds(Object.values(M.areas).flat().map(([x, y]) => xy(x, y)));
  function fit() {
    const lh = ($("legend") && $("legend").offsetHeight) || 90;
    map.setMinZoom(-5); map.fitBounds(bounds, { paddingTopLeft: [125, 105], paddingBottomRight: [125, lh + 55] });
    map.setMinZoom(map.getZoom() - 1); S.initZoom = map.getZoom();
  }

  // state of the outage map at time T: the build-up of Figures 6 and 7 (both agents only, from the outage start)
  // (every setting from its own simulation; arrows only where the Redistribution Agent acts, allowances only where
  // the District Charging Agents act)
  function mapState() {
    const B = M.build, steps = B.arms[S.arm], show = B.show[S.arm];
    if (!steps || S.T < B.step_h - 1e-9) return null;
    const k = Math.min(steps.length, Math.floor(S.T / B.step_h + 1e-9)), st = steps[k - 1];   // to the end of the view (EVCAR stays active after power returns)
    return { ...st, routes: show.routes ? st.routes : [], allow: show.allow ? st.allow : {}, showRoutes: show.routes, showAllow: show.allow };
  }
  const inOutage = () => S.T >= 0 && S.T < DUR + 0.5 - 1e-9;   // as EVCN-Simulator (to the end-of-outage step)   // the end of the outage (24:00 after the start) still shows District 4 without power, as the paper maps
  function paintAreas() {
    const st = mapState(), night = $("mapPane").classList.contains("map-night");
    for (const [d, p] of AREA) {
      let s = { weight: 1.2, color: "#3d4a4d", fillColor: "#f7f8f6", fillOpacity: 0.92 };
      if (inOutage() && M.failed.includes(d)) s = { ...s, fillColor: "url(#hatch)", fillOpacity: 1 };
      else if (st && st.allow[String(d)]) s = { ...s, fillColor: st.allow[String(d)].fill, fillOpacity: 0.95 };
      if (S.sel === d) s = { ...s, color: night ? "#e6f2f2" : "#17323d", weight: 3.2 };
      p.setStyle(s); if (S.sel === d) p.bringToFront();
      const txt = `${dname(d)}` + (inOutage() && M.failed.includes(d) ? ": no power" : st && st.allow[String(d)] ? `: ${fmt(st.allow[String(d)].v, 0)} % of the requested top up allowed` : "");
      if (p.getTooltip()) p.setTooltipContent(txt); else p.bindTooltip(txt, { sticky: true, className: "area-tip" });
    }
    drawArrows(); labels(); legend();
  }
  // Figure 6 arrows: moved public charging requests by route since the outage began (routes from 1 % of the moved
  // requests, as in the figure); thin, slightly curved, width growing with the share, the figure's two colours
  function drawArrows() {
    L_.arrows.clearLayers();
    const st = mapState(); if (!st) return;
    for (const r of st.routes) {
      if (r.share_pct < 1 - 1e-12) continue;
      const a = map.latLngToContainerPoint(xy(...M.poles[String(r.o)])), b = map.latLngToContainerPoint(xy(...M.poles[String(r.d)]));
      const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1, ux = dx / len, uy = dy / len, px = -uy, py = ux;
      const w = 0.8 + 0.12 * r.share_pct, hl = Math.max(6, w + 5), hw = w + 5;
      const A = { x: a.x + ux * 12, y: a.y + uy * 12 }, B = { x: b.x - ux * 16, y: b.y - uy * 16 };
      const bend = 0.16 * Math.hypot(B.x - A.x, B.y - A.y), C = { x: (A.x + B.x) / 2 + px * bend, y: (A.y + B.y) / 2 + py * bend };
      const Q = (t) => ({ x: (1 - t) * (1 - t) * A.x + 2 * (1 - t) * t * C.x + t * t * B.x, y: (1 - t) * (1 - t) * A.y + 2 * (1 - t) * t * C.y + t * t * B.y });
      const Dv = (t) => { const x = 2 * (1 - t) * (C.x - A.x) + 2 * t * (B.x - C.x), y = 2 * (1 - t) * (C.y - A.y) + 2 * t * (B.y - C.y), n = Math.hypot(x, y) || 1; return { x: x / n, y: y / n }; };
      const total = Math.hypot(B.x - A.x, B.y - A.y) * 1.03, tH = Math.max(0.05, 1 - hl / total), N = 24, left = [], right = [];
      for (let i = 0; i <= N; i++) { const t = (tH * i) / N, q = Q(t), g = Dv(t); left.push([q.x - g.y * w / 2, q.y + g.x * w / 2]); right.push([q.x + g.y * w / 2, q.y - g.x * w / 2]); }
      const H = Q(tH), gE = Dv(1);
      const pts = [...left, [H.x - gE.y * hw / 2, H.y + gE.x * hw / 2], [B.x, B.y], [H.x + gE.y * hw / 2, H.y - gE.x * hw / 2], ...right.reverse()];
      const dark = M.failed.includes(r.o), col = dark ? M.colours.dark : M.colours.light;
      L.polygon(pts.map((p) => map.containerPointToLatLng(p)), { renderer: svgR, color: "#ffffff", weight: 0.3, fillColor: col, fillOpacity: 0.95 })
        .bindTooltip(`${fmt(r.share_pct, r.share_pct >= 9.95 ? 0 : 1)} % of the moved charging requests went from D${r.o} to D${r.d}`, { sticky: true, className: "area-tip" })
        .addTo(L_.arrows);
    }
  }

  // district labels "D3 · industrial" outside the districts with a thin leader line (layout of the EVCN-Simulator
  // example results); during the outage with both agents the label also gives the charge allowed so far
  const labHtml = (d, v) => `<span class="district-tag">${dname(d)}${v}</span>`;
  function labels() {
    const st = mapState(), withVal = !!(st && st.showAllow);
    const key = (withVal ? "v" : "n") + "|" + S.layoutGen;
    if (!S.lab || S.lab.key !== key) S.lab = { key, pos: layoutLabels(withVal) };
    L_.labels.clearLayers();
    for (const [d, q] of Object.entries(S.lab.pos)) {
      if (q.issue) continue;
      const al = st && st.allow[d], w = al ? `${fmt(al.v, 0)} % allowed` : inOutage() && M.failed.includes(+d) ? "no power" : "", v = withVal && w ? `<br><span class="al">${w}</span>` : "";
      L.polyline([map.containerPointToLatLng(q.a), map.containerPointToLatLng(q.b)], { renderer: svgR, className: "leader", color: "#2f3d40", weight: 1, opacity: 0.9, interactive: false }).addTo(L_.labels);
      L.marker(map.containerPointToLatLng(q.c), { interactive: false, icon: L.divIcon({ className: "", html: labHtml(+d, v), iconSize: null }) }).addTo(L_.labels);
    }
  }
  function layoutLabels(withVal) {
    const ids = Object.keys(M.areas), sz = map.getSize();
    const poly = {}; for (const d of ids) poly[d] = M.areas[d].map(([x, y]) => map.latLngToContainerPoint(xy(x, y)));
    const inPoly = (pt, Pp) => { let k = false; for (let i = 0, j = Pp.length - 1; i < Pp.length; j = i++) {
      if ((Pp[i].y > pt.y) !== (Pp[j].y > pt.y) && pt.x < ((Pp[j].x - Pp[i].x) * (pt.y - Pp[i].y)) / (Pp[j].y - Pp[i].y) + Pp[i].x) k = !k; } return k; };
    const box = (q) => ({ x0: q.c.x - q.w / 2, x1: q.c.x + q.w / 2, y0: q.c.y - q.h / 2, y1: q.c.y + q.h / 2 });
    const ov = (A, B, m = 4) => A.x0 < B.x1 + m && B.x0 < A.x1 + m && A.y0 < B.y1 + m && B.y0 < A.y1 + m;
    const hitsShapes = (R) => { for (let i = 0; i <= 6; i++) for (let j = 0; j <= 3; j++) { const pt = { x: R.x0 - 3 + (R.x1 - R.x0 + 6) * i / 6, y: R.y0 - 3 + (R.y1 - R.y0 + 6) * j / 3 };
        for (const d of ids) if (inPoly(pt, poly[d])) return true; }
      for (const d of ids) for (const p of poly[d]) if (p.x > R.x0 - 3 && p.x < R.x1 + 3 && p.y > R.y0 - 3 && p.y < R.y1 + 3) return true; return false; };
    const mr = $("map").getBoundingClientRect(), forb = [];
    for (const el of [document.querySelector("#map .leaflet-control-zoom"), $("timeBanner"), $("sky"), $("legend"), document.querySelector("#map .leaflet-control-attribution")]) {
      if (!el) continue; const r = el.getBoundingClientRect(); if (!r.width) continue;
      forb.push({ x0: r.left - mr.left, x1: r.right - mr.left, y0: r.top - mr.top, y1: r.bottom - mr.top });
    }
    const probe = document.createElement("div"); probe.style.cssText = "position:absolute;left:-9999px;top:0;visibility:hidden"; document.body.appendChild(probe);
    const all = ids.flatMap((d) => poly[d]), G = { x: all.reduce((a, p) => a + p.x, 0) / all.length, y: all.reduce((a, p) => a + p.y, 0) / all.length };
    const L0 = {};
    for (const d of ids) {
      probe.innerHTML = labHtml(+d, withVal ? '<br><span class="al">100 % allowed</span>' : ""); const t = probe.firstChild;
      const w = t.offsetWidth + 2, h = t.offsetHeight + 2;
      const c = { x: poly[d].reduce((a, p) => a + p.x, 0) / poly[d].length, y: poly[d].reduce((a, p) => a + p.y, 0) / poly[d].length };
      let dx = c.x - G.x, dy = c.y - G.y; const n = Math.hypot(dx, dy) || 1; dx /= n; dy /= n;
      let O = poly[d][0], best = -Infinity; for (const p of poly[d]) { const v = (p.x - G.x) * dx + (p.y - G.y) * dy; if (v > best) { best = v; O = p; } }
      const ext = Math.abs(dx) * w / 2 + Math.abs(dy) * h / 2;
      L0[d] = { w, h, dir: { x: dx, y: dy }, O, cen: c, c: { x: O.x + dx * (ext + 22), y: O.y + dy * (ext + 22) } };
    }
    probe.remove();
    for (let it = 0; it < 400; it++) {
      let moved = false;
      for (const d of ids) {
        const q = L0[d], R = box(q);
        if (hitsShapes(R)) { q.c.x += q.dir.x * 3; q.c.y += q.dir.y * 3; moved = true; continue; }
        for (const F of forb) if (ov(R, F, 6)) {
          const fx = (F.x0 + F.x1) / 2, fy = (F.y0 + F.y1) / 2, vx = q.c.x - fx, vy = q.c.y - fy, px = -q.dir.y, py = q.dir.x, sg = vx * px + vy * py >= 0 ? 1 : -1;
          q.c.x += px * sg * 3; q.c.y += py * sg * 3; moved = true;
        }
        for (const e of ids) if (e !== d && ov(R, box(L0[e]), 6)) {
          const o = L0[e], vx = q.c.x - o.c.x, vy = q.c.y - o.c.y, n = Math.hypot(vx, vy) || 1;
          q.c.x += (vx / n) * 2; q.c.y += (vy / n) * 2; moved = true;
        }
        q.c.x = Math.max(q.w / 2 + 4, Math.min(sz.x - q.w / 2 - 4, q.c.x)); q.c.y = Math.max(q.h / 2 + 4, Math.min(sz.y - q.h / 2 - 4, q.c.y));
      }
      if (!moved) break;
    }
    const out = {};
    for (const d of ids) {
      const q = L0[d], R = box(q);
      const issue = hitsShapes(R) || forb.some((F) => ov(R, F, 2)) || ids.some((e) => e !== d && ov(R, box(L0[e]), 2));
      const a = { x: Math.max(R.x0, Math.min(R.x1, q.O.x)), y: Math.max(R.y0, Math.min(R.y1, q.O.y)) };
      const ix = q.cen.x - q.O.x, iy = q.cen.y - q.O.y, ni = Math.hypot(ix, iy) || 1;
      out[d] = { c: q.c, a, b: { x: q.O.x + ix / ni * 7, y: q.O.y + iy / ni * 7 }, issue };
    }
    return out;
  }
  map.on("zoomend", () => drawArrows());
  map.on("moveend resize", () => { S.layoutGen = (S.layoutGen || 0) + 1; labels(); });

  // ------------------------------------------------------------------ legend
  function legend() {
    const st = mapState(); let h = "";
    if (st && st.showAllow) {
      const bar = M.bar.map((b) => `<span style="background:${b.c}"></span>`).join("");
      const ticks = [30, 50, 70, 90].map((t) => `<span style="left:${(100 * (t - M.vmin)) / (M.vmax - M.vmin)}%">${t}</span>`).join("");
      h += `<div class="blk"><span class="ttl">Charge allowed since the outage began (% of the requested top up)</span><div class="bar">${bar}</div><div class="ticks">${ticks}</div></div>`;
    }
    if (st && st.showRoutes) {
      h += `<div class="blk"><span class="ttl">Public charging requests moved since the outage began: ${fmt(st.moved_pct, 0)} % of all</span>`
        + `<span class="row"><i class="sw arrow dark"></i>From District 4</span><span class="row"><i class="sw arrow light"></i>From another crowded district</span></div>`;
    }
    if (inOutage()) h += `<div class="blk"><span class="row"><i class="sw hatch"></i>District 4: no power</span></div>`;
    if (LOCAL_MAP) {   // the two rows of the dashboard of 25 Nov 2026, shown with the map file of evcar dashboard-map
      h += `<div class="blk"><span class="row"><i class="sw road"></i>Road</span><span class="row"><i class="sw station"></i>Charging station</span></div>`;
      h += `<div class="blk"><span class="row"><i class="sw home"></i>Homes of EV owners</span><span class="row"><i class="sw work"></i>Workplaces</span><span class="row"><i class="sw shop"></i>Shops and other destinations</span></div>`;
    }
    if ($("legend").innerHTML !== h) { $("legend").innerHTML = h; }
  }

  // ------------------------------------------------------------------ charts (Figure 5)
  const PLOT_CFG = { displayModeBar: false, responsive: true };
  const FMT = { uf: (v) => fmt(Math.abs(v) < 1e-9 ? 0 : v, 0), rel: (v) => (v < -1e-9 ? "−" : "") + fmt(Math.abs(v), 1), wait: (v) => fmt(Math.abs(v) < 1e-9 ? 0 : v, 0) };
  const HOV = { uf: "%{y:,.0f} %", rel: "%{y:.2f}", wait: "%{y:.1f} min" };
  const interp = (x, xs, ys) => { if (x <= xs[0]) return ys[0]; if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < x) i++; const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + f * (ys[i] - ys[i - 1]); };
  // every curve starts at the outage (0 h), as the chart of the paper; nothing is drawn before it
  const fromOnset = (s) => { const k = s.x.findIndex((v) => v >= -1e-9); return k < 0 ? { x: [], y: [] } : { x: s.x.slice(k), y: s.y.slice(k) }; };
  const series = (arm, m) => fromOnset(P.arms[arm][m]);
  // matplotlib fill_between(where, interpolate=True) between the no recovery curve and the setting, on its grid
  function gapTraces(m, ref, arm) {
    const x = [], a = [], b = [];
    for (let i = 0; i < ref.x.length; i++) {
      const yi = interp(ref.x[i], arm.x, arm.y);
      if (i) { const d0 = b[b.length - 1] - a[a.length - 1], d1 = yi - ref.y[i];
        if (d0 * d1 < 0) { const f = d0 / (d0 - d1), xc = x[x.length - 1] + f * (ref.x[i] - x[x.length - 1]), yc = a[a.length - 1] + f * (ref.y[i] - a[a.length - 1]); x.push(xc); a.push(yc); b.push(yc); } }
      x.push(ref.x[i]); a.push(ref.y[i]); b.push(yi);
    }
    const lo = b.map((v, i) => Math.min(v, a[i])), hi = b.map((v, i) => Math.max(v, a[i]));
    const loC = m === "rel" ? WORSE : BETTER, hiC = m === "rel" ? BETTER : WORSE;
    const base = { x, y: a, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false, name: "_base" };
    return [base, { x, y: lo, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: loC, hoverinfo: "skip", name: "_fill" },
            { ...base }, { x, y: hi, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: hiC, hoverinfo: "skip", name: "_fill" }];
  }
  function line(s, col, name, m, width, extra) {
    return Object.assign({ x: s.x, y: nn(s.y), mode: "lines", line: { color: col, width }, name, hovertemplate: `${HOV[m]}<extra>${name}</extra>` }, extra || {});
  }
  function paperTraces(m) {
    const T = [], arm = S.arm, A = series(arm, m), R = series("NO_EVCAR", m);
    const grid = Array.from({ length: (HI - LO) * 2 + 1 }, (_, i) => LO + i * 0.5), normal = m === "wait" ? fromOnset(P.normal_wait) : { x: grid, y: grid.map(() => 0) };
    T.push(line(normal, NORMAL_C, "Without outage", m, 1.1, { line: { color: NORMAL_C, width: 1.1, dash: "dash" }, hoverinfo: m === "wait" ? undefined : "skip" }));
    const ds = S.sel && RECV.includes(S.sel) && m === "uf" ? P.district[arm][String(S.sel)] : null;   // district detail: utilisation factor only
    if (ds) {
      const dser = fromOnset;
      T.push(line(A, REF_GREY, "Most affected district with power", m, 1.4));
      if (arm !== "NO_EVCAR") T.push(line(dser(P.district.NO_EVCAR[String(S.sel)][m]), "rgba(0,0,0,0.75)", `No recovery system, ${dlong(S.sel)}`, m, 1.1));
      T.push(line(dser(ds[m]), COL[arm], `${NAME[arm]}, ${dlong(S.sel)}`, m, 2));
      return T;
    }
    if (arm !== "NO_EVCAR") {
      T.push(...gapTraces(m, R, A));
      T.push(line(R, "rgba(0,0,0,0.75)", "No recovery system", m, 1.5));
      T.push(line(A, COL[arm], NAME[arm], m, m === "rel" ? 1.4 : 1.8));
    } else T.push(line(R, "#000000", "No recovery system", m, 1.8));
    return T;
  }
  function paperLayout(m, traces) {
    const ax = P.axes[m];
    let yt = ax.yticks, yr = ax.ylim.slice();
    if (S.sel && RECV.includes(S.sel) && m === "uf") {   // the district curves must stay inside the axis (same tick step)
      let lo = Infinity, hi = -Infinity;
      for (const t of traces) if (t.name && !t.name.startsWith("_")) for (const v of t.y) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      const padv = 0.05 * (Math.max(hi, yr[1]) - Math.min(lo, yr[0]));
      yr = [Math.min(yr[0], lo - padv), Math.max(yr[1], hi + padv)];
      const st = yt[1] - yt[0], k0 = Math.ceil(yr[0] / st - 1e-9), k1 = Math.floor(yr[1] / st + 1e-9);
      yt = []; for (let k = k0; k <= k1; k++) yt.push(Math.round(k * st * 1e6) / 1e6 + 0);
    }
    return baseLayout(yr, yt.map(FMT[m]), yt, m === "wait");
  }
  function baseLayout(yr, ytext, yvals, xtitle, ytitle) {
    const lay = { margin: { l: 58, r: 12, t: 6, b: xtitle ? 34 : 22 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false, hovermode: "x unified",
      font: { family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size: 11, color: "#2b3d40" },
      hoverlabel: { bgcolor: "#fff", bordercolor: "#c9d3d1", font: { size: 11 } },
      xaxis: { range: [LO, HI], tickvals: [0, 12, 24, 36, 48, 60, 72], ticktext: ["0", "12", "24", "36", "48", "60", "72"], zeroline: false, showgrid: true, gridcolor: "#eef2f1",
               linecolor: "#9aa", ticks: "outside", ticklen: 3, hoverformat: ".1f", title: xtitle ? { text: "Hours since the outage began", font: { size: 10.5 }, standoff: 4 } : undefined },
      yaxis: { range: yr, gridcolor: "#eef2f1", zeroline: false, linecolor: "#9aa", ticks: "outside", ticklen: 3, title: { text: ytitle || "", font: { size: 10.5 } } },
      shapes: [{ type: "rect", xref: "x", yref: "paper", x0: 0, x1: DUR, y0: 0, y1: 1, fillcolor: OUTAGE_BG, line: { width: 0 }, layer: "below" }] };
    if (yvals) { lay.yaxis.tickvals = yvals; lay.yaxis.ticktext = ytext; }
    return lay;
  }
  function addChart(holder, id, title, key) {
    const el = document.createElement("div"); el.className = "chart";
    el.innerHTML = `<h3>${title}</h3>${key ? `<div class="chart-key mini">${key}</div>` : ""}<div class="plot" id="${id}"></div>`;
    holder.appendChild(el); return id;
  }
  // curves draw up to the time bar; the axes stay fixed
  function cut(p) {
    if (S.full || S.T >= HI - 1e-6) return p.traces;   // first view with the complete curves, as EVCN-Simulator
    return p.traces.map((t) => { let n = 0; while (n < t.x.length && t.x[n] <= S.T + 1e-6) n++; const o = { ...t, x: t.x.slice(0, n), y: t.y.slice(0, n) }; if (t.customdata) o.customdata = t.customdata.slice(0, n); return o; });
  }
  function withCursor(p) {
    return { ...p.lay, shapes: p.lay.shapes.concat([{ type: "line", xref: "x", yref: "paper", x0: S.T, x1: S.T, y0: 0, y1: 1, line: { color: "#17323d", width: 1.2 } }]) };
  }
  // a chart is redrawn only after it is drawn, one redraw at a time (as EVCN-Simulator); no console errors at start
  function plot(list, id, traces, lay) { const p = { id, traces, lay, el: $(id) }; list.push(p); p.ready = Plotly.newPlot(p.el, cut(p), withCursor(p), PLOT_CFG); }
  function redrawCharts() {
    if (S.drawing) { S.redo = true; return; }
    S.drawing = true; const ps = S.plots.concat(S.morePlots);
    Promise.all(ps.map((p) => p.ready)).then(() => Promise.all(ps.filter((p) => p.el.isConnected).map((p) => Plotly.react(p.el, cut(p), withCursor(p), PLOT_CFG))))
      .catch(() => {}).then(() => { S.drawing = false; if (S.redo) { S.redo = false; redrawCharts(); } });
  }
  function renderPaper() {
    for (const p of S.plots) { try { Plotly.purge(p.id); } catch (_) {} }
    S.plots = []; $("charts").innerHTML = "";
    for (const [m, title] of [["uf", "Utilisation factor increase (%)"], ["rel", "Connection reliability change"], ["wait", "Waiting time (min)"]]) {
      const dsel = S.sel && RECV.includes(S.sel) && m === "uf";
      const key = dsel ? `<span><i style="border-color:${COL[S.arm]}"></i>${NAME[S.arm]}, ${dlong(S.sel)}</span>` + (S.arm !== "NO_EVCAR" ? `<span><i style="border-color:rgba(0,0,0,0.75)"></i>No recovery system, ${dlong(S.sel)}</span>` : "") + `<span><i class="ref"></i>Most affected district with power</span>`
        : m === "wait" ? "<span>Waiting at public charging points in the districts receiving the moved requests: the time that 95 % of charging EVs do not exceed, over a moving 4 hour window, as in the EVCAR paper</span>"
        : S.sel && m !== "uf" ? "<span>All districts receiving the moved requests together</span>" : "";
      const id = addChart($("charts"), "c_" + m, title, key), tr = paperTraces(m);
      plot(S.plots, id, tr, paperLayout(m, tr));
    }
  }

  // ------------------------------------------------------------------ panel head
  function chartKey() {
    const arm = S.arm, ln = (c, t, cls) => `<span><i class="${cls || ""}" style="${cls === "dash" ? "" : `border-color:${c}`}"></i>${t}</span>`, bx = (c, t) => `<span><i class="band" style="background:${c}"></i>${t}</span>`;
    let h = "";
    {
      h += ln(COL[arm], NAME[arm]);
      if (arm !== "NO_EVCAR") h += ln("rgba(0,0,0,0.75)", "No recovery system") + bx(BETTER, "Better than no recovery system") + bx(WORSE, "Worse than no recovery system");
    }
    h += `<span><i class="dash"></i>Without outage</span><span><i class="grey"></i>Outage</span>`;
    $("chartKey").innerHTML = h;
  }
  function titles() {
    $("viewTitle").textContent = `District 4 outage of 24 h · ${NAME[S.arm]}`;
    $("viewSub").textContent = "Districts receiving the moved public charging requests (Districts 2, 3, 5 and 6)";
  }
  function selectionBox() {
    const box = $("selection");
    if (!S.sel) { box.hidden = true; return; }
    const st = mapState(); let vals = "";
    // values for every district with power (also District 1), a line before the first 30 minutes, and what the charts show
    if (M.failed.includes(S.sel)) vals = (inOutage() ? "No power during the outage." : "Power back after the outage.") + " The charts show the districts receiving the moved public charging requests.";
    else {
      const parts = [];
      if (!st) parts.push("<span>Values appear after the first 30 minutes of the outage.</span>");
      else {
        const into = st.routes.filter((r) => r.d === S.sel).reduce((a, r) => a + r.share_pct, 0), al = st.allow[String(S.sel)];
        if (st.showAllow) parts.push(`<span>Since the outage began: charge allowed <b>${al ? fmt(al.v, 0) + " %" : "–"}</b> of the requested top up</span>`);
        if (st.showRoutes && RECV.includes(S.sel)) parts.push(`<span>${st.showAllow ? "" : "Since the outage began: "}<b>${fmt(into, 0)} %</b> of the moved public charging requests went here</span>`);
      }
      parts.push(RECV.includes(S.sel) ? "<span>The utilisation factor chart shows this district.</span>" : "<span>The charts show the districts receiving the moved public charging requests.</span>");
      vals = parts.join("");
    }
    box.innerHTML = `<b>${dlong(S.sel)}</b><span class="vals">${vals}</span><button id="selClear">Show all</button>`;
    box.hidden = false; $("selClear").onclick = () => select(S.sel);
  }


  // data sources of the example, opened from the map credit ("All data sources"), as in the EVCN-Simulator page
  const lk = (u, t) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`;
  const SRC_NOTE = "Building on EVCN-Simulator, which simulates the EVs, the charging points and the power grid from these inputs, EVCAR coordinates the recovery of the charging network during and after the outage: its two agents move charging requests to other districts and set how much charge each EV may take. The authors describe the model and its sources in the EVCAR paper.";
  const SOURCES = [
    [LOCAL_MAP ? "Road network, shown on the map" : "Road network (not shown on the map)", `Sioux Falls test network (LeBlanc et al., 1975, ${lk("https://doi.org/10.1016/0041-1647(75)90030-1", "doi:10.1016/0041-1647(75)90030-1")}), from Transportation Networks for Research, ${lk("https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls", "SiouxFalls files")} (for academic research use). Each district uses one copy of it. The network is not included in the software; ` + (LOCAL_MAP ? "the map draws it from your own copy of the six district dataset after you run evcar dashboard-map." : "to show it on the map, run evcar dashboard-map with your own copy of the six district dataset.")],
    ["EVs, travel and charging", `A reduced version of the six district case of EVCN-Simulator, ${lk("https://doi.org/10.5281/zenodo.24664738", "doi:10.5281/zenodo.24664738")}: 3,500 EVs with their weekly travel, and 268 public charging points at 132 stations.`],
    ["Power grid", `Roy Billinton Test System: Billinton et al. (1989), ${lk("https://doi.org/10.1109/59.32623", "doi:10.1109/59.32623")}; Allan et al. (1991), ${lk("https://doi.org/10.1109/59.76730", "doi:10.1109/59.76730")}; P. Bangalore (2011), master's thesis, Chalmers University of Technology, ${lk("https://publications.lib.chalmers.se/records/fulltext/152475.pdf", "PDF")}. Each district is connected to one node (bus) of the test system. EVCN-Simulator adds each district's charging load to its bus and computes the voltages and the line loading.`],
    ["Outage", `District 4 without power for 24 hours, a scenario chosen for this study.`],
  ];
  function showSources() {
    let p = $("srcPanel");
    if (!p) { p = document.createElement("div"); p.id = "srcPanel"; p.className = "src-panel"; $("mapPane").appendChild(p); }
    p.innerHTML = `<div class="src-head"><b>How this example is built: data sources, EVCN-Simulator and EVCAR · six district case</b><button id="srcClose" aria-label="Close">×</button></div>`
      + `<dl>${SOURCES.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl><p class="src-note">${SRC_NOTE}</p>`;
    p.hidden = false; $("srcClose").onclick = () => { p.hidden = true; };
  }
  document.addEventListener("click", (e) => { if (e.target && e.target.id === "srcLink") { e.preventDefault(); showSources(); } });

  // ------------------------------------------------------------------ time
  const FRAME_MS = 500;
  const SKY = [[0, [20, 25, 34]], [4.5, [20, 25, 34]], [5.5, [52, 48, 76]], [6.5, [196, 160, 150]], [7.5, [236, 222, 206]], [8.5, [243, 245, 241]],
               [17.5, [243, 245, 241]], [18.5, [236, 214, 192]], [19.5, [196, 150, 134]], [20.5, [58, 50, 78]], [21.5, [20, 25, 34]], [24, [20, 25, 34]]];
  function sky(h) {
    h = ((h % 24) + 24) % 24;
    let c = SKY[0][1];
    for (let i = 0; i < SKY.length - 1; i++) { const [h0, c0] = SKY[i], [h1, c1] = SKY[i + 1]; if (h >= h0 && h <= h1) { const g = h1 > h0 ? (h - h0) / (h1 - h0) : 0; c = c0.map((v, k) => Math.round(v + (c1[k] - v) * g)); break; } }
    const pane = $("mapPane"), day = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255 > 0.55;
    pane.style.setProperty("--map-bg", `rgb(${c.join(",")})`); pane.classList.toggle("map-day", day); pane.classList.toggle("map-night", !day);
    const sun = $("skySun"), moon = $("skyMoon"), up = h >= 6 && h < 20;
    const Pq = (s) => { const u = 1 - s; return [u * u * 10 + 2 * u * s * 100 + s * s * 190, u * u * 58 + 2 * u * s * -26 + s * s * 58]; };
    const [x, y] = Pq(up ? (h - 6) / 14 : (((h - 20) + 24) % 24) / 10);
    (up ? sun : moon).setAttribute("transform", `translate(${x.toFixed(1)},${y.toFixed(1)})`);
    sun.style.display = up ? "" : "none"; moon.style.display = up ? "none" : ""; $("sky").classList.toggle("night", !up);
  }
  function timeText(T) {
    const c = clockOf(ONSET_CLOCK + T), hm = (x) => { const t = Math.round(x * 60); return `${Math.floor(t / 60)} h ${pad(t % 60)} min`; };
    if (T < 0) return `${c} · before the outage`;
    if (T < DUR) return `${c} · outage for ${hm(T)}`;
    if (T < DUR + 0.5) return `${c} · end of the outage`;
    return `${c} · power back for ${hm(T - DUR)}`;
  }
  function marker() { const m = $("paperMark"), sc = $("scrub"), frac = (DUR - LO) / (HI - LO); m.style.left = sc.offsetLeft + 8 + frac * (sc.offsetWidth - 16) + "px"; }
  function setTime(T) {
    S.T = Math.round(Math.max(LO, Math.min(HI, T)) * 60) / 60;
    $("scrub").value = String(S.T);
    const key = (mapState() ? mapState().t : -1) + "|" + inOutage() + "|" + S.arm + "|" + S.sel;
    const txt = timeText(S.T); $("readout").textContent = txt; $("timeBanner").textContent = txt;
    const wasNight = $("mapPane").classList.contains("map-night");
    sky(ONSET_CLOCK + S.T);
    if (key !== S.mapKey || wasNight !== $("mapPane").classList.contains("map-night")) { S.mapKey = key; paintAreas(); selectionBox(); }
    redrawCharts();
  }
  const stepH = () => (Number($("speed").value) / 60) * (FRAME_MS / 1000);
  function setPlaying(on) {
    if (on && (S.full || S.T >= HI - 1e-6)) { S.T = LO; S.full = false; }   // Play from the first view starts at the outage
    S.playing = on; $("btnPlay").textContent = on ? "Pause" : "Play"; $("btnPlay").classList.toggle("on", on);
    clearTimeout(S.timer);
    if (on) { setTime(S.T); S.timer = setTimeout(tick, FRAME_MS); }
  }
  function tick() {
    if (!S.playing) return;
    const T = S.T + stepH();
    if (T >= HI) { setTime(HI); setPlaying(false); return; }
    setTime(T); S.timer = setTimeout(tick, FRAME_MS);
  }

  // ------------------------------------------------------------------ selections
  function render() { titles(); chartKey(); renderPaper(); S.mapKey = null; setTime(S.T); }
  function select(d) { S.sel = S.sel === d ? 0 : d; $("map").dataset.selected = String(S.sel); render(); }
  function setArm(a) { S.arm = a; for (const b of $("armSeg").querySelectorAll("button")) b.classList.toggle("on", b.dataset.v === a); render(); }

  // ------------------------------------------------------------------ start
  const q = new URLSearchParams(location.search);
  $("armSeg").onclick = (e) => { const v = e.target.dataset.v; if (v && v !== S.arm) setArm(v); };
  $("btnPlay").onclick = () => setPlaying(!S.playing);
  $("scrub").oninput = (e) => { S.full = false; if (S.playing) { S.playing = false; clearTimeout(S.timer); $("btnPlay").textContent = "Play"; $("btnPlay").classList.remove("on"); } setTime(parseFloat(e.target.value)); };
  $("paperMark").onclick = () => setTime(DUR);
  window.addEventListener("resize", () => { marker(); });
  document.addEventListener("keydown", (e) => { if (e.code === "Space" && e.target.tagName !== "SELECT") { e.preventDefault(); setPlaying(!S.playing); } });
  const arm0 = ["FULL", "RA_ONLY", "DA_ONLY"].includes(q.get("arm")) ? q.get("arm") : "FULL";
  if (q.get("t") !== null) { S.T = parseFloat(q.get("t")); S.full = false; }
  S.sel = parseInt(q.get("sel") || "0", 10) || 0;
  legend(); fit(); S.layoutGen = 1;
  setArm(arm0); marker();
  if (q.get("play") === "1") setPlaying(true);
  document.body.dataset.ready = "1";
  // state exposed for automated checks
  window.__v013 = { S, setTime, setArm, select, map, mapState,
    plotted: () => ({ paper: Object.fromEntries(S.plots.map((p) => [p.id, $(p.id).data.filter((t) => t.name && !t.name.startsWith("_")).map((t) => ({ name: t.name, x: Array.from(t.x), y: Array.from(t.y) }))])),
                      more: Object.fromEntries(S.morePlots.map((p) => [p.id, $(p.id).data.filter((t) => t.name).map((t) => ({ name: t.name, x: Array.from(t.x), y: Array.from(t.y) }))])) }),
    areaStyles: () => Object.fromEntries([...AREA].map(([d, p]) => [d, p.options.fillColor])),
    arrows: () => { const st = mapState(); return st ? st.routes.filter((r) => r.share_pct >= 1 - 1e-12).map((r) => [r.o, r.d, r.share_pct]) : []; },
    polePoint: (d) => { const p = map.latLngToContainerPoint(xy(...M.poles[String(d)])), r = $("map").getBoundingClientRect(); return [Math.round(r.left + p.x), Math.round(r.top + p.y + 18)]; },
    labelIssues: () => Object.values((S.lab || {}).pos || {}).filter((x) => x.issue).length };
})();
