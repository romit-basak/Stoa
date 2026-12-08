/* Stoa Explore: pick or draw a site, add local knowledge, run a day or an event, and watch it.
 *
 * Every number shown comes from an API response (docs/api/explore_api.md, docs/api/agent_api.md).
 * The page formats nothing that a figure's `text` already gives, and invents nothing when a
 * route is missing: it says so instead. Geometry the page measures itself (a drawn box's area,
 * distances along a route for drawing dots) is labelled as such or never shown.
 */
"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
  const UNAVAILABLE = "This part isn't available on this site yet.";
  const MAX_BOX_KM2 = 1.0;
  const EARTH_R = 6371008.8;
  const POLL_MS = 2000;
  const SEG_MIN_ZOOM = 16;
  const SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
  const DIV = ["#0f4a96", "#338ced", "#9dc8f7", "#d6d6d6", "#f4b4a0", "#e0664a", "#a3261b"];
  const DOT = "#e8590c";
  const MODES = ["walk", "train", "tram", "bus", "car", "rideshare", "bike"];
  const SOURCE_LABEL = { user_text: "you said", map: "map pin", default: "default", public_data: "public data" };

  const S = {
    config: {},
    replay: null,
    replayBase: "",
    replayCounts: {},
    replayLast: {},
    replayFiles: null,
    site: null,
    session: null,
    scenario: null,
    pendingKnow: {},
    formStrength: {},
    mode: null,
    pick: null,
    segCache: new Map(),
    closures: [],
    lastRun: null,
    baseRun: null,
    forecast: null,
    anim: null,
    player: null,
    ev: { venue: null, gates: [] },
    siteInfoCache: {},
    caveatSets: {},
    drawnBox: null,
  };

  // ---------------------------------------------------------------------------
  // HTTP and replay
  // ---------------------------------------------------------------------------
  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.status = status;
    }
  }

  function detailText(detail) {
    if (!detail) return "";
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => (d && d.msg) || JSON.stringify(d)).join("; ");
    return JSON.stringify(detail);
  }

  /** The replay file name for a call: method, then the path with "/" as "_", ids as X, B, S. */
  function replayName(method, path) {
    const clean = path.split("?")[0].replace(/^\/+|\/+$/g, "");
    const parts = clean ? clean.split("/") : [];
    const out = parts.map((p, i) => {
      const prev = i ? parts[i - 1] : "";
      if (prev === "sessions") return "X";
      if (prev === "bundles") return "B";
      if (prev === "sites") return "S";
      return p;
    });
    return `${method.toUpperCase()}_${out.join("_")}.json`;
  }

  async function replayFetch(method, path) {
    const name = replayName(method, path);
    const n = (S.replayCounts[name] || 0) + 1;
    S.replayCounts[name] = n;
    const file = n > 1 ? name.replace(/\.json$/, `.${n}.json`) : name;
    let data = null;
    // The manifest lists every recorded file, so a repeat that wasn't recorded reuses the last
    // response without asking the server for a file it would answer 404.
    const listed = !S.replayFiles || S.replayFiles.has(file);
    try {
      const res = listed ? await fetch(S.replayBase + file, { cache: "no-store" }) : null;
      if (res && res.ok) data = await res.json();
    } catch (_) {
      data = null;
    }
    if (data === null) {
      if (n > 1 && S.replayLast[name] !== undefined) data = S.replayLast[name];
      else throw new ApiError(`This step wasn't recorded in the replay (${name}).`, 404);
    }
    S.replayLast[name] = data;
    if (data && typeof data === "object" && data.__status) {
      throw new ApiError(detailText(data.detail) || `HTTP ${data.__status}`, data.__status);
    }
    return data;
  }

  async function http(method, base, path, body) {
    if (S.replay) return replayFetch(method, path);
    if (!base) throw new ApiError("No API address is configured for this.", 0);
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let res;
    const started = Date.now();
    try {
      res = await fetch(base + path, opts);
    } catch (e) {
      // Cloud Run's timeout answer (504 after 900 s) carries no CORS headers, so the browser
      // reports it as a failed fetch. A long wait before the failure is that, not the network.
      const mins = (Date.now() - started) / 60000;
      if (mins >= 1) {
        throw new ApiError(
          `No answer after ${Math.round(mins)} minutes: the run probably timed out on the server, ` +
            "often because another simulation was running there. Try again, or play a recorded replay.",
          504,
        );
      }
      throw new ApiError(`Couldn't reach the API (${e.message}).`, 0);
    }
    const txt = await res.text();
    let data = {};
    try {
      data = txt ? JSON.parse(txt) : {};
    } catch (_) {
      data = { detail: txt };
    }
    if (!res.ok) throw new ApiError(detailText(data.detail) || `HTTP ${res.status}`, res.status);
    return data;
  }

  const site = (method, path, body) => http(method, S.site && S.site.base, path, body);
  const sandbox = (method, path, body) => http(method, S.config.sandbox_url, path, body);
  const sess = (method, rest, body) => {
    if (!S.session) return Promise.reject(new ApiError("No session yet: choose a site first.", 0));
    return site(method, `/agent/sessions/${encodeURIComponent(S.session)}${rest}`, body);
  };

  /** True when the route itself is absent (an unknown path or method), not a refusal with a reason. */
  function routeMissing(err) {
    if (!err) return false;
    if (err.status === 405) return true;
    if (err.status === 404 && /^not found$/i.test(err.message)) return true;
    if (err.status === 503 && !err.message) return true;
    return false;
  }

  function explain(err) {
    if (routeMissing(err)) return UNAVAILABLE;
    if (err && (err.status === 409 || err.status === 503) && !err.message) return UNAVAILABLE;
    return (err && err.message) || UNAVAILABLE;
  }

  function msg(el, text, kind = "") {
    const box = typeof el === "string" ? $(el) : el;
    if (!box) return;
    box.innerHTML = text ? `<div class="msg ${kind}">${esc(text)}</div>` : "";
  }

  function status(text, kind = "") {
    const box = $("globalStatus");
    box.hidden = !text;
    box.className = `status ${kind}`;
    box.textContent = text || "";
  }

  // ---------------------------------------------------------------------------
  // Map
  // ---------------------------------------------------------------------------
  const map = L.map("map", { zoomControl: true, worldCopyJump: true }).setView([20, 0], 2);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors (ODbL)' +
      ' | Search: <a href="https://nominatim.openstreetmap.org/">Nominatim</a>',
  }).addTo(map);

  const segRenderer = L.canvas({ tolerance: 8 });
  const segLayer = L.geoJSON(null, {
    renderer: segRenderer,
    style: segStyle,
    onEachFeature: (f, layer) => {
      layer.on("click", (e) => onSegmentClick(f, layer, e));
      layer.bindTooltip(() => esc(f.properties.label || f.properties.segment_id), { sticky: true });
    },
  }).addTo(map);
  const resultLayer = L.layerGroup().addTo(map);
  const pinLayer = L.layerGroup().addTo(map);
  const venueLayer = L.layerGroup().addTo(map);
  const boxLayer = L.layerGroup().addTo(map);
  const microLayer = L.layerGroup().addTo(map);

  function closedSet() {
    const ids = new Set((S.scenario && S.scenario.closed_segments) || []);
    S.closures.forEach((c) => ids.add(c.segment_id));
    return ids;
  }

  function segStyle(f) {
    const id = f.properties.segment_id;
    if (S.pick && S.pick.set.has(id)) return { color: "#e8590c", weight: 6, opacity: 0.95 };
    if (S.preview && S.preview.has(id)) return { color: "#f59f00", weight: 5, opacity: 0.9, dashArray: "6 4" };
    if (closedSet().has(id)) return { color: "#a3261b", weight: 4, opacity: 0.9, dashArray: "4 4" };
    const active = S.pick || S.mode === "close";
    return { color: "#5d6670", weight: active ? 3 : 2, opacity: active ? 0.55 : 0.25 };
  }

  function restyleSegments() {
    segLayer.setStyle(segStyle);
  }

  function viewBbox() {
    const b = map.getBounds();
    const r = (x) => Math.round(x * 1e6) / 1e6;
    return [r(b.getWest()), r(b.getSouth()), r(b.getEast()), r(b.getNorth())];
  }

  const bboxBounds = (bb) => L.latLngBounds([bb[1], bb[0]], [bb[3], bb[2]]);

  let segTimer = null;
  let segSeq = 0;
  function scheduleSegments() {
    clearTimeout(segTimer);
    segTimer = setTimeout(loadSegments, 350);
  }

  async function loadSegments() {
    if (!S.site) return;
    if (map.getZoom() < SEG_MIN_ZOOM) {
      segLayer.clearLayers();
      if (S.pick || S.mode === "close") setModeText(`${S.modeTitle} Zoom in to see the segments.`);
      return;
    }
    const mySeq = ++segSeq;
    try {
      const fc = await site("GET", `/map/segments?bbox=${viewBbox().join(",")}`);
      if (mySeq !== segSeq) return;
      segLayer.clearLayers();
      (fc.features || []).forEach((f) => S.segCache.set(f.properties.segment_id, f));
      segLayer.addData(fc);
      if (S.pick || S.mode === "close") setModeText(S.modeTitle);
    } catch (e) {
      if (e.status === 413) {
        segLayer.clearLayers();
        if (S.pick || S.mode === "close") setModeText(`${S.modeTitle} Zoom in further to load segments.`);
      } else if (S.pick || S.mode === "close") {
        setModeText(`${S.modeTitle} ${explain(e)}`);
      }
    }
  }
  map.on("moveend", scheduleSegments);

  // ---------------------------------------------------------------------------
  // Modes on the map (picking segments, placing points)
  // ---------------------------------------------------------------------------
  function setModeText(t) {
    $("modeText").textContent = t;
  }

  function startMode(mode, title, opts = {}) {
    endMode(false);
    S.mode = mode;
    S.modeTitle = title;
    S.modeOpts = opts;
    $("modeBar").hidden = false;
    $("modeDone").hidden = !opts.done;
    setModeText(title);
    map.getContainer().style.cursor = "crosshair";
    sheet("collapsed");
    restyleSegments();
    if (mode === "pick" || mode === "close") {
      if (map.getZoom() < SEG_MIN_ZOOM) setModeText(`${title} Zoom in to see the segments.`);
      scheduleSegments();
    }
  }

  function endMode(apply) {
    const opts = S.modeOpts || {};
    const pick = S.pick;
    S.mode = null;
    S.pick = null;
    S.modeOpts = null;
    $("modeBar").hidden = true;
    map.getContainer().style.cursor = "";
    restyleSegments();
    if (apply && opts.done && pick) opts.done([...pick.set]);
    if (!apply && opts.cancel) opts.cancel();
  }

  $("modeDone").addEventListener("click", () => endMode(true));
  $("modeCancel").addEventListener("click", () => endMode(false));

  function startPick(title, initial, done) {
    startMode("pick", title, { done });
    S.pick = { set: new Set(initial || []) };
    restyleSegments();
  }

  function onSegmentClick(f, layer, e) {
    const id = f.properties.segment_id;
    if (S.mode === "pick" && S.pick) {
      L.DomEvent.stopPropagation(e);
      if (S.pick.set.has(id)) S.pick.set.delete(id);
      else S.pick.set.add(id);
      restyleSegments();
      setModeText(`${S.modeTitle} ${S.pick.set.size} picked.`);
    } else if (S.mode === "close") {
      L.DomEvent.stopPropagation(e);
      const label = f.properties.label || id;
      const div = document.createElement("div");
      div.innerHTML = `<div>${esc(label)}</div><div class="row" style="margin-top:6px"><button class="btn small primary">Close this segment</button></div>`;
      div.querySelector("button").addEventListener("click", () => {
        map.closePopup();
        closeSegment(id, label);
      });
      L.popup().setLatLng(e.latlng).setContent(div).openOn(map);
    }
  }

  map.on("click", (e) => {
    const pt = [Math.round(e.latlng.lng * 1e7) / 1e7, Math.round(e.latlng.lat * 1e7) / 1e7];
    if (S.mode === "venue") {
      setVenue({ point: pt, label: "the spot you clicked" });
      endMode(false);
    } else if (S.mode === "gate") {
      addGate(pt, $("evRole").value);
    } else if (S.mode === "choke") {
      endMode(false);
      runChokepoint(pt);
    } else if (S.mode === "shop") {
      addShop(pt, null);
      if (S.shops.length >= SHOP_MAX) endMode(false);
    }
  });

  // ---------------------------------------------------------------------------
  // Bottom sheet (phone width)
  // ---------------------------------------------------------------------------
  function sheet(state) {
    const p = $("panel");
    if (!window.matchMedia("(max-width: 720px)").matches) return;
    p.classList.remove("expanded", "collapsed");
    document.body.classList.remove("sheet-expanded", "sheet-collapsed");
    if (state) {
      p.classList.add(state);
      document.body.classList.add(`sheet-${state}`);
    }
    setTimeout(() => map.invalidateSize(), 250);
  }
  $("sheetHandle").addEventListener("click", () => {
    const p = $("panel");
    if (p.classList.contains("collapsed")) sheet(null);
    else if (p.classList.contains("expanded")) sheet("collapsed");
    else sheet("expanded");
  });

  // ---------------------------------------------------------------------------
  // Caveats and the validation banner
  // ---------------------------------------------------------------------------
  function setCaveats(group, list) {
    S.caveatSets[group] = (list || []).filter(Boolean);
    renderCaveats();
  }

  function renderCaveats() {
    const seen = new Set();
    const all = [];
    const info = S.site && S.site.info;
    if (info && info.validated === false && info.caveats && info.caveats[0]) all.push(info.caveats[0]);
    Object.values(S.caveatSets).forEach((l) => l.forEach((c) => all.push(c)));
    const out = all.filter((c) => (seen.has(c) ? false : seen.add(c)));
    $("caveats").innerHTML = out.length ? out.map((c) => `<li>${esc(c)}</li>`).join("") : '<li class="muted">None yet.</li>';
  }

  function renderValidation() {
    const b = $("validationBanner");
    const info = S.site && S.site.info;
    if (!S.site) {
      b.hidden = true;
      return;
    }
    if (!info) {
      b.hidden = false;
      b.textContent = "Site details aren't available here yet, so this page can't show whether results here are validated.";
    } else if (info.validated === false) {
      b.hidden = false;
      b.textContent = (info.caveats && info.caveats[0]) || "Results on this site are not validated.";
    } else {
      b.hidden = true;
    }
    renderCaveats();
  }

  // ---------------------------------------------------------------------------
  // Sites
  // ---------------------------------------------------------------------------
  function renderSiteList() {
    const box = $("siteList");
    const sites = S.config.sites || {};
    const keys = Object.keys(sites);
    if (!keys.length && S.config.api_url) {
      sites.default = { url: S.config.api_url, label: "Configured API" };
      keys.push("default");
      S.config.sites = sites;
    }
    if (!keys.length) {
      box.innerHTML = '<div class="muted">No prebuilt sites are configured here.</div>';
    } else {
      box.innerHTML = keys.map((k) => `<button class="btn" data-site="${esc(k)}">${esc(sites[k].label || k)}</button>`).join("");
      box.querySelectorAll("button[data-site]").forEach((btn) =>
        btn.addEventListener("click", () => {
          const k = btn.dataset.site;
          chooseSite({ key: k, label: sites[k].label || k, base: sites[k].url, kind: "prebuilt" });
        }),
      );
    }
    $("drawBox").hidden = !S.config.sandbox_url && !S.replay;
  }

  async function siteInfo(base) {
    if (S.siteInfoCache[base] !== undefined) return S.siteInfoCache[base];
    let info = null;
    try {
      info = await http("GET", base, "/site");
    } catch (_) {
      info = null;
    }
    S.siteInfoCache[base] = info;
    return info;
  }

  async function chooseSite(choice) {
    resetResults();
    resetScenarioUi();
    S.site = { ...choice, info: null };
    S.session = null;
    S.scenario = null;
    S.segCache.clear();
    segLayer.clearLayers();
    $("siteLine").textContent = `${choice.label}: loading`;
    status("");
    let info = null;
    let fallbackCenter = null;
    let siteName = null;
    try {
      info = await site("GET", "/site");
    } catch (e) {
      info = null;
      try {
        const model = await site("GET", "/model");
        fallbackCenter = model.center || null;
        siteName = model.site || null;
      } catch (_) {
        fallbackCenter = null;
      }
    }
    S.site.info = info;
    if (info && info.site) siteName = info.site;
    renderValidation();
    renderPresets();
    probeShops();
    if (info && info.bbox && choice.kind === "box") {
      L.rectangle(bboxBounds(info.bbox), { color: "#1b64be", weight: 2, fill: false, dashArray: "6 4", interactive: false }).addTo(boxLayer);
    }
    if (info && info.bbox) map.fitBounds(bboxBounds(info.bbox));
    else if (info && info.center) map.setView([info.center[1], info.center[0]], 15);
    else if (fallbackCenter) map.setView([fallbackCenter[1], fallbackCenter[0]], 16);
    try {
      const r = await site("POST", "/agent/sessions", siteName ? { site: siteName } : {});
      S.session = r.session_id;
      const label = (info && info.label) || choice.label;
      const variant = info && info.variant ? `, ${info.variant} model` : "";
      $("siteLine").textContent = `${label}${variant}`;
      $("secKnow").open = true;
      await refreshScenario();
    } catch (e) {
      $("siteLine").textContent = `${choice.label}: no session`;
      status(`Couldn't start a session: ${explain(e)}`, "error");
    }
    scheduleSegments();
  }

  // City search (Nominatim). It runs on submit only, one request per second at most, as the
  // Nominatim usage policy asks (no search-as-you-type).
  let lastNominatim = 0;
  let searchTimer = null;
  $("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(searchTimer);
    const q = $("searchInput").value.trim();
    if (!q) return;
    const wait = Math.max(300, lastNominatim + 1000 - Date.now());
    searchTimer = setTimeout(() => nominatim(q), wait);
  });

  async function nominatim(q) {
    lastNominatim = Date.now();
    const box = $("searchResults");
    box.innerHTML = '<div class="muted">Searching</div>';
    try {
      const url = `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=5&q=${encodeURIComponent(q)}`;
      const res = await fetch(url, { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const rows = await res.json();
      if (!rows.length) {
        box.innerHTML = '<div class="muted">No places found.</div>';
        return;
      }
      box.innerHTML = "";
      rows.forEach((r) => {
        const b = document.createElement("button");
        b.className = "btn small";
        b.style.textAlign = "left";
        b.textContent = r.display_name;
        b.addEventListener("click", () => pickSearchResult(r));
        box.appendChild(b);
      });
    } catch (e) {
      box.innerHTML = `<div class="msg error">Search failed (${esc(e.message)}).</div>`;
    }
  }

  async function pickSearchResult(r) {
    const box = $("searchResults");
    const lat = Number(r.lat);
    const lon = Number(r.lon);
    if (r.boundingbox) {
      const [s, n, w, e] = r.boundingbox.map(Number);
      map.flyToBounds([[s, w], [n, e]], { maxZoom: 16 });
    } else {
      map.flyTo([lat, lon], 15);
    }
    box.innerHTML = `<div class="item"><div>${esc(r.display_name)}</div><div id="searchOffer" class="row muted">Checking the prebuilt sites</div></div>`;
    const sites = S.config.sites || {};
    let match = null;
    for (const k of Object.keys(sites)) {
      const info = await siteInfo(sites[k].url);
      if (info && info.bbox) {
        const [w, s, e, n] = info.bbox;
        if (lon >= w && lon <= e && lat >= s && lat <= n) {
          match = { key: k, label: sites[k].label || k, base: sites[k].url, kind: "prebuilt" };
          break;
        }
      }
    }
    const offer = $("searchOffer");
    offer.innerHTML = "";
    if (match) {
      const b = document.createElement("button");
      b.className = "btn small primary";
      b.textContent = `Open ${match.label}`;
      b.addEventListener("click", () => chooseSite(match));
      offer.appendChild(b);
    }
    if (S.config.sandbox_url || S.replay) {
      const d = document.createElement("button");
      d.className = "btn small";
      d.textContent = "Draw an area here";
      d.addEventListener("click", startDraw);
      offer.appendChild(d);
    }
    if (!match && !S.config.sandbox_url && !S.replay) {
      offer.textContent = "No prebuilt site covers this place, and drawn areas aren't offered here.";
    }
  }

  // ---------------------------------------------------------------------------
  // Drawing a box (Leaflet.draw), capped at 1 km² with a live geodesic readout
  // ---------------------------------------------------------------------------
  /** Area of a lon/lat rectangle on the sphere, in km² (the API checks it again geodesically). */
  function boxAreaKm2(bounds) {
    const toRad = Math.PI / 180;
    const dLon = Math.abs(bounds.getEast() - bounds.getWest()) * toRad;
    const dSin = Math.abs(Math.sin(bounds.getNorth() * toRad) - Math.sin(bounds.getSouth() * toRad));
    return (EARTH_R * EARTH_R * dLon * dSin) / 1e6;
  }

  const areaText = (a) => `${a < 0.1 ? a.toFixed(3) : a.toFixed(2)} km²`;

  const AreaRectangle = L.Draw.Rectangle.extend({
    _getTooltipText() {
      if (!this._shape) return { text: "Click and drag to draw an area of at most 1 km²." };
      const a = boxAreaKm2(this._shape.getBounds());
      return { text: a > MAX_BOX_KM2 ? "Too big: at most 1 km²." : "Release to finish.", subtext: areaText(a) };
    },
    _drawShape(latlng) {
      L.Draw.Rectangle.prototype._drawShape.call(this, latlng);
      const a = boxAreaKm2(this._shape.getBounds());
      this._shape.setStyle({ color: a > MAX_BOX_KM2 ? "#a3261b" : "#1b64be" });
      $("areaReadout").textContent = `${areaText(a)}${a > MAX_BOX_KM2 ? " (too big)" : ""}`;
      if (this._tooltip) this._tooltip.updateContent(this._getTooltipText());
    },
  });

  $("dayArea").addEventListener("change", () => ($("dayAreaDraw").hidden = $("dayArea").value !== "drawn"));
  let runDrawHandler = null;
  $("dayDrawBtn").addEventListener("click", () => {
    if (!runDrawHandler) {
      runDrawHandler = new L.Draw.Rectangle(map, { showArea: false, shapeOptions: { color: "#7a1fa2", weight: 2, fillOpacity: 0.05 } });
    }
    S.drawPurpose = "run";
    sheet("collapsed");
    runDrawHandler.enable();
  });

  let drawHandler = null;
  function startDraw() {
    S.drawPurpose = "site";
    if (!drawHandler) {
      drawHandler = new AreaRectangle(map, { showArea: false, shapeOptions: { color: "#1b64be", weight: 2, fillOpacity: 0.08 } });
    }
    boxLayer.clearLayers();
    $("secSite").open = true;
    $("areaReadout").textContent = "Drag on the map.";
    sheet("collapsed");
    drawHandler.enable();
  }
  $("drawBtn").addEventListener("click", startDraw);

  map.on(L.Draw.Event.CREATED, (e) => {
    const bounds = e.layer.getBounds();
    const r6 = (x) => Math.round(x * 1e6) / 1e6;
    if (S.drawPurpose === "run") {
      sheet(null);
      if (S.runBoxLayer) map.removeLayer(S.runBoxLayer);
      S.runBoxLayer = e.layer.addTo(map);
      S.runBox = [r6(bounds.getWest()), r6(bounds.getSouth()), r6(bounds.getEast()), r6(bounds.getNorth())];
      $("dayDrawNote").textContent = "Box drawn.";
      return;
    }
    const a = boxAreaKm2(bounds);
    sheet(null);
    if (a > MAX_BOX_KM2) {
      $("areaReadout").textContent = "";
      msg("buildStatus", `That area is ${areaText(a)}. Draw one of at most 1 km².`, "error");
      return;
    }
    boxLayer.clearLayers();
    boxLayer.addLayer(e.layer);
    S.drawnBox = [r6(bounds.getWest()), r6(bounds.getSouth()), r6(bounds.getEast()), r6(bounds.getNorth())];
    $("areaReadout").textContent = areaText(a);
    const box = $("buildStatus");
    box.innerHTML = '<div class="row"><button class="btn primary small">Build this area</button><span class="hint">Area measured on the page; the API checks it again.</span></div>';
    box.querySelector("button").addEventListener("click", () => buildBox(S.drawnBox));
  });

  async function buildBox(bbox) {
    const box = $("buildStatus");
    box.innerHTML = '<div class="muted">Sending the area</div>';
    try {
      const r = await sandbox("POST", "/sites", { bbox });
      pollBox(r.site_id, Date.now());
    } catch (e) {
      msg(box, explain(e), "error");
    }
  }

  async function pollBox(siteId, started) {
    const box = $("buildStatus");
    let st;
    try {
      st = await sandbox("GET", `/sites/${encodeURIComponent(siteId)}`);
    } catch (e) {
      msg(box, explain(e), "error");
      return;
    }
    const stages = (st.stages || [])
      .map((s) => `<li>${esc(s.name)}${s.seconds != null ? ` <span class="muted">${Number(s.seconds).toFixed(1)} s</span>` : ""}</li>`)
      .join("");
    const current = st.status === "building" && st.stage ? `<li class="current">${esc(st.stage)} <span class="muted">running</span></li>` : "";
    const elapsed = st.elapsed_s != null ? `${Number(st.elapsed_s).toFixed(1)} s` : `${((Date.now() - started) / 1000).toFixed(0)} s on this page`;
    const meter = st.metering || {};
    const segs = meter.segments != null ? `<div>Segments: ${esc(meter.segments)}</div>` : "";
    const buildS = meter.build_s != null ? `<div>Build time: ${Number(meter.build_s).toFixed(1)} s</div>` : "";
    box.innerHTML = `<div class="item"><div class="row"><strong>${esc(siteId)}</strong><span class="badge">${esc(st.status)}</span></div>
      <ol class="stages">${stages}${current}</ol><div class="muted">Elapsed: ${esc(elapsed)}</div>${segs}${buildS}
      ${st.error ? `<div class="msg error">${esc(st.error)}</div>` : ""}</div>`;
    if (st.status === "ready") {
      chooseSite({
        key: siteId,
        label: st.label || `Drawn area ${siteId}`,
        base: `${S.config.sandbox_url}/sites/${encodeURIComponent(siteId)}`,
        kind: "box",
      });
      return;
    }
    if (st.status === "failed") return;
    setTimeout(() => pollBox(siteId, started), POLL_MS);
  }

  async function loadRecentBoxes() {
    if (!S.config.sandbox_url || S.replay) return;
    try {
      const r = await sandbox("GET", "/sites");
      const rows = (r.sites || []).filter((s) => s.status === "ready").slice(0, 6);
      if (!rows.length) return;
      const box = $("recentBoxes");
      box.innerHTML = "<h3>Areas built before</h3>";
      rows.forEach((s) => {
        const b = document.createElement("button");
        b.className = "btn small";
        b.textContent = s.label || s.site_id;
        b.addEventListener("click", () =>
          chooseSite({ key: s.site_id, label: s.label || s.site_id, base: `${S.config.sandbox_url}/sites/${encodeURIComponent(s.site_id)}`, kind: "box" }),
        );
        box.appendChild(b);
      });
    } catch (_) {
      // The list is a convenience; without it the page still draws and builds areas.
    }
  }

  // ---------------------------------------------------------------------------
  // Scenario and local knowledge
  // ---------------------------------------------------------------------------
  async function refreshScenario() {
    try {
      S.scenario = await sess("GET", "/scenario");
    } catch (_) {
      S.scenario = S.scenario || null;
    }
    renderKnowledge();
    restyleSegments();
  }

  function setScenario(sc) {
    if (sc && typeof sc === "object" && ("scenario_id" in sc || "event" in sc)) S.scenario = sc;
    renderKnowledge();
    restyleSegments();
  }

  function resetScenarioUi() {
    S.pendingKnow = {};
    S.formStrength = {};
    S.closures = [];
    S.ev = { venue: null, gates: [] };
    pinLayer.clearLayers();
    venueLayer.clearLayers();
    $("knowPending").innerHTML = "";
    $("knowFallback").hidden = true;
    $("knowActive").innerHTML = "None yet.";
    $("evVenue").textContent = "Optional. Without one, the venue is the centre of the gates (labelled).";
    $("evVenues").innerHTML = "";
    $("evScenario").innerHTML = "";
    $("evWalkers").hidden = true;
    renderGates();
    renderClosures();
  }

  $("knowSend").addEventListener("click", async () => {
    const text = $("knowText").value.trim();
    if (!text) {
      msg("knowPending", "Type a statement first.", "error");
      return;
    }
    $("knowSend").disabled = true;
    try {
      const r = await sess("POST", "/knowledge", { text });
      $("knowFallback").hidden = true;
      S.pendingKnow[r.change_id] = r;
      await refreshScenario();
    } catch (e) {
      if (e.status === 503 && !routeMissing(e)) showKnowledgeForm(text, e.message);
      else msg("knowPending", explain(e), "error");
    } finally {
      $("knowSend").disabled = false;
    }
  });

  function strengthPicker(name, preset) {
    return `<div class="strengths" role="radiogroup" aria-label="Strength">${["slight", "moderate", "strong"]
      .map((s) => `<label><input type="radio" name="${esc(name)}" value="${s}" ${preset === s ? "checked" : ""}/> ${s}</label>`)
      .join("")}</div>`;
  }

  function pendingList() {
    const fromScenario = (S.scenario && S.scenario.pending_adjustments) || null;
    const out = [];
    const seen = new Set();
    (fromScenario || []).forEach((p) => {
      const cached = S.pendingKnow[p.change_id] || {};
      const places = (p.places || cached.places || []).map((pl) => {
        const cp = (cached.places || []).find((c) => c.index === pl.index) || {};
        return { ...cp, ...pl, candidates: pl.candidates || cp.candidates || [] };
      });
      out.push({ ...cached, ...p, places });
      seen.add(p.change_id);
    });
    if (!fromScenario) {
      Object.values(S.pendingKnow).forEach((p) => {
        if (!seen.has(p.change_id) && !p.done) out.push(p);
      });
    }
    return out;
  }

  function renderKnowledge() {
    const sc = S.scenario || {};
    const active = sc.adjustments || [];
    $("knowActive").innerHTML = active.length
      ? active
          .map(
            (a) => `<div class="item"><div>${esc(a.statement)}</div><div class="row"><span class="badge">${esc(a.strength)}</span>
          ${a.not_applied ? `<span class="msg notice">${esc(a.not_applied)}</span>` : ""}</div></div>`,
          )
          .join("")
      : "None yet.";

    const box = $("knowPending");
    box.innerHTML = "";
    pendingList().forEach((p) => box.appendChild(pendingCard(p)));
  }

  function pendingCard(p) {
    const card = document.createElement("div");
    card.className = "item";
    const conds = p.conditions && Object.keys(p.conditions).length
      ? Object.entries(p.conditions).map(([k, v]) => `${esc(k)}: ${esc(typeof v === "object" ? JSON.stringify(v) : v)}`).join(", ")
      : "";
    const dir = p.direction === "fewer" ? "fewer people walk here" : p.direction === "more" ? "more people walk here" : esc(p.direction || "");
    const places = p.places || [];
    card.innerHTML = `<div><strong>${esc(p.statement || "Pending statement")}</strong></div>
      <div class="muted">${dir}${conds ? `; when ${conds}` : ""}</div>
      ${(p.questions || []).map((q) => `<div class="msg notice">${esc(q)}</div>`).join("")}
      <div class="places"></div>
      <div class="muted">How strong is the effect? You pick; nothing is pre-set.</div>
      ${strengthPicker(`str-${p.change_id}`, S.formStrength[p.change_id])}
      <div class="row"><button class="btn small primary" data-act="confirm">Confirm</button><button class="btn small" data-act="reject">Reject</button></div>
      <div class="out"></div>`;
    const placesBox = card.querySelector(".places");
    places.forEach((pl) => placesBox.appendChild(placeRow(p, pl)));
    const confirmBtn = card.querySelector('[data-act="confirm"]');
    const update = () => {
      const strength = card.querySelector(`input[name="str-${CSS.escape(p.change_id)}"]:checked`);
      const ready = places.every((pl) => Array.isArray(pl.segment_ids) && pl.segment_ids.length);
      confirmBtn.disabled = !(strength && ready);
      confirmBtn.title = !ready ? "Confirm every place on the map first." : !strength ? "Pick a strength first." : "";
    };
    card.querySelectorAll('input[type="radio"]').forEach((r) => r.addEventListener("change", update));
    update();
    confirmBtn.addEventListener("click", async () => {
      const strength = card.querySelector(`input[name="str-${CSS.escape(p.change_id)}"]:checked`);
      if (!strength) return;
      try {
        const sc = await sess("POST", `/changes/${encodeURIComponent(p.change_id)}/confirm`, { strength: strength.value });
        if (S.pendingKnow[p.change_id]) S.pendingKnow[p.change_id].done = true;
        setScenario(sc);
        await refreshScenario();
      } catch (e) {
        msg(card.querySelector(".out"), explain(e), "error");
      }
    });
    card.querySelector('[data-act="reject"]').addEventListener("click", async () => {
      try {
        const sc = await sess("POST", `/changes/${encodeURIComponent(p.change_id)}/reject`, {});
        if (S.pendingKnow[p.change_id]) S.pendingKnow[p.change_id].done = true;
        setScenario(sc);
        await refreshScenario();
      } catch (e) {
        msg(card.querySelector(".out"), explain(e), "error");
      }
    });
    return card;
  }

  function placeRow(p, pl) {
    const row = document.createElement("div");
    row.className = "item";
    const confirmed = Array.isArray(pl.segment_ids) && pl.segment_ids.length;
    row.innerHTML = `<div>"${esc(pl.mention)}" ${confirmed ? `<span class="badge map">confirmed on the map, ${pl.segment_ids.length} segment(s)</span>` : '<span class="badge default">needs confirming</span>'}</div>
      <div class="row cands"></div>`;
    const cands = row.querySelector(".cands");
    (pl.candidates || []).forEach((c) => {
      const b = document.createElement("button");
      b.className = "btn small";
      b.textContent = `Use ${c.label || c.place_id}`;
      b.title = "Shows the candidate on the map; you adjust and confirm with Done.";
      b.addEventListener("click", () => pickPlace(p, pl, c.segment_ids || []));
      cands.appendChild(b);
    });
    const own = document.createElement("button");
    own.className = "btn small";
    own.textContent = confirmed ? "Change on the map" : "Pick on the map";
    own.addEventListener("click", () => pickPlace(p, pl, pl.segment_ids || []));
    cands.appendChild(own);
    return row;
  }

  function pickPlace(p, pl, initial) {
    const shown = initial.filter((id) => S.segCache.has(id));
    if (initial.length && shown.length) {
      const b = L.geoJSON({ type: "FeatureCollection", features: shown.map((id) => S.segCache.get(id)) }).getBounds();
      if (b.isValid()) map.fitBounds(b, { maxZoom: 18, padding: [40, 40] });
    }
    const note = initial.length && shown.length < initial.length ? " Some candidate segments are outside the loaded view." : "";
    startPick(`Click segments for "${pl.mention}", then Done.${note}`, initial, async (ids) => {
      if (!ids.length) return;
      try {
        const sc = await sess("POST", "/places/confirm", { field: "places", change_id: p.change_id, index: pl.index, segment_ids: ids });
        if (S.pendingKnow[p.change_id]) {
          const cp = (S.pendingKnow[p.change_id].places || []).find((x) => x.index === pl.index);
          if (cp) cp.segment_ids = ids;
        }
        setScenario(sc);
        await refreshScenario();
      } catch (e) {
        msg("knowPending", explain(e), "error");
      }
    });
  }

  function showKnowledgeForm(text, reason) {
    const box = $("knowFallback");
    box.hidden = false;
    const hours = (from) => Array.from({ length: 24 }, (_, i) => (from ? i : i + 1)).map((h) => `<option value="${h}">${String(h).padStart(2, "0")}:00</option>`).join("");
    box.innerHTML = `<div class="item"><div class="msg notice">${esc(reason || "The statement parser is down.")} Use the form instead (no language model involved).</div>
      <div class="row"><button class="btn small" id="kfPick">Pick segments</button><span id="kfCount" class="muted">none picked</span></div>
      <div class="row"><label class="inline"><input type="radio" name="kfDir" value="more"/> more people</label>
      <label class="inline"><input type="radio" name="kfDir" value="fewer"/> fewer people</label></div>
      <div class="grid2"><label>From <select id="kfFrom"><option value="">pick</option>${hours(true)}</select></label>
      <label>Until <select id="kfTo"><option value="">pick</option>${hours(false)}</select></label></div>
      ${strengthPicker("kfStrength", null)}
      <button class="btn small primary" id="kfSend">Send</button><div id="kfOut"></div></div>`;
    let picked = [];
    $("kfPick").addEventListener("click", () =>
      startPick("Click the segments this is about, then Done.", picked, (ids) => {
        picked = ids;
        $("kfCount").textContent = ids.length ? `${ids.length} picked` : "none picked";
      }),
    );
    $("kfSend").addEventListener("click", async () => {
      const dir = box.querySelector('input[name="kfDir"]:checked');
      const strength = box.querySelector('input[name="kfStrength"]:checked');
      const from = $("kfFrom").value;
      const to = $("kfTo").value;
      if (!picked.length || !dir || !strength || from === "" || to === "") {
        msg("kfOut", "Pick segments, more or fewer, an hour range and a strength.", "error");
        return;
      }
      if (Number(to) <= Number(from)) {
        msg("kfOut", "The end hour must be after the start hour.", "error");
        return;
      }
      const form = { statement: text, segment_ids: picked, direction: dir.value, from_hour: Number(from), to_hour: Number(to), strength: strength.value };
      try {
        const r = await sess("POST", "/knowledge", { form });
        if (r && r.change_id) {
          S.pendingKnow[r.change_id] = r;
          S.formStrength[r.change_id] = strength.value;
        }
        box.hidden = true;
        await refreshScenario();
      } catch (e) {
        msg("kfOut", explain(e), "error");
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Day or event
  // ---------------------------------------------------------------------------
  document.querySelectorAll(".tab").forEach((t) =>
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
      $("tabDay").hidden = t.dataset.tab !== "day";
      $("tabEvent").hidden = t.dataset.tab !== "event";
    }),
  );

  $("evModes").innerHTML = MODES.map((m) => `<label>${m} <input type="number" min="0" max="100" step="1" data-mode="${m}" inputmode="decimal"/></label>`).join("");

  $("dayRun").addEventListener("click", async () => {
    const date = $("dayDate").value;
    if (!date) {
      msg("resultSummary", "Pick a date first.", "error");
      $("secResults").open = true;
      return;
    }
    const area = $("dayArea").value;
    let bbox = viewBbox();
    if (area === "drawn") {
      if (!S.runBox) {
        msg("resultSummary", "Draw the run area first.", "error");
        $("secResults").open = true;
        return;
      }
      bbox = S.runBox;
    } else if (area === "site") {
      const info = S.site && S.site.info;
      if (!info || !info.bbox) {
        msg("resultSummary", "This site doesn't report its extent, so use the view or a drawn box.", "error");
        $("secResults").open = true;
        return;
      }
      bbox = info.bbox;
    }
    // to_hour is the hour after the last one, so 24 covers the whole day.
    const body = { bbox, date, from_hour: 0, to_hour: 24 };
    $("dayRun").disabled = true;
    openResults("Running the model for every hour of that day");
    try {
      const bundle = await sess("POST", "/run", body);
      S.lastRun = { bundle, body };
      S.baseRun = { bundle, body };
      S.closures = [];
      renderClosures();
      await showRunBundle(bundle);
      $("compareBox").hidden = false;
      $("chokeBox").hidden = true;
    } catch (e) {
      const zoom = e.status === 413 || /at most/.test(e.message || "") ? " Zoom in and run again." : "";
      msg("resultSummary", explain(e) + zoom, "error");
    } finally {
      $("dayRun").disabled = false;
    }
  });

  function openResults(text) {
    $("secResults").open = true;
    stopAnimation();
    resultLayer.clearLayers();
    microLayer.clearLayers();
    $("resultFigures").innerHTML = "";
    $("legend").hidden = true;
    msg("resultSummary", text, "notice");
  }

  function resetResults() {
    stopAnimation();
    if (S.runBoxLayer) map.removeLayer(S.runBoxLayer);
    S.runBoxLayer = null;
    S.runBox = null;
    $("dayDrawNote").textContent = "No box yet.";
    resultLayer.clearLayers();
    microLayer.clearLayers();
    boxLayer.clearLayers();
    S.lastRun = null;
    S.baseRun = null;
    S.forecast = null;
    S.caveatSets = {};
    $("resultFigures").innerHTML = "";
    $("legend").hidden = true;
    $("compareBox").hidden = true;
    $("chokeBox").hidden = true;
    $("guidanceLine").hidden = true;
    msg("resultSummary", "Run a day or an event to see results here.", "notice");
    renderCaveats();
  }

  // Venue
  $("evVenueClick").addEventListener("click", () => startMode("venue", "Click the venue on the map."));
  $("evVenueList").addEventListener("click", loadVenues);

  function setVenue(v) {
    S.ev.venue = v;
    venueLayer.eachLayer((l) => l.options && l.options.isVenuePin && venueLayer.removeLayer(l));
    if (v.point) {
      L.circleMarker([v.point[1], v.point[0]], { radius: 9, color: "#7a1fa2", weight: 3, fillOpacity: 0.3, isVenuePin: true })
        .bindTooltip(`Venue: ${esc(v.label)}`)
        .addTo(venueLayer);
    }
    $("evVenue").innerHTML = `Venue: <strong>${esc(v.label)}</strong> <span class="badge map">${v.place_id ? "picked from the list" : "map pin"}</span>`;
  }

  function normaliseVenues(r) {
    const out = [];
    if (r && Array.isArray(r.features)) {
      r.features.forEach((f) => {
        const p = f.properties || {};
        const layer = L.geoJSON(f);
        const c = layer.getBounds().isValid() ? layer.getBounds().getCenter() : null;
        out.push({
          label: p.label || p.name || p.place_id,
          place_id: p.place_id || null,
          detected: !!p.detected,
          capacity: p.capacity ?? null,
          gates: p.gates || [],
          feature: f,
          point: c ? [c.lng, c.lat] : null,
        });
      });
    } else if (r && Array.isArray(r.venues)) {
      r.venues.forEach((v) =>
        out.push({ label: v.name || v.venue, place_id: v.place_id || null, detected: !!v.detected, capacity: v.capacity ?? null, gates: v.gates || [], feature: null, point: v.point || null }),
      );
    }
    return out;
  }

  async function loadVenues() {
    const box = $("evVenues");
    box.innerHTML = '<div class="muted">Loading venues</div>';
    try {
      const venues = normaliseVenues(await site("GET", "/map/venues"));
      venueLayer.clearLayers();
      if (!venues.length) {
        box.innerHTML = '<div class="muted">No venues listed or detected here. Click the map instead.</div>';
        return [];
      }
      box.innerHTML = "";
      venues.forEach((v) => {
        if (v.feature) {
          L.geoJSON(v.feature, { style: { color: "#7a1fa2", weight: 2, dashArray: v.detected ? "5 5" : null, fillOpacity: 0.08 } })
            .bindTooltip(esc(v.label))
            .addTo(venueLayer);
        } else if (v.point) {
          L.circleMarker([v.point[1], v.point[0]], { radius: 6, color: "#7a1fa2", weight: 2, fillOpacity: 0.15 }).bindTooltip(esc(v.label)).addTo(venueLayer);
        }
        const item = document.createElement("div");
        item.className = "item";
        item.innerHTML = `<div class="row"><span>${esc(v.label)} ${v.detected ? '<span class="badge default">suggestion from OpenStreetMap</span>' : ""}</span>
          <button class="btn small">Use</button></div>
          ${v.detected ? '<div class="hint">Detected venues have no capacity: type the guest count yourself.</div>' : ""}
          <div class="row gates"></div>`;
        item.querySelector("button").addEventListener("click", () => {
          if (v.point) map.setView([v.point[1], v.point[0]], Math.max(map.getZoom(), 16));
          setVenue({ place_id: v.place_id, point: v.point, label: v.label });
        });
        const gbox = item.querySelector(".gates");
        v.gates.forEach((g) => {
          const b = document.createElement("button");
          b.className = "btn small";
          b.textContent = `Add ${g.label || "entrance"} as a pin (role from above)`;
          b.addEventListener("click", () => addGate(g.point, $("evRole").value, g.label || "entrance"));
          gbox.appendChild(b);
        });
        box.appendChild(item);
      });
      return venues;
    } catch (e) {
      box.innerHTML = `<div class="msg error">${esc(explain(e))}</div>`;
      return [];
    }
  }

  // Past events: fill the form only. The presenter still sends it, so the walkers run live.
  async function loadPresets() {
    try {
      const res = await fetch("/explore_presets.json", { cache: "no-store" });
      S.presets = res.ok ? (await res.json()).presets || [] : [];
    } catch (_) {
      S.presets = [];
    }
  }

  function renderPresets() {
    const mine = (S.presets || []).filter((p) => S.site && p.site === S.site.key && (p.kind === "event" || p.kind === "fair"));
    showFair(null);
    $("evPresetBox").hidden = !mine.length;
    $("evPresetNote").textContent = "";
    $("evPreset").innerHTML = '<option value="">Fill in a past event</option>' + mine.map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
  }

  $("evPresetFill").addEventListener("click", async () => {
    const p = (S.presets || []).find((x) => x.id === $("evPreset").value);
    const note = $("evPresetNote");
    if (!p) {
      note.textContent = "Pick a past event first.";
      return;
    }
    if (p.kind === "fair") {
      showFair(p);
      return;
    }
    showFair(null);
    const f = p.form || {};
    $("evName").value = f.name || "";
    $("evCrowd").value = f.crowd ?? "";
    $("evDate").value = f.date || "";
    $("evGates").value = f.gates_open || "";
    $("evStart").value = f.start || "";
    $("evEnd").value = f.end || "";
    document.querySelectorAll("#evModes input").forEach((inp) => {
      const v = (f.modes || {})[inp.dataset.mode];
      inp.value = v === undefined ? "" : v;
    });
    S.ev.gates.forEach((g) => pinLayer.removeLayer(g.marker));
    S.ev.gates = [];
    renderGates();
    $("evScenario").innerHTML = "";
    $("evWalkers").hidden = true;
    note.textContent = "Looking up the venue and its gates on this site";
    const venues = p.venue ? await loadVenues() : [];
    const v = p.venue ? venues.find((x) => x.place_id === p.venue.place_id) : null;
    const missing = [];
    if (p.venue && !v) missing.push("the venue");
    if (v) {
      if (v.point) map.setView([v.point[1], v.point[0]], Math.max(map.getZoom(), 16));
      setVenue({ place_id: v.place_id, point: v.point, label: v.label });
      ((p.gates && p.gates.labels) || []).forEach((label) => {
        const g = v.gates.find((x) => x.label === label);
        if (g) addGate(g.point, p.gates.role || "both", label);
        else missing.push(label);
      });
    }
    note.textContent = `${p.note || ""}${missing.length ? ` Not found on this site, add by hand: ${missing.join(", ")}.` : ""} Check the form, then Set the event.`;
  });

  // Gates
  $("evGateAdd").addEventListener("click", () => startMode("gate", "Click to place entry or exit pins (role from the panel). Done when finished.", { done: () => {} }));

  function addGate(point, role, label) {
    const gate = { point: [point[0], point[1]], role, label: label || null };
    gate.marker = L.marker([point[1], point[0]], { draggable: true, title: role })
      .bindTooltip(() => `${gate.role}${gate.label ? `: ${esc(gate.label)}` : ""}`, { permanent: false })
      .addTo(pinLayer);
    gate.marker.on("dragend", () => {
      const ll = gate.marker.getLatLng();
      gate.point = [Math.round(ll.lng * 1e7) / 1e7, Math.round(ll.lat * 1e7) / 1e7];
    });
    S.ev.gates.push(gate);
    renderGates();
  }

  function renderGates() {
    const box = $("evGatesList");
    if (!S.ev.gates.length) {
      box.className = "list muted";
      box.textContent = "No pins yet. Add at least one.";
      return;
    }
    box.className = "list";
    box.innerHTML = "";
    S.ev.gates.forEach((g, i) => {
      const row = document.createElement("div");
      row.className = "item";
      row.innerHTML = `<div class="row"><span>Pin ${i + 1}${g.label ? ` (${esc(g.label)})` : ""}</span>
        <select aria-label="Role">${["entry", "exit", "both"].map((r) => `<option ${r === g.role ? "selected" : ""}>${r}</option>`).join("")}</select>
        <button class="btn small">Remove</button></div>`;
      row.querySelector("select").addEventListener("change", (e) => {
        g.role = e.target.value;
        g.marker.options.title = g.role;
      });
      row.querySelector("button").addEventListener("click", () => {
        pinLayer.removeLayer(g.marker);
        S.ev.gates.splice(i, 1);
        renderGates();
      });
      box.appendChild(row);
    });
  }

  $("evSubmit").addEventListener("click", async () => {
    const out = $("evScenario");
    const crowd = $("evCrowd").value.trim();
    const date = $("evDate").value;
    const start = $("evStart").value;
    const problems = [];
    // A date or time with a part left unset (often AM/PM) reads as "" with badInput set, so
    // name it instead of calling it missing, or silently using a default for an optional one.
    const partial = [["evDate", "the date"], ["evGates", "the gates-open time"], ["evStart", "the start time"], ["evEnd", "the end time"]]
      .filter(([id]) => $(id).validity.badInput)
      .map(([, label]) => label);
    if (partial.length) {
      msg(out, `Not finished: ${partial.join(", ")}. Fill in every part, including AM or PM.`, "error");
      return;
    }
    if (!crowd || !(Number(crowd) > 0)) problems.push("the guest count");
    if (!date) problems.push("the date");
    if (!start) problems.push("the start time");
    if (!S.ev.gates.length) problems.push("at least one entry or exit pin");
    if (problems.length) {
      msg(out, `Still needed: ${problems.join(", ")}.`, "error");
      return;
    }
    const body = { date, start, crowd: Number(crowd), gates: S.ev.gates.map((g) => ({ point: g.point, role: g.role })) };
    const name = $("evName").value.trim();
    if (name) body.name = name;
    if ($("evGates").value) body.gates_open = $("evGates").value;
    if ($("evEnd").value) body.end = $("evEnd").value;
    if (S.ev.venue) body.venue = S.ev.venue.place_id ? { place_id: S.ev.venue.place_id } : { point: S.ev.venue.point };
    const shares = {};
    let total = 0;
    let any = false;
    document.querySelectorAll("#evModes input").forEach((inp) => {
      if (inp.value.trim() !== "") {
        any = true;
        const v = Number(inp.value);
        total += v;
        if (v > 0) shares[inp.dataset.mode] = v / 100;
      }
    });
    if (!any || Math.abs(total - 100) > 0.6) {
      msg(out, "Enter how guests arrive: the shares must add up to 100.", "error");
      return;
    }
    body.arrival_modes = shares;
    $("evSubmit").disabled = true;
    msg(out, "Setting the event", "notice");
    try {
      const sc = await sess("POST", "/event", body);
      setScenario(sc);
      renderEventScenario(sc);
      $("evWalkers").hidden = false;
    } catch (e) {
      msg(out, explain(e), "error");
    } finally {
      $("evSubmit").disabled = false;
    }
  });

  function valueText(v) {
    if (v === null || v === undefined) return "not set";
    if (typeof v !== "object") return String(v);
    if (Array.isArray(v)) return v.map(valueText).join("; ");
    if ("value" in v && "source" in v) return valueText(v.value);
    if (v.confirmed) return v.confirmed.label || v.confirmed.osm || JSON.stringify(v.confirmed);
    if (v.label) return v.label;
    if (v.query && v.query.mention) return `${v.query.mention} (not confirmed)`;
    if (v.point) return `point ${v.point.join(", ")}`;
    return Object.entries(v).map(([k, x]) => `${k} ${typeof x === "object" ? JSON.stringify(x) : x}`).join(", ");
  }

  function sourceBadge(f) {
    if (!f || !f.source) return "";
    const ev = f.evidence ? `<div class="evidence">${f.source === "user_text" ? `"${esc(f.evidence)}"` : esc(f.evidence)}</div>` : "";
    return `<span class="badge ${esc(f.source)}">${esc(SOURCE_LABEL[f.source] || f.source)}</span>${ev}`;
  }

  function renderEventScenario(sc) {
    const ev = (sc && sc.event) || {};
    const rows = Object.entries(ev)
      .map(([k, f]) => {
        const isField = f && typeof f === "object" && "source" in f;
        const val = isField ? f.value : f;
        return `<div class="field-row"><span class="k">${esc(k.replace(/_/g, " "))}</span><span>${esc(valueText(val))} ${isField ? sourceBadge(f) : ""}</span></div>`;
      })
      .join("");
    const missing = (sc && sc.missing) || [];
    $("evScenario").innerHTML = `<h3>The event as the API holds it</h3>${rows || '<div class="muted">No event fields returned.</div>'}
      ${missing.length ? `<div class="msg error">Missing: ${esc(missing.join(", "))}</div>` : ""}`;
  }

  $("evWalkers").addEventListener("click", async () => {
    $("evWalkers").disabled = true;
    openResults("Sending walkers to and from the venue");
    $("guidanceLine").hidden = false;
    try {
      const bundle = await sess("POST", "/walkers", {});
      S.forecast = bundle;
      $("compareBox").hidden = true;
      $("chokeBox").hidden = false;
      await showForecastBundle(bundle);
    } catch (e) {
      msg("resultSummary", explain(e), "error");
    } finally {
      $("evWalkers").disabled = false;
    }
  });

  // ---------------------------------------------------------------------------
  // Results: figures
  // ---------------------------------------------------------------------------
  function figureIndex(bundle) {
    const bySeg = {};
    const plain = [];
    (bundle.figures || []).forEach((f) => {
      const kind = f.key.split(":")[0];
      if (f.segment_id && !kind.includes("@")) {
        (bySeg[f.segment_id] = bySeg[f.segment_id] || {})[kind] = f;
      } else if (!f.segment_id) {
        plain.push(f);
      }
    });
    const labels = {};
    (bundle.places || []).forEach((p) => (labels[p.ref] = p.label));
    return { bySeg, plain, labels };
  }

  function hoursText(bundle) {
    const h = bundle.hours || [];
    if (!h.length) return "";
    const day = h[0].slice(0, 10);
    return `${day}, ${h[0].slice(11, 16)} to ${h[h.length - 1].slice(11, 16)} (start of the last hour)`;
  }

  function renderFigures(bundle) {
    const { bySeg, plain, labels } = figureIndex(bundle);
    const top = (key) =>
      Object.entries(bySeg)
        .filter(([, f]) => f[key])
        .sort((a, b) => Math.abs(b[1][key].value) - Math.abs(a[1][key].value))
        .slice(0, 6);
    let html = "";
    const plainRows = plain.filter((f) => !f.key.startsWith("adjustment_effect"));
    if (plainRows.length) {
      html += `<table class="fig-table">${plainRows.map((f) => `<tr><td>${esc(f.key.replace(/_/g, " "))}</td><td class="num">${esc(f.text)}</td></tr>`).join("")}</table>`;
    }
    const adj = Object.values(bySeg).some((f) => f.adjusted_total);
    if (bundle.kind === "comparison") {
      const rows = top("change");
      if (rows.length) {
        html += `<h3>Largest changes</h3><table class="fig-table"><tr><td></td><td class="num">change</td><td class="num">%</td></tr>${rows
          .map(([id, f]) => `<tr><td>${esc(labels[id] || id)}</td><td class="num">${esc(f.change.text)}</td><td class="num">${esc((f.change_pct || {}).text || "")}</td></tr>`)
          .join("")}</table>`;
      }
    } else if (bundle.kind === "forecast") {
      const rows = top("walkers_peak");
      if (rows.length) {
        html += `<h3>Busiest segments with walkers</h3><table class="fig-table"><tr><td></td><td class="num">walkers, peak hour</td><td class="num">with event</td></tr>${rows
          .map(([id, f]) => `<tr><td>${esc(labels[id] || id)}</td><td class="num">${esc(f.walkers_peak.text)}</td><td class="num">${esc((f.with_event || {}).text || "")}</td></tr>`)
          .join("")}</table>`;
      }
    } else {
      const rows = top("peak");
      if (rows.length) {
        html += `<h3>Busiest segments</h3><table class="fig-table"><tr><td></td><td class="num">peak per hour</td><td class="num">day total${adj ? " (model)" : ""}</td>${adj ? '<td class="num">with your statement</td>' : ""}</tr>${rows
          .map(
            ([id, f]) =>
              `<tr><td>${esc(labels[id] || id)}</td><td class="num">${esc(f.peak.text)}</td><td class="num">${esc((f.total || {}).text || "")}</td>${adj ? `<td class="num">${esc((f.adjusted_total || {}).text || "")}</td>` : ""}</tr>`,
          )
          .join("")}</table>`;
      }
    }
    $("resultFigures").innerHTML = html;
  }

  function summaryLine(bundle, extra) {
    const parts = [bundle.model ? `Model: ${bundle.model}` : "", hoursText(bundle), extra || ""].filter(Boolean);
    $("resultSummary").innerHTML = parts.map((p) => `<div>${esc(p)}</div>`).join("");
  }

  // ---------------------------------------------------------------------------
  // Results: choropleths
  // ---------------------------------------------------------------------------
  const ramp = (t, colors) => colors[Math.max(0, Math.min(colors.length - 1, Math.floor(t * colors.length)))];

  function tooltipFor(props) {
    const v = (k) => (props[k] && props[k].text) || null;
    const lines = [`<strong>${esc(props.label || props.segment_id)}</strong>`];
    if (v("total")) lines.push(`Model: ${esc(v("total"))} people over the run`);
    if (v("peak")) lines.push(`Peak: ${esc(v("peak"))} per hour${v("peak_low") ? ` (range ${esc(v("peak_low"))} to ${esc(v("peak_high"))})` : ""}`);
    if (v("adjusted_total")) lines.push(`With your statement: ${esc(v("adjusted_total"))} people${v("adjusted_peak") ? `, peak ${esc(v("adjusted_peak"))} per hour` : ""}`);
    if (v("change")) lines.push(`Change: ${esc(v("change"))}${v("change_pct") ? ` (${esc(v("change_pct"))})` : ""}`);
    if (v("walkers_peak")) lines.push(`Walkers at peak: ${esc(v("walkers_peak"))} per hour`);
    if (v("walkers_total")) lines.push(`Walkers in total: ${esc(v("walkers_total"))}`);
    if (v("background")) lines.push(`Ordinary traffic: ${esc(v("background"))} per hour`);
    if (v("with_event")) lines.push(`With the event: ${esc(v("with_event"))} per hour`);
    return lines.join("<br>");
  }

  function geometryFeatures(ids, geo) {
    const byId = new Map();
    ((geo && geo.features) || []).forEach((f) => {
      byId.set(f.properties.segment_id, f);
      if (f.geometry) S.segCache.set(f.properties.segment_id, { type: "Feature", geometry: f.geometry, properties: { segment_id: f.properties.segment_id, label: f.properties.label } });
    });
    const feats = [];
    ids.forEach((id) => {
      const f = byId.get(id) || S.segCache.get(id);
      if (f && f.geometry) feats.push(f);
    });
    return feats;
  }

  function drawChoropleth(features, valueOf, colors, legendHtml) {
    resultLayer.clearLayers();
    const layer = L.geoJSON({ type: "FeatureCollection", features }, {
      style: (f) => valueOf(f),
      onEachFeature: (f, l) => l.bindTooltip(tooltipFor(f.properties || {}), { sticky: true }),
    });
    resultLayer.addLayer(layer);
    if (legendHtml) {
      $("legend").innerHTML = legendHtml;
      $("legend").hidden = false;
    }
    return layer;
  }

  function seqLegend(title, extra) {
    return `<div><strong>${esc(title)}</strong></div><div class="ramp" style="background:linear-gradient(90deg,${SEQ.join(",")})"></div>
      <div class="ends"><span>fewer</span><span>more</span></div>${extra ? `<div class="muted">${esc(extra)}</div>` : ""}`;
  }

  async function bundleGeojson(bundle) {
    try {
      return await sess("GET", `/bundles/${encodeURIComponent(bundle.bundle_id)}/geojson`);
    } catch (_) {
      return null;
    }
  }

  async function bundleAnimation(bundle) {
    try {
      return { anim: await sess("GET", `/bundles/${encodeURIComponent(bundle.bundle_id)}/animation`), err: null };
    } catch (e) {
      return { anim: null, err: e };
    }
  }

  async function showRunBundle(bundle) {
    summaryLine(bundle);
    renderFigures(bundle);
    setCaveats("bundle", bundle.caveats);
    setCaveats("anim", []);
    const geo = await bundleGeojson(bundle);
    if (geo) setCaveats("geo", geo.caveats);
    const { anim, err } = await bundleAnimation(bundle);
    if (anim && anim.kind === "run" && Array.isArray(anim.segments)) {
      setCaveats("anim", anim.caveats);
      startHourly(anim, geo);
      return;
    }
    const why = err ? explain(err) : UNAVAILABLE;
    if (!geo) {
      summaryLine(bundle, `Hour-by-hour animation: ${why} The map layer for this run couldn't be loaded either.`);
      return;
    }
    const feats = geo.features.filter((f) => f.geometry && f.properties.peak);
    const max = Math.max(1, ...feats.map((f) => f.properties.peak.value));
    drawChoropleth(
      feats,
      (f) => {
        const t = Math.sqrt(f.properties.peak.value / max);
        return { color: ramp(t, SEQ), weight: 2 + 6 * t, opacity: 0.9 };
      },
      SEQ,
      seqLegend("Peak hour of the run", "Relative within this run; hover for the figures."),
    );
    summaryLine(bundle, `Hour-by-hour animation: ${why} Showing each segment's peak hour instead.`);
  }

  function startHourly(anim, geo) {
    const ids = anim.segments.map((s) => s.segment_id);
    const feats = geometryFeatures(ids, geo);
    const series = new Map(anim.segments.map((s) => [s.segment_id, s]));
    const hasAdj = anim.segments.some((s) => Array.isArray(s.adjusted));
    let useAdj = false;
    let max = 1;
    anim.segments.forEach((s) => (s.total || []).concat(s.adjusted || []).forEach((v) => (max = Math.max(max, v || 0))));
    let hour = 0;
    const style = (f) => {
      const s = series.get(f.properties.segment_id);
      const arr = useAdj && s && Array.isArray(s.adjusted) ? s.adjusted : s && s.total;
      const v = arr ? arr[hour] || 0 : 0;
      const t = Math.sqrt(v / max);
      return { color: ramp(t, SEQ), weight: 2 + 6 * t, opacity: 0.92 };
    };
    const toggle = hasAdj
      ? '<div class="row" style="margin-top:6px"><label class="inline"><input type="radio" name="adjSel" value="model" checked/> model</label><label class="inline"><input type="radio" name="adjSel" value="adj"/> with your statement</label></div>'
      : "";
    const layer = drawChoropleth(feats, style, SEQ, seqLegend(`${anim.unit || "people per hour"}, this hour`, "Relative within this run; hover for the figures.") + toggle);
    document.querySelectorAll('input[name="adjSel"]').forEach((r) =>
      r.addEventListener("change", () => {
        useAdj = r.value === "adj" && r.checked;
        layer.setStyle(style);
      }),
    );
    const missing = ids.length - feats.length;
    if (missing > 0) summaryLine(S.lastRun ? S.lastRun.bundle : {}, `${missing} segment(s) have no geometry loaded, so they aren't drawn.`);
    setPlayer({
      kind: "hours",
      max: anim.hours.length - 1,
      speeds: [["0.5", "0.5 h/s"], ["1", "1 h/s"], ["2", "2 h/s"], ["4", "4 h/s"]],
      defaultSpeed: "1",
      label: (i) => (anim.hours[i] || "").slice(11, 16),
      onChange: (i) => {
        hour = i;
        layer.setStyle(style);
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Player (time slider, play/pause, speed)
  // ---------------------------------------------------------------------------
  let rafId = null;
  function setPlayer(p) {
    stopAnimation(false);
    S.player = { ...p, value: 0, playing: false, last: null, acc: 0 };
    $("player").hidden = false;
    $("timeSlider").max = String(p.max);
    $("timeSlider").step = p.kind === "hours" ? "1" : "any";
    $("timeSlider").value = "0";
    $("speedSel").innerHTML = p.speeds.map(([v, l]) => `<option value="${v}" ${v === p.defaultSpeed ? "selected" : ""}>${l}</option>`).join("");
    $("playBtn").textContent = "Play";
    playerSet(0);
  }

  function playerSet(v) {
    const p = S.player;
    if (!p) return;
    p.value = Math.max(0, Math.min(p.max, v));
    $("timeSlider").value = String(p.kind === "hours" ? Math.floor(p.value) : p.value);
    $("clock").textContent = p.label(p.kind === "hours" ? Math.floor(p.value) : p.value);
    p.onChange(p.kind === "hours" ? Math.floor(p.value) : p.value);
  }

  function tick(ts) {
    const p = S.player;
    if (!p || !p.playing) return;
    if (p.last !== null) {
      const dt = (ts - p.last) / 1000;
      const speed = Number($("speedSel").value) || 1;
      let next = p.value + dt * speed;
      if (next >= p.max) {
        next = p.max;
        p.playing = false;
        $("playBtn").textContent = "Play";
      }
      if (p.kind === "hours") {
        const before = Math.floor(p.value);
        p.value = next;
        if (Math.floor(next) !== before) playerSet(next);
      } else {
        playerSet(next);
      }
    }
    p.last = ts;
    if (p.playing) rafId = requestAnimationFrame(tick);
  }

  $("playBtn").addEventListener("click", () => {
    const p = S.player;
    if (!p) return;
    if (p.playing) {
      p.playing = false;
      $("playBtn").textContent = "Play";
      return;
    }
    if (p.value >= p.max) playerSet(0);
    p.playing = true;
    p.last = null;
    $("playBtn").textContent = "Pause";
    rafId = requestAnimationFrame(tick);
  });
  $("timeSlider").addEventListener("input", (e) => playerSet(Number(e.target.value)));

  function stopAnimation(hide = true) {
    if (S.player) S.player.playing = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = null;
    canvas.setDrawer(null);
    if (hide) {
      S.player = null;
      $("player").hidden = true;
    }
  }

  // ---------------------------------------------------------------------------
  // Canvas overlay for walker dots and microsimulation agents
  // ---------------------------------------------------------------------------
  const canvas = (() => {
    const el = document.createElement("canvas");
    el.className = "anim-canvas";
    map.getContainer().appendChild(el);
    const ctx = el.getContext("2d");
    let drawer = null;
    const resize = () => {
      const s = map.getSize();
      const dpr = window.devicePixelRatio || 1;
      el.width = s.x * dpr;
      el.height = s.y * dpr;
      el.style.width = `${s.x}px`;
      el.style.height = `${s.y}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      redraw();
    };
    const redraw = () => {
      const s = map.getSize();
      ctx.clearRect(0, 0, s.x, s.y);
      if (drawer) drawer(ctx);
    };
    map.on("resize", resize);
    map.on("move", redraw);
    map.on("zoomstart", () => (el.style.visibility = "hidden"));
    map.on("zoomend", () => {
      if (drawer && drawer.reproject) drawer.reproject();
      el.style.visibility = "visible";
      redraw();
    });
    resize();
    return {
      setDrawer(d) {
        drawer = d;
        redraw();
      },
      redraw,
    };
  })();

  function haversine(a, b) {
    const toRad = Math.PI / 180;
    const dLat = (b[1] - a[1]) * toRad;
    const dLon = (b[0] - a[0]) * toRad;
    const s = Math.sin(dLat / 2) ** 2 + Math.cos(a[1] * toRad) * Math.cos(b[1] * toRad) * Math.sin(dLon / 2) ** 2;
    return 2 * EARTH_R * Math.asin(Math.sqrt(s));
  }

  function addSeconds(stamp, secs) {
    const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?/.exec(stamp || "");
    if (!m) return "--:--";
    const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +(m[6] || 0)) + secs * 1000);
    const pad = (x) => String(x).padStart(2, "0");
    return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
  }

  /** Spawn times for one route: dots start whenever the running total of starts/people_per_dot passes a whole number. */
  function spawnTimes(starts, ppd, blockS) {
    const out = [];
    let acc = 0;
    starts.forEach((s, b) => {
      const before = Math.floor(acc + 1e-9);
      acc += (s || 0) / ppd;
      const n = Math.floor(acc + 1e-9) - before;
      for (let j = 0; j < n; j++) out.push(b * blockS + ((j + 0.5) / n) * blockS);
    });
    return out;
  }

  /** Dense per-block starts from [block, people] pairs. */
  function denseStarts(pairs, nb) {
    const out = new Array(nb).fill(0);
    (pairs || []).forEach(([b, n]) => {
      if (b >= 0 && b < nb) out[b] += n;
    });
    return out;
  }

  /** A route's polyline from its paths in walking order, each flipped to join the last, and each path's first and last vertex in it. */
  function joinLines(lines) {
    const out = [];
    const spans = [];
    const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
    lines.forEach((line, k) => {
      let c = line;
      if (!c || c.length < 2) {
        spans.push(null);
        return;
      }
      const first = Math.max(out.length - 1, 0);
      if (out.length) {
        const last = out[out.length - 1];
        if (d2(c[c.length - 1], last) < d2(c[0], last)) c = c.slice().reverse();
        for (let i = 1; i < c.length; i++) out.push(c[i]);
      } else {
        const nxt = lines[k + 1];
        if (nxt && nxt.length > 1) {
          const near = (p) => Math.min(d2(p, nxt[0]), d2(p, nxt[nxt.length - 1]));
          if (near(c[0]) < near(c[c.length - 1])) c = c.slice().reverse();
        }
        for (const p of c) out.push(p);
      }
      spans.push([first, out.length - 1]);
    });
    return { coords: out, spans };
  }

  /** A number in [0, 1) from three integers, the same on every frame, so a dot keeps its stops. */
  function unit(a, b, c) {
    let h = Math.imul(a + 1, 0x9e3779b1) ^ Math.imul(b + 0x7f4a7c15, 0x85ebca77) ^ Math.imul(c + 3, 0xc2b2ae3d);
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  /**
   * Where dot `di` of route `ri` is, `e` seconds after setting off: [distance along the line, stopped], or null once it has arrived.
   * It walks at v (line units a second) and stands still for the whole of each stop it makes; each stop is made by its `share` of the dots.
   */
  function dotAt(e, v, total, stops, ri, di) {
    let paused = 0;
    for (let j = 0; j < stops.length; j++) {
      const s = stops[j];
      if (unit(ri, di, j) >= s.share) continue;
      const reach = s.d / v + paused;
      if (e < reach) break;
      if (e < reach + s.secs) return [s.d, true];
      paused += s.secs;
    }
    const d = (e - paused) * v;
    return d > total ? null : [d, false];
  }

  function lowerBound(arr, x) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  async function showForecastBundle(bundle) {
    summaryLine(bundle);
    renderFigures(bundle);
    setCaveats("bundle", bundle.caveats);
    setCaveats("anim", []);
    const geo = await bundleGeojson(bundle);
    if (geo) setCaveats("geo", geo.caveats);
    const { anim, err } = await bundleAnimation(bundle);
    if (anim && anim.kind === "forecast" && Array.isArray(anim.routes)) {
      setCaveats("anim", anim.caveats);
      startForecast(anim, geo);
      return;
    }
    const why = err ? explain(err) : UNAVAILABLE;
    if (geo) {
      const feats = geo.features.filter((f) => f.geometry && f.properties.walkers_peak);
      const max = Math.max(1, ...feats.map((f) => f.properties.walkers_peak.value));
      drawChoropleth(
        feats,
        (f) => {
          const t = Math.sqrt(f.properties.walkers_peak.value / max);
          return { color: ramp(t, SEQ), weight: 2 + 6 * t, opacity: 0.9 };
        },
        SEQ,
        seqLegend("Walkers at each segment's peak hour", "Relative within this forecast; hover for the figures."),
      );
    }
    summaryLine(bundle, `Moving walkers: ${why}${geo ? " Showing the walkers' peak hour per segment instead." : ""}`);
  }

  function startForecast(anim, geo, opts = {}) {
    const blockS = (anim.block_minutes || 5) * 60;
    const speed = anim.speed_mps || 1.3;
    const ppd = anim.people_per_dot || 1;
    const nb = (anim.blocks || []).length;
    const lines = anim.lines || [];
    // A route carries its own `geometry`, or `segs`: indices into the shared `lines`.
    const routes = anim.routes
      .map((r, ri) => {
        let coords = null;
        let spans = null;
        if (r.geometry && Array.isArray(r.geometry.coordinates)) coords = r.geometry.coordinates;
        else if (Array.isArray(r.segs)) ({ coords, spans } = joinLines(r.segs.map((i) => lines[i])));
        if (!coords || coords.length < 2) return null;
        const cum = [0];
        for (let i = 1; i < coords.length; i++) cum.push(cum[i - 1] + haversine(coords[i - 1], coords[i]));
        const geomLen = cum[cum.length - 1] || 1;
        const walkS = (r.length_m || geomLen) / speed;
        // Stops at stalls: each at the middle of its path.
        const stops = (r.stops || [])
          .filter((s) => spans && spans[s[0]])
          .map(([j, share, secs]) => ({ d: (cum[spans[j][0]] + cum[spans[j][1]]) / 2, share, secs }));
        const duration = walkS + stops.reduce((a, s) => a + s.secs, 0);
        const starts = Array.isArray(r.starts) ? r.starts : denseStarts(r.start_blocks, nb);
        return { ri, coords, cum, geomLen, v: geomLen / walkS, stops, duration, spawns: spawnTimes(starts, ppd, blockS), pts: null };
      })
      .filter(Boolean);
    const reproject = () => routes.forEach((x) => (x.pts = x.coords.map((c) => map.latLngToLayerPoint([c[1], c[0]]))));
    reproject();
    const maxDur = Math.max(0, ...routes.map((x) => x.duration));
    const total = (anim.blocks || []).length * blockS + maxDur;

    // Segment shading under the dots, per 5-minute block.
    const ids = (anim.segments || []).map((s) => s.segment_id);
    const feats = geometryFeatures(ids, geo);
    const series = new Map((anim.segments || []).map((s) => [s.segment_id, s.walkers || []]));
    let max = 1;
    series.forEach((arr) => arr.forEach((v) => (max = Math.max(max, v || 0))));
    let block = 0;
    const style = (f) => {
      const arr = series.get(f.properties.segment_id) || [];
      const t = Math.sqrt((arr[block] || 0) / max);
      return { color: ramp(t, SEQ), weight: 2 + 5 * t, opacity: 0.55 + 0.4 * t };
    };
    const legend = `<div><span class="dot"></span>${ppd === 1 ? "each dot = one walker (expected)" : `each dot = ${esc(ppd)} expected walkers`}</div>` + seqLegend(opts.title || "Walkers on the segment, this 5 minutes", "Dots follow sampled routes; no individual is tracked.") + (opts.legendExtra || "");
    const layer = drawChoropleth(feats, style, SEQ, legend);

    let t = 0;
    const drawer = (ctx) => {
      const off = map.layerPointToContainerPoint([0, 0]);
      const R = 2.6;
      const stopped = [];
      ctx.fillStyle = DOT;
      ctx.globalAlpha = 0.85;
      // One path for all the dots: far faster than a fill per dot.
      ctx.beginPath();
      routes.forEach((x) => {
        const from = lowerBound(x.spawns, t - x.duration);
        for (let i = from; i < x.spawns.length && x.spawns[i] <= t; i++) {
          const at = dotAt(t - x.spawns[i], x.v, x.geomLen, x.stops, x.ri, i);
          if (!at) continue;
          let k = lowerBound(x.cum, at[0]);
          if (k <= 0) k = 1;
          if (k >= x.cum.length) k = x.cum.length - 1;
          const f = Math.max(0, Math.min(1, (at[0] - x.cum[k - 1]) / (x.cum[k] - x.cum[k - 1] || 1)));
          const a = x.pts[k - 1];
          const b = x.pts[k];
          const px = a.x + (b.x - a.x) * f + off.x;
          const py = a.y + (b.y - a.y) * f + off.y;
          if (at[1]) {
            stopped.push(px, py);
          } else {
            ctx.moveTo(px + R, py);
            ctx.arc(px, py, R, 0, Math.PI * 2);
          }
        }
      });
      ctx.fill();
      if (stopped.length) {
        ctx.fillStyle = opts.stoppedColour || DOT;
        ctx.beginPath();
        for (let i = 0; i < stopped.length; i += 2) {
          ctx.moveTo(stopped[i] + R, stopped[i + 1]);
          ctx.arc(stopped[i], stopped[i + 1], R, 0, Math.PI * 2);
        }
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (opts.extraDraw) opts.extraDraw(ctx, off, block);
    };
    drawer.reproject = () => {
      reproject();
      if (opts.extraReproject) opts.extraReproject();
    };
    canvas.setDrawer(drawer);
    setPlayer({
      kind: "clock",
      max: total,
      speeds: [["30", "30x"], ["60", "60x"], ["120", "120x"], ["300", "300x"]],
      defaultSpeed: "60",
      label: (v) => addSeconds(anim.blocks[0], v).slice(0, 5),
      onChange: (v) => {
        t = v;
        const nb = Math.min((anim.blocks || []).length - 1, Math.floor(v / blockS));
        if (nb !== block) {
          block = Math.max(0, nb);
          layer.setStyle(style);
        }
        canvas.setDrawer(drawer);
      },
    });
    canvas.setDrawer(drawer);
  }

  // ---------------------------------------------------------------------------
  // Campus fair (a preset of kind "fair"): zone-hopping walkers, run live
  // ---------------------------------------------------------------------------
  // Okabe-Ito colours, colour-blind safe; every zone also carries a text label.
  const CATEGORY_COLOURS = {
    "Greek life": "#CC79A7",
    "Sports and outdoors": "#009E73",
    Faith: "#56B4E9",
    "Cultural and identity": "#E69F00",
    "Arts and performance": "#D55E00",
    "Service and advocacy": "#0072B2",
    "Professional and academic": "#555555",
    "Games and hobbies": "#8C564B",
    "Media and publications": "#B8A400",
    "Campus offices and government": "#999999",
  };
  const catColour = (c) => CATEGORY_COLOURS[c] || "#777777";
  const STALL_DOT = "#6a3d9a";
  const COURSE = "#c2185b";

  const FAIR_HINT =
    "No attendance is published: the number is an assumption you can change. Walkers go in blind, picking zones by how many tables they have, and spend their time there at the stalls. Someone walking past a stall in a zone they didn't pick stops for about a minute with the chance above.";

  function showFair(p) {
    S.fairPreset = p;
    $("fairBox").hidden = !p;
    $("evCustom").hidden = !!p;
    if (!p) return;
    const f = p.form || {};
    $("fairTitle").textContent = p.label;
    $("fairMeta").textContent = p.note || "";
    // Only the inputs the preset lists (a race has no "living on campus").
    const inputs = p.inputs || ["crowd", "on_campus", "stop"];
    $("fairCrowdRow").hidden = !inputs.includes("crowd");
    $("fairShareRow").hidden = !inputs.includes("on_campus");
    $("fairStopRow").hidden = !inputs.includes("stop");
    $("fairCrowdLabel").textContent = p.crowd_label || "Attendees";
    $("fairHint").textContent = p.hint || FAIR_HINT;
    $("fairRun").textContent = p.run_label || "Run fair walkers";
    $("fairCrowd").value = f.crowd ?? "";
    $("fairShare").value = f.on_campus_pct ?? "";
    $("fairStop").value = f.stop_pct ?? "";
    $("evPresetNote").textContent = `Check the numbers, then ${p.run_label || "Run fair walkers"}.`;
  }

  $("fairBack").addEventListener("click", () => {
    $("evPreset").value = "";
    $("evPresetNote").textContent = "";
    showFair(null);
  });

  $("fairRun").addEventListener("click", async () => {
    const p = S.fairPreset;
    if (!p) return;
    const crowdEl = $("fairCrowd");
    const shareEl = $("fairShare");
    const crowd = $("fairCrowdRow").hidden ? "" : crowdEl.value.trim();
    const share = $("fairShareRow").hidden ? "" : shareEl.value.trim();
    if (crowd && !(Number(crowd) >= 1)) {
      msg("evPresetNote", "Attendees must be a whole number above 0.", "error");
      return;
    }
    if (share && !(Number(share) >= 0 && Number(share) <= 100)) {
      msg("evPresetNote", "Living on campus is a percentage from 0 to 100.", "error");
      return;
    }
    const stop = $("fairStopRow").hidden ? "" : $("fairStop").value.trim();
    if (stop && !(Number(stop) >= 0 && Number(stop) <= 50)) {
      msg("evPresetNote", "Passers-by stopping is a percentage from 0 to 50.", "error");
      return;
    }
    const body = { event: p.event };
    if (crowd) body.crowd = Math.round(Number(crowd));
    if (share) body.on_campus_share = Number(share) / 100;
    if (stop) body.passer_stop_chance = Number(stop) / 100;
    $("fairRun").disabled = true;
    openResults(p.kind === "fair" && p.run_label ? `${p.run_label}: running` : "Running the fair's walkers");
    $("guidanceLine").hidden = false;
    $("compareBox").hidden = true;
    $("chokeBox").hidden = true;
    S.forecast = null;
    try {
      const r = await sess("POST", "/fair", body);
      showFairResult(r);
    } catch (e) {
      msg("resultSummary", explain(e), "error");
    } finally {
      $("fairRun").disabled = false;
    }
  });

  function showFairResult(r) {
    const fig = Object.fromEntries((r.figures || []).map((f) => [f.key, f]));
    const words = r.words || {};
    const zones = r.zones || [];
    const top = zones[0];
    const hasStalls = zones.some((z) => (z.stalls || []).length);
    const hasTables = zones.some((z) => z.tables !== null && z.tables !== undefined);
    const peak = fig.in_zones_peak || fig.at_tables_peak || {};
    const lines = [
      `${esc(r.date)}, ${esc(r.start)} to ${esc(r.end)}: ${esc((fig.attendees || {}).text || "")} ${esc(words.people || "attendees")} (${esc(SOURCE_LABEL[(r.inputs.crowd || {}).source] || "")}), ${esc(peak.text || "")} ${esc(words.in_zones || "at the tables")} at the busiest moment (${esc((fig.peak_time || {}).text || "")}).`,
    ];
    const st = (r.stations && r.stations.stations) || [];
    if (st.length && !hasStalls) {
      lines.push(`Leaving by T: ${st.map((x) => `${esc(x.station)} ${x.total.toLocaleString()}`).join(", ")}.`);
    } else if (top) {
      lines.push(
        `<strong>${esc(top.zone)}</strong>${top.mostly ? ` (mostly ${esc(top.mostly.toLowerCase())})` : ""} gets the most people who didn't pick it: ${top.walked_through.toLocaleString()} walked along its tables on the way somewhere else${top.stopped_in_passing ? `, and ${top.stopped_in_passing.toLocaleString()} of them stopped at a stall` : ""}, against ${top.chose_it.toLocaleString()} who chose it.`,
      );
    }
    $("resultSummary").innerHTML = lines.map((l) => `<div>${l}</div>`).join("");
    const rows = zones
      .map(
        (z) =>
          `<tr><td><span class="swatch" style="background:${catColour(z.mostly)}"></span>${esc(z.zone)}<div class="muted">${esc(z.mostly || "")}</div></td>${hasTables ? `<td class="num">${z.tables}</td>` : ""}<td class="num">${z.chose_it.toLocaleString()}</td><td class="num">${z.walked_through.toLocaleString()}</td>${hasStalls ? `<td class="num">${(z.stopped_in_passing || 0).toLocaleString()}</td>` : ""}</tr>`,
      )
      .join("");
    const slots = ((r.stations && r.stations.slots) || []).map((t) => t.slice(11, 16));
    const stationRows = st
      .map((x) => {
        const k = x.per_slot.indexOf(Math.max(...x.per_slot));
        const kinds = Object.entries(x.by_kind || {})
          .map(([kk, n]) => `${n.toLocaleString()} ${kk === "finisher" ? "runners" : "spectators"}`)
          .join(", ");
        return `<tr><td>${esc(x.station)}<div class="muted">${esc(kinds)}</div></td><td class="num">${x.total.toLocaleString()}</td><td class="num">${esc(slots[k] || "")}</td></tr>`;
      })
      .join("");
    $("resultFigures").innerHTML = `<h3>${esc(words.zones_title || "Zones, by people who walked through without picking them")}</h3>
      <table class="fig-table"><tr><td></td>${hasTables ? '<td class="num">stalls</td>' : ""}<td class="num">${esc(words.chose || "chose it")}</td><td class="num">${esc(words.through || "walked through")}</td>${hasStalls ? '<td class="num">stopped in passing</td>' : ""}</tr>${rows}</table>
      ${hasStalls ? `<p class="hint">"Walked through" means seeing a zone's tables in passing, and "stopped in passing" stopping at one of its stalls without having picked the zone: visible impressions, not visits to any club. Club categories are our grouping of the organisers' table list.</p>` : ""}
      ${stationRows && !hasStalls ? `<h3>Leaving by T</h3><table class="fig-table"><tr><td></td><td class="num">people</td><td class="num">busiest half hour</td></tr>${stationRows}</table>` : ""}`;
    setCaveats("bundle", r.caveats);
    setCaveats("anim", []);
    const cats = [...new Set(zones.map((z) => z.mostly).filter(Boolean))];
    const legendExtra =
      (hasStalls
        ? `<div><span class="dot" style="background:${STALL_DOT}"></span>at a stall: people who chose the zone, and passers-by stopping for a minute or so (same scale)</div><div><span class="stall-mark"></span>stall, spread evenly (positions aren't published)</div>`
        : `<div><span class="dot" style="background:${STALL_DOT}"></span>${esc(words.in_zones || "in a zone")} (same scale)</div>`) +
      (cats.length ? `<div class="cat-legend"><strong>Zones, by their most common clubs</strong>${cats.map((c) => `<div><span class="swatch" style="background:${catColour(c)}"></span>${esc(c)}</div>`).join("")}</div>` : "") +
      (r.course ? `<div><span class="swatch" style="background:${COURSE}"></span>closed course (crossable only at marked points)</div>` : "");
    // People at each zone's stalls: dots placed on its stall spots, as many as that 5 minutes holds.
    const atStalls = (r.animation && r.animation.at_stalls) || {};
    const ppd = (r.animation && r.animation.people_per_dot) || 1;
    // Stalls where there are some, else the zone's standing spots (a race's spectators).
    const spotsOf = (z) => ((z.stalls || []).length ? z.stalls : z.spots || []);
    const stallZones = zones.filter((z) => spotsOf(z).length && atStalls[z.zone]).map((z) => ({ z, pts: null }));
    const projectStalls = () => stallZones.forEach((x) => (x.pts = spotsOf(x.z).map((c) => map.latLngToLayerPoint([c[1], c[0]]))));
    projectStalls();
    const drawStalls = (ctx, off, block) => {
      ctx.fillStyle = STALL_DOT;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      stallZones.forEach((x) => {
        const n = Math.round(((atStalls[x.z.zone] || [])[block] || 0) / ppd);
        const m = x.pts.length;
        for (let j = 0; j < n; j++) {
          const p = x.pts[(j * 7) % m];
          const ring = Math.floor(j / m);
          const ang = j * 2.39996;
          const rad = ring ? 3 + 3 * ring : 0;
          const cx = p.x + off.x + Math.cos(ang) * rad;
          const cy = p.y + off.y + Math.sin(ang) * rad;
          ctx.moveTo(cx + 2.4, cy);
          ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
        }
      });
      ctx.fill();
      ctx.globalAlpha = 1;
    };
    const title = hasStalls ? "People on the path, this 5 minutes (walking or at the stalls)" : `People on the path, this 5 minutes (walking or ${words.in_zones || "in a zone"})`;
    startForecast(r.animation, r.geojson, { title, legendExtra, extraDraw: drawStalls, extraReproject: projectStalls, stoppedColour: STALL_DOT });
    const zoneLayer = L.layerGroup();
    zones.forEach((z) => {
      const tip = `<strong>${esc(z.zone)}</strong>${hasStalls ? `<br>${z.tables} stalls` : ""}${Object.entries(z.categories || {})
        .map(([c, n]) => `<br>${esc(c)}: ${n}`)
        .join("")}<br>${esc(words.chose || "chose it")}: ${z.chose_it.toLocaleString()}<br>${esc(words.through || "walked through")}: ${z.walked_through.toLocaleString()}${hasStalls ? `<br>Stopped in passing: ${(z.stopped_in_passing || 0).toLocaleString()}` : ""}`;
      L.geoJSON(z.paths, { style: { color: catColour(z.mostly), weight: 9, opacity: 0.45 } }).bindTooltip(tip, { sticky: true }).addTo(zoneLayer);
      (z.stalls || []).forEach((c) => L.circleMarker([c[1], c[0]], { radius: 2, color: "#333", weight: 1, fillColor: "#fff", fillOpacity: 1, interactive: false }).addTo(zoneLayer));
      if (z.centre) {
        L.marker([z.centre[1], z.centre[0]], { opacity: 0, interactive: false })
          .bindTooltip(`${esc(z.zone)}${hasStalls ? ` · ${z.tables} stalls` : ""}${z.mostly ? `<br><span class="muted">${esc(z.mostly)}</span>` : ""}`, { permanent: true, direction: "center", className: "zone-label" })
          .addTo(zoneLayer);
      }
    });
    if (r.course) {
      L.geoJSON(r.course, {
        filter: (f) => (f.properties || {}).part === "course",
        style: { color: COURSE, weight: 5, opacity: 0.8, dashArray: "8 6" },
        interactive: false,
      }).addTo(zoneLayer);
      (r.course.features || [])
        .filter((f) => (f.properties || {}).part === "finish")
        .forEach((f) => {
          const c = f.geometry.coordinates;
          L.circleMarker([c[1], c[0]], { radius: 6, color: "#111", weight: 2, fillColor: "#fff", fillOpacity: 1 }).bindTooltip("Finish", { permanent: true, direction: "top", className: "zone-label" }).addTo(zoneLayer);
        });
    }
    resultLayer.addLayer(zoneLayer);
    const all = zones.filter((z) => z.centre).map((z) => [z.centre[1], z.centre[0]]);
    if (all.length) map.fitBounds(L.latLngBounds(all).pad(0.25));
  }

  // ---------------------------------------------------------------------------
  // Store siting: POST /storefronts/compare (sites with a visibility build)
  // ---------------------------------------------------------------------------
  const SHOP_MAX = 5;
  // Okabe-Ito, colour-blind safe, in a fixed order by candidate.
  const SHOP_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"];
  S.shops = [];
  const shopLayer = L.layerGroup().addTo(map);

  /** Show the section only where the API serves storefronts: a body-less POST answers 422 there. */
  async function probeShops() {
    $("secShop").hidden = true;
    S.shops.forEach((x) => shopLayer.removeLayer(x.marker));
    S.shops = [];
    renderShops();
    const mine = (S.presets || []).filter((p) => S.site && p.site === S.site.key && p.kind === "storefront");
    $("shopPresetBox").hidden = !mine.length;
    $("shopPreset").innerHTML = '<option value="">Fill in a past comparison</option>' + mine.map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
    if (S.replay) {
      $("secShop").hidden = !mine.length;
      return;
    }
    // An answer that arrives after the user has moved to another site is ignored.
    const asked = S.site;
    let serves = false;
    try {
      // 200 with the visibility area where the site serves store siting; 503 or 404 elsewhere.
      await site("GET", "/storefronts");
      serves = true;
    } catch (e) {
      serves = false;
    }
    if (S.site === asked) $("secShop").hidden = !serves;
  }

  function addShop(pt, label) {
    if (S.shops.length >= SHOP_MAX) return;
    const i = S.shops.length;
    const shop = { point: [pt[0], pt[1]], label: label || `Shopfront ${i + 1}` };
    shop.marker = L.circleMarker([pt[1], pt[0]], { radius: 7, color: "#fff", weight: 2, fillColor: SHOP_COLOURS[i], fillOpacity: 1 })
      .bindTooltip(() => esc(shop.label))
      .addTo(shopLayer);
    S.shops.push(shop);
    renderShops();
  }

  function renderShops() {
    const box = $("shopList");
    if (!S.shops.length) {
      box.className = "list muted";
      box.textContent = "No shopfronts yet.";
      return;
    }
    box.className = "list";
    box.innerHTML = "";
    S.shops.forEach((x, i) => {
      x.marker.setStyle({ fillColor: SHOP_COLOURS[i] });
      const row = document.createElement("div");
      row.className = "item";
      row.innerHTML = `<div class="row"><span class="swatch" style="background:${SHOP_COLOURS[i]}"></span><input type="text" aria-label="Name" value="${esc(x.label)}" /><button class="btn small">Remove</button></div>`;
      row.querySelector("input").addEventListener("change", (e) => (x.label = e.target.value.trim() || x.label));
      row.querySelector("button").addEventListener("click", () => {
        shopLayer.removeLayer(x.marker);
        S.shops.splice(i, 1);
        renderShops();
      });
      box.appendChild(row);
    });
  }

  $("shopAdd").addEventListener("click", () => startMode("shop", "Click shopfronts on the map, up to 5. Done when finished.", { done: () => {} }));

  $("shopPresetFill").addEventListener("click", () => {
    const p = (S.presets || []).find((x) => x.id === $("shopPreset").value);
    if (!p) {
      $("shopPresetNote").textContent = "Pick a past comparison first.";
      return;
    }
    S.shops.forEach((x) => shopLayer.removeLayer(x.marker));
    S.shops = [];
    (p.candidates || []).forEach((c) => addShop([c.lon, c.lat], c.label));
    $("shopPeriod").value = p.week_start ? "week_start" : "date";
    $("shopDate").value = p.week_start || p.date || "";
    const pts = S.shops.map((x) => [x.point[1], x.point[0]]);
    if (pts.length) map.fitBounds(L.latLngBounds(pts).pad(0.3));
    $("shopPresetNote").textContent = `${p.note || ""} Check the shopfronts, then Compare.`;
  });

  $("shopRun").addEventListener("click", async () => {
    const date = $("shopDate").value;
    if ($("shopDate").validity.badInput) {
      msg("shopPresetNote", "The date isn't finished: fill in every part.", "error");
      return;
    }
    if (!S.shops.length || !date) {
      msg("shopPresetNote", "Place at least one shopfront and pick a date.", "error");
      return;
    }
    const body = { candidates: S.shops.map((x) => ({ lon: x.point[0], lat: x.point[1], label: x.label })) };
    body[$("shopPeriod").value] = date;
    $("shopRun").disabled = true;
    openResults("Comparing the shopfronts (about half a minute on a cold start)");
    $("guidanceLine").hidden = false;
    $("compareBox").hidden = true;
    $("chokeBox").hidden = true;
    try {
      showShops(await site("POST", "/storefronts/compare", body));
    } catch (e) {
      msg("resultSummary", explain(e), "error");
    } finally {
      $("shopRun").disabled = false;
    }
  });

  function showShops(r) {
    const cands = r.candidates || [];
    const per = r.period || {};
    const days = Math.max(1, Math.round((per.hours || 24) / 24));
    const fmt = (v) => Math.round(v).toLocaleString();
    $("resultSummary").innerHTML = `<div>${esc((per.start || "").slice(0, 10))}${days > 1 ? ` for ${days} days` : ""}, ${esc(r.variant || "")} model. ${esc(r.note || "")}</div>`;
    const rows = cands
      .slice()
      .sort((a, b) => a.rank_passby - b.rank_passby)
      .map((c) => {
        const seg = c.fronting_segment || {};
        return `<tr><td><span class="swatch" style="background:${SHOP_COLOURS[c.index] || "#777"}"></span>${esc(c.label)}<div class="muted">${esc(seg.label || "")}${seg.has_sensor ? " (has a sensor)" : ""}</div></td>
          <td class="num">${fmt(c.passby.total.predicted)}<div class="muted">${fmt(c.passby.total.lower)} to ${fmt(c.passby.total.upper)}</div></td>
          <td class="num">${fmt(c.exposure.total.exposure)}</td><td class="num">${c.rank_passby}</td><td class="num">${c.rank_exposure}</td></tr>`;
      })
      .join("");
    $("resultFigures").innerHTML = `<table class="fig-table"><tr><td></td><td class="num">walking past</td><td class="num">impressions</td><td class="num">rank, past</td><td class="num">rank, seen</td></tr>${rows}</table>
      <p class="hint">Walking past: the flow model's prediction for the frontage's segment, with its 80% range. Impressions: how often the frontage is in view of people walking nearby, weighted by distance and direction. Neither is customers.</p>
      <h3>Walking past, by hour</h3><div id="shopChart" class="chart"></div>`;
    drawShopChart($("shopChart"), cands);
    setCaveats("bundle", r.caveats);
    shopLayer.clearLayers();
    cands.forEach((c) => {
      const sp = c.snapped || {};
      const col = SHOP_COLOURS[c.index] || "#777";
      if (sp.lon != null) {
        L.polyline([[c.input[1], c.input[0]], [sp.lat, sp.lon]], { color: col, weight: 1, dashArray: "3 3" }).addTo(shopLayer);
        L.circleMarker([sp.lat, sp.lon], { radius: 8, color: "#fff", weight: 2, fillColor: col, fillOpacity: 1 })
          .bindTooltip(`<strong>${esc(c.label)}</strong><br>Walking past: ${fmt(c.passby.total.predicted)}<br>Impressions: ${fmt(c.exposure.total.exposure)}<br>Faces ${esc(sp.faces || "")}, ${esc(sp.snap_m)} m from your click`, { permanent: false })
          .addTo(shopLayer);
      }
    });
    S.shops.forEach((x) => shopLayer.addLayer(x.marker));
  }

  /** One line per shopfront, predicted walking past per hour: one axis, a legend, and a hover readout below. */
  function drawShopChart(box, cands) {
    const series = cands.map((c) => ({ c, pts: (c.passby.hourly || []).map((h) => h.predicted) }));
    const n = Math.max(0, ...series.map((x) => x.pts.length));
    if (!n) return;
    const W = 340;
    const H = 170;
    const m = { l: 40, r: 8, t: 8, b: 22 };
    const max = Math.max(1, ...series.flatMap((x) => x.pts));
    const X = (i) => m.l + (i / Math.max(1, n - 1)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - (v / max) * (H - m.t - m.b);
    const hours = (cands[0].passby.hourly || []).map((h) => h.hour);
    const ticks = [0, 0.5, 1].map((f) => Math.round(max * f));
    const step = n > 48 ? 24 : 6;
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted people walking past each shopfront, by hour">`;
    ticks.forEach((v) => (svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${m.l - 4}" y="${Y(v) + 3}" text-anchor="end" class="axis">${v.toLocaleString()}</text>`));
    for (let i = 0; i < n; i += step) svg += `<text x="${X(i)}" y="${H - 6}" text-anchor="middle" class="axis">${esc(n > 48 ? (hours[i] || "").slice(5, 10) : (hours[i] || "").slice(11, 13) + "h")}</text>`;
    series.forEach((x) => {
      const col = SHOP_COLOURS[x.c.index] || "#777";
      svg += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${x.pts.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
    });
    svg += `<line id="shopCross" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" class="cross" visibility="hidden"/><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" id="shopHit"/></svg>`;
    const legend = `<div class="chart-legend">${series.map((x) => `<span><span class="swatch" style="background:${SHOP_COLOURS[x.c.index]}"></span>${esc(x.c.label)}</span>`).join("")}</div>`;
    svg += `${legend}<div id="shopTip" class="chart-tip muted">Hover over the chart for each hour's figures.</div>`;
    box.innerHTML = svg;
    const el = box.querySelector("svg");
    const hit = box.querySelector("#shopHit");
    const tip = box.querySelector("#shopTip");
    const cross = box.querySelector("#shopCross");
    const idle = tip.innerHTML;
    hit.addEventListener("mousemove", (ev) => {
      const r = el.getBoundingClientRect();
      const fx = ((ev.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.round(((fx - m.l) / (W - m.l - m.r)) * (n - 1))));
      cross.setAttribute("x1", X(i));
      cross.setAttribute("x2", X(i));
      cross.setAttribute("visibility", "visible");
      tip.classList.remove("muted");
      tip.innerHTML = `<strong>${esc((hours[i] || "").replace("T", " "))}</strong>${series.map((x) => `<div><span class="swatch" style="background:${SHOP_COLOURS[x.c.index]}"></span>${esc(x.c.label)}: ${Math.round(x.pts[i] || 0).toLocaleString()}</div>`).join("")}`;
    });
    hit.addEventListener("mouseleave", () => {
      tip.classList.add("muted");
      tip.innerHTML = idle;
      cross.setAttribute("visibility", "hidden");
    });
  }

  // ---------------------------------------------------------------------------
  // Chokepoint microsimulation
  // ---------------------------------------------------------------------------
  $("chokeBtn").addEventListener("click", () => {
    if (!S.forecast) return;
    startMode("choke", "Click a point on a walker route to simulate it.");
  });

  async function runChokepoint(pt) {
    const box = $("chokeStatus");
    const minutes = Number($("chokeMinutes").value) || 5;
    // Measured on Cloud Run at a busy station: about 90 s for 5 minutes, 165 s for 15.
    const expect = minutes <= 5 ? "about 1.5 minutes" : "up to 3 minutes";
    const started = Date.now();
    const timer = setInterval(() => {
      box.innerHTML = `<div class="msg notice">Simulating the ${minutes} busiest minutes at that spot. This can take ${expect} (${Math.round((Date.now() - started) / 1000)} s so far).</div>`;
    }, 1000);
    box.innerHTML = `<div class="msg notice">Simulating the ${minutes} busiest minutes at that spot.</div>`;
    try {
      const r = await sess("POST", `/bundles/${encodeURIComponent(S.forecast.bundle_id)}/chokepoint`, { point: pt, radius_m: 150, minutes });
      clearInterval(timer);
      showMicrosim(r);
    } catch (e) {
      clearInterval(timer);
      const text = e.status === 503 && !routeMissing(e) ? `${e.message} The microsimulation service is down; a recorded replay can stand in (add ?replay=<name> to the address).` : explain(e);
      msg(box, text, "error");
    }
  }

  function showMicrosim(r) {
    const box = $("chokeStatus");
    $("guidanceLine").hidden = false;
    setCaveats("micro", r.caveats);
    microLayer.clearLayers();
    if (r.area) L.geoJSON(r.area, { style: { color: "#7a1fa2", weight: 2, fillOpacity: 0.06 } }).addTo(microLayer);
    const figs = (r.figures || []).map((f) => `<tr><td>${esc(f.key.replace(/_/g, " "))}</td><td class="num">${esc(f.text)}</td></tr>`).join("");
    const counts = (r.counts_5min || []).map((c) => `<tr><td>${esc((c.block || "").slice(11, 16))}</td><td class="num">${esc(c.crossing)}</td></tr>`).join("");
    box.innerHTML = `<div class="guidance">Planning guidance only: a simulation of walking at this spot, not a crowd-safety assessment.</div>
      ${figs ? `<table class="fig-table">${figs}</table>` : ""}
      ${counts ? `<h3>Simulated walkers crossing, per 5 minutes</h3><table class="fig-table">${counts}</table>` : ""}
      <div class="row"><button class="btn small" id="backToWalkers">Back to the walkers</button></div>`;
    $("backToWalkers").addEventListener("click", () => {
      microLayer.clearLayers();
      setCaveats("micro", []);
      box.innerHTML = "";
      if (S.forecast) showForecastBundle(S.forecast);
    });
    const agents = (r.agents || []).filter((a) => Array.isArray(a.track) && a.track.length);
    const dt = r.dt_s || 0.5;
    const total = Math.max(1, ...agents.map((a) => (a.t_start || 0) + (a.track.length - 1) * dt));
    if (r.area) {
      const b = L.geoJSON(r.area).getBounds();
      if (b.isValid()) map.fitBounds(b, { padding: [30, 30] });
    }
    let t = 0;
    const drawer = (ctx) => {
      ctx.fillStyle = "#7a1fa2";
      agents.forEach((a) => {
        const idx = (t - (a.t_start || 0)) / dt;
        if (idx < 0 || idx > a.track.length - 1) return;
        const i = Math.floor(idx);
        const f = idx - i;
        const p = a.track[i];
        const q = a.track[Math.min(i + 1, a.track.length - 1)];
        const c = map.latLngToContainerPoint([p[1] + (q[1] - p[1]) * f, p[0] + (q[0] - p[0]) * f]);
        ctx.beginPath();
        ctx.arc(c.x, c.y, 2.4, 0, Math.PI * 2);
        ctx.fill();
      });
    };
    resultLayer.clearLayers();
    $("legend").innerHTML = '<div><span class="dot" style="background:#7a1fa2"></span>each dot = one simulated agent</div><div class="muted">Outdoor approach only; widths are an assumption (see caveats).</div>';
    $("legend").hidden = false;
    canvas.setDrawer(drawer);
    setPlayer({
      kind: "clock",
      max: total,
      speeds: [["1", "1x"], ["5", "5x"], ["10", "10x"], ["30", "30x"]],
      defaultSpeed: "5",
      label: (v) => addSeconds(r.t0, v),
      onChange: (v) => {
        t = v;
        canvas.setDrawer(drawer);
      },
    });
    canvas.setDrawer(drawer);
  }

  // ---------------------------------------------------------------------------
  // Closures and compare
  // ---------------------------------------------------------------------------
  $("closeBtn").addEventListener("click", () => startMode("close", "Click a segment to close it."));

  async function closeSegment(id, label) {
    endMode(false);
    try {
      const r = await sess("POST", "/annotations", { kind: "close", segment_ids: [id] });
      S.closures.push({ segment_id: id, label, annotation_id: r.annotation_id || null });
      setScenario(r);
      renderClosures();
    } catch (e) {
      msg("closures", explain(e), "error");
    }
  }

  function renderClosures() {
    const box = $("closures");
    if (!S.closures.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = "";
    S.closures.forEach((c, i) => {
      const row = document.createElement("div");
      row.className = "item";
      row.innerHTML = `<div class="row"><span>Closed: ${esc(c.label)}</span><button class="btn small">Reopen</button></div>`;
      row.querySelector("button").addEventListener("click", async () => {
        try {
          const r = c.annotation_id
            ? await sess("DELETE", `/annotations/${encodeURIComponent(c.annotation_id)}`)
            : await sess("POST", "/annotations", { kind: "reopen", segment_ids: [c.segment_id] });
          S.closures.splice(i, 1);
          setScenario(r);
          renderClosures();
        } catch (e) {
          msg("closures", explain(e), "error");
        }
      });
      box.appendChild(row);
    });
  }

  $("compareBtn").addEventListener("click", async () => {
    if (!S.baseRun) {
      msg("closures", "Run a day first.", "error");
      return;
    }
    $("compareBtn").disabled = true;
    openResults("Running the same day again with your edits, then comparing. The first run after a closure recomputes the network and can take a few minutes.");
    try {
      const after = await sess("POST", "/run", S.baseRun.body);
      S.lastRun = { bundle: after, body: S.baseRun.body };
      const cmp = await sess("POST", "/compare", { before: S.baseRun.bundle.bundle_id, after: after.bundle_id });
      summaryLine(cmp, "Before: the first run of this day. After: with your closures.");
      renderFigures(cmp);
      setCaveats("bundle", cmp.caveats);
      setCaveats("anim", []);
      const geo = await bundleGeojson(cmp);
      if (!geo) {
        summaryLine(cmp, "The comparison's map layer couldn't be loaded.");
        return;
      }
      setCaveats("geo", geo.caveats);
      const feats = geo.features.filter((f) => f.geometry && f.properties.change_pct);
      const max = Math.max(1, ...feats.map((f) => Math.abs(f.properties.change_pct.value)));
      drawChoropleth(
        feats,
        (f) => {
          const v = f.properties.change_pct.value / max;
          const t = (v + 1) / 2;
          return { color: ramp(t, DIV), weight: 2 + 5 * Math.abs(v), opacity: 0.92 };
        },
        DIV,
        `<div><strong>Change after your edits</strong></div><div class="ramp" style="background:linear-gradient(90deg,${DIV.join(",")})"></div>
         <div class="ends"><span>fewer</span><span>no change</span><span>more</span></div><div class="muted">Hover for the figures.</div>`,
      );
    } catch (e) {
      msg("resultSummary", explain(e), "error");
    } finally {
      $("compareBtn").disabled = false;
    }
  });

  // ---------------------------------------------------------------------------
  // Start
  // ---------------------------------------------------------------------------
  async function init() {
    const params = new URLSearchParams(location.search);
    const replay = params.get("replay");
    try {
      const res = await fetch("/api-config.json", { cache: "no-store" });
      S.config = res.ok ? await res.json() : {};
    } catch (_) {
      S.config = {};
    }
    if (replay) {
      if (!/^[A-Za-z0-9_-]+$/.test(replay)) {
        status("That replay name isn't valid.", "error");
      } else {
        S.replay = replay;
        S.replayBase = `${S.config.replay_url || "/replays/"}${replay}/`;
        const b = $("replayBanner");
        b.hidden = false;
        b.textContent = `Replay "${replay}": responses come from a recording, not live calls.`;
      }
    }
    await loadPresets();
    renderSiteList();
    loadRecentBoxes();
    if (S.replay) {
      try {
        const res = await fetch(`${S.replayBase}manifest.json`, { cache: "no-store" });
        if (res.ok) {
          const m = await res.json();
          if (Array.isArray(m.files) && m.files.length) S.replayFiles = new Set(m.files);
          if (m.site) {
            const known = (S.config.sites || {})[m.site] || {};
            chooseSite({ key: m.site, label: m.label || known.label || m.site, base: known.url || "replay", kind: m.kind || "prebuilt" });
          }
        } else {
          status("This replay has no manifest; pick its site to start.", "");
        }
      } catch (_) {
        status("Couldn't read the replay manifest.", "error");
      }
    } else if (!Object.keys(S.config.sites || {}).length && !S.config.sandbox_url) {
      status("No APIs are configured. Set STOA_EXPLORE_CONFIG (or STOA_API_URL) for the dashboard server.", "error");
    }
  }

  // For checks in the browser console and scripted page tests.
  window.StoaExplore = { map, state: S, replayName };
  init();
})();
