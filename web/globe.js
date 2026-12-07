import { geoDistance, geoGraticule, geoOrthographic, geoPath } from './assets/d3-geo.js';

const INITIAL_VIEW = { lon: -33, lat: 29, zoom: 1 };
const RAD = Math.PI / 180;
const graticule = geoGraticule().step([15, 15])();
const oceans = [
  ['NORTH ATLANTIC', -35, 18], ['SOUTH ATLANTIC', -23, -30],
  ['PACIFIC OCEAN', -139, 1], ['INDIAN OCEAN', 77, -21],
];
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const wrap = value => ((value + 180) % 360 + 360) % 360 - 180;

function createSurface() {
  return document.createElement('canvas');
}

async function loadRelief() {
  const image = new Image();
  image.src = new URL('./assets/relief.jpg', import.meta.url).href;
  await image.decode();
  const pixels = createSurface();
  pixels.width = image.naturalWidth;
  pixels.height = image.naturalHeight;
  const context = pixels.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, pixels.width, pixels.height).data;
  const levels = new Uint8Array(pixels.width * pixels.height);
  for (let i = 0; i < levels.length; i++) levels[i] = rgba[i * 4];
  return { width: pixels.width, height: pixels.height, levels };
}

// Illuminated relief, tabulated once so the per-frame sampler only looks up colors.
function makeTerrainPalette() {
  const stops = [
    [0, 7, 17, 23], [60, 14, 34, 45], [94, 29, 57, 67],
    [123, 47, 76, 81], [148, 68, 99, 102], [177, 90, 123, 120],
    [204, 124, 151, 143], [225, 151, 172, 158], [255, 192, 201, 182],
  ];
  const palette = [];
  let segment = 0;
  for (let i = 0; i < 256; i++) {
    while (stops[segment + 1][0] < i) segment++;
    const a = stops[segment], b = stops[segment + 1];
    const t = (i - a[0]) / (b[0] - a[0]);
    palette.push(a.slice(1).map((channel, k) => channel + t * (b[k + 1] - channel)));
  }
  return palette;
}
const terrainPalette = makeTerrainPalette();

function paintRelief(surface, texture, lon, lat, diameter) {
  surface.width = surface.height = diameter;
  const ctx = surface.getContext('2d');
  const image = ctx.createImageData(diameter, diameter);
  const rgb = image.data, size = diameter / 2;
  const sinLat = Math.sin(lat * RAD), cosLat = Math.cos(lat * RAD);
  const lon0 = lon * RAD;
  const uScale = texture.width / (2 * Math.PI);
  const vScale = texture.height / Math.PI;
  for (let y = 0; y < diameter; y++) {
    const yn = (size - y - 0.5) / size;
    const half = Math.sqrt(1 - yn * yn);
    const start = Math.max(0, Math.ceil(size * (1 - half) - 0.5));
    const end = Math.min(diameter - 1, Math.floor(size * (1 + half) - 0.5));
    for (let x = start; x <= end; x++) {
      const xn = (x + 0.5 - size) / size;
      const z = Math.sqrt(Math.max(0, 1 - yn * yn - xn * xn));
      const lambda = lon0 + Math.atan2(xn, z * cosLat - yn * sinLat);
      const phi = Math.asin(clamp(yn * cosLat + z * sinLat, -1, 1));
      let u = Math.floor((lambda + Math.PI) * uScale) % texture.width;
      if (u < 0) u += texture.width;
      const v = clamp(Math.floor((Math.PI / 2 - phi) * vScale), 0, texture.height - 1);
      const color = terrainPalette[texture.levels[v * texture.width + u]];
      const light = 0.63 + 0.44 * z + 0.13 * (yn - xn);
      const i = 4 * (y * diameter + x);
      rgb[i] = color[0] * light; rgb[i + 1] = color[1] * light;
      rgb[i + 2] = color[2] * light; rgb[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

function makeGroups(items, kind) {
  const groups = new Map();
  for (const item of items) {
    if (!item) continue;
    const lat = item.latitude ?? item.lat, lon = item.longitude ?? item.lon;
    if (item.id == null || !Number.isFinite(lat) || !Number.isFinite(lon)
        || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const key = lon + ',' + lat;
    if (!groups.has(key)) {
      groups.set(key, {
        kind,
        coords: [lon, lat],
        label: item.location_label || item.region || item.country_code || 'Coverage area',
        items: [],
      });
    }
    groups.get(key).items.push(item);
  }
  return [...groups.values()];
}

export function createGlobe(container, { onSelect = () => {}, onEarthquakeSelect = () => {} } = {}) {
  const canvas = createSurface();
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'group');
  canvas.setAttribute('aria-label', 'Interactive globe. Arrows rotate. Plus and minus zoom. Brackets cycle mapped reports and visible earthquake events. Enter opens the selected item. Home resets the view.');
  canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:pinch-zoom;cursor:grab;';
  container.append(canvas);
  const status = document.createElement('span');
  status.setAttribute('role', 'status');
  status.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)';
  container.append(status);
  const ctx = canvas.getContext('2d');
  const reliefSurface = createSurface();
  const base = createSurface();
  const projection = geoOrthographic().clipAngle(90).precision(0.45);
  const controller = new AbortController();
  const listen = (kind, fn, options = {}) => canvas.addEventListener(kind, fn, { ...options, signal: controller.signal });
  const view = { ...INITIAL_VIEW };
  let geometry, texture, groups = [], selection = null, selectedId = null, hovered = null;
  let points = [], drag = null, frame = 0, flight = null, dirty = true;
  let width = 0, height = 0, dpr = 1, radius = 0, cx = 0, cy = 0;
  let disposed = false;

  function invalidate(refreshBase = true) {
    if (disposed) return;
    dirty ||= refreshBase;
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function resize() {
    const rect = container.getBoundingClientRect();
    const ratio = clamp(window.devicePixelRatio || 1, 1, 3);
    if (width === rect.width && height === rect.height && dpr === ratio) return;
    width = rect.width; height = rect.height; dpr = ratio;
    canvas.width = base.width = Math.max(1, Math.round(width * ratio));
    canvas.height = base.height = Math.max(1, Math.round(height * ratio));
    invalidate();
  }

  function drawEarth() {
    const g = base.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);
    cx = width * 0.5; cy = height * 0.52;
    radius = Math.min(width * 0.43, height * 0.429) * view.zoom;
    projection.translate([cx, cy]).scale(radius).rotate([-view.lon, -view.lat]);
    const path = geoPath(projection, g);

    const halo = g.createRadialGradient(cx, cy, radius * 0.96, cx, cy, radius * 1.14);
    halo.addColorStop(0, 'rgba(94,156,159,.21)');
    halo.addColorStop(0.38, 'rgba(70,118,130,.1)');
    halo.addColorStop(1, 'rgba(42,92,106,0)');
    g.fillStyle = halo;
    g.fillRect(cx - radius * 1.15, cy - radius * 1.15, radius * 2.3, radius * 2.3);
    g.beginPath(); g.arc(cx, cy, radius, 0, Math.PI * 2);
    g.fillStyle = '#193641'; g.fill();
    if (texture) {
      const fast = Boolean(drag?.moved || flight);
      const diameter = clamp(Math.ceil(radius * 2 * (fast ? 0.72 : Math.min(1.45, dpr))), 100, fast ? 360 : 900);
      paintRelief(reliefSurface, texture, view.lon, view.lat, diameter);
      g.drawImage(reliefSurface, cx - radius, cy - radius, radius * 2, radius * 2);
    } else if (geometry) {
      g.beginPath(); path(geometry.land); g.fillStyle = '#668486'; g.fill();
    }
    g.save();
    g.beginPath(); g.arc(cx, cy, Math.max(0, radius - 0.45), 0, Math.PI * 2); g.clip();
    g.beginPath(); path(graticule); g.lineWidth = 0.56;
    g.strokeStyle = 'rgba(168,207,207,.26)'; g.stroke();
    if (geometry) {
      g.beginPath(); path(geometry.land); g.lineWidth = 0.7;
      g.strokeStyle = 'rgba(180,206,199,.48)'; g.stroke();
      g.beginPath(); path(geometry.borders); g.lineWidth = 0.62;
      g.strokeStyle = 'rgba(23,49,53,.80)'; g.stroke();
    }
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillStyle = 'rgba(172,200,200,.61)';
    const mapTextSize = clamp(radius * 0.035, 7, 12);
    g.font = 'italic ' + mapTextSize + 'px Georgia, serif';
    for (const [name, lon, lat] of oceans) {
      if (geoDistance([view.lon, view.lat], [lon, lat]) > 1.04) continue;
      const [x, y] = projection([lon, lat]);
      g.fillText(name.split('').join('\u200a'), x, y);
    }
    g.restore();
    g.beginPath(); g.arc(cx, cy, radius, 0, Math.PI * 2);
    g.lineWidth = 1; g.strokeStyle = 'rgba(150,194,197,.58)'; g.stroke();
    dirty = false;
  }

  function drawMarkers() {
    points = [];
    for (const group of groups) {
      if (geoDistance([view.lon, view.lat], group.coords) >= Math.PI / 2 - 0.006) continue;
      const [x, y] = projection(group.coords);
      if (x < 0 || x > width || y < 0 || y > height) continue;
      points.push({ group, x, y });
    }
    const occupied = [];
    ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const order = [...points].sort((a, b) =>
      Number(b.group === hovered || b.group === selection) - Number(a.group === hovered || a.group === selection));
    for (const { group, x, y } of order) {
      const active = group === selection || group === hovered;
      const seismic = group.kind === 'earthquake';
      if (seismic && !active) continue;
      let label = group.label.toLocaleUpperCase();
      if (seismic) {
        const quake = group.items.find(item => group === selection && item.id === selectedId) || group.items[0];
        label = Number.isFinite(quake.magnitude) ? 'M ' + quake.magnitude.toFixed(1) : 'EPICENTER';
      }
      if (group.items.length > 1) label += ' · ' + group.items.length;
      const w = Math.ceil(ctx.measureText(label).width) + 12, h = 17;
      const left = x + 10 + w > width - 8 ? x - w - 10 : x + 10;
      const top = y - h / 2;
      const overlaps = occupied.some(box => left < box.x + box.w + 3 && left + w > box.x - 3 && top < box.y + box.h + 3 && top + h > box.y - 3);
      if (!active && (occupied.length >= 5 || overlaps || Math.hypot(x - cx, y - cy) > radius * 0.89)) continue;
      if (left < 4 || top < 3 || top + h > height - 3) continue;
      ctx.fillStyle = seismic ? '#194c50' : active ? '#713c24' : 'rgba(13,30,36,.88)';
      ctx.fillRect(left, top, w, h);
      ctx.strokeStyle = seismic ? '#72ddd1' : active ? '#e6a476' : 'rgba(136,162,160,.57)';
      ctx.lineWidth = 0.7; ctx.strokeRect(left + 0.5, top + 0.5, w - 1, h - 1);
      ctx.fillStyle = active ? '#fff3df' : '#e2e6dc';
      ctx.fillText(label, left + 6, y + 0.5);
      occupied.push({ x:left, y:top, w, h });
    }
    for (const { group, x, y } of points) {
      const active = group === selection || group === hovered;
      if (group.kind === 'earthquake') {
        const size = active ? 8 : 5.5;
        ctx.beginPath();
        ctx.moveTo(x, y - size); ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size); ctx.lineTo(x - size, y); ctx.closePath();
        ctx.fillStyle = active ? '#bdfff3' : '#72ddd1'; ctx.fill();
        ctx.lineWidth = 1.6; ctx.strokeStyle = '#123b42'; ctx.stroke();
        continue;
      }
      ctx.beginPath(); ctx.arc(x, y, active ? 11 : 8, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(234,147,86,.15)'; ctx.fill();
      ctx.strokeStyle = active ? '#ffd2a0' : 'rgba(245,176,111,.64)';
      ctx.lineWidth = active ? 1.25 : 0.8; ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, active ? 4.8 : 3.8, 0, Math.PI * 2);
      ctx.fillStyle = '#f0a165'; ctx.fill(); ctx.lineWidth = 1.1;
      ctx.strokeStyle = '#ffe6be'; ctx.stroke();
    }
  }

  function draw(time) {
    frame = 0;
    if (!width || !height || disposed) return;
    if (flight) {
      const t = Math.min(1, (time - flight.start) / 450);
      const ease = 1 - (1 - t) ** 3;
      view.lon = wrap(flight.lon + ease * flight.dx); view.lat = flight.lat + ease * flight.dy;
      if (t === 1) flight = null;
      dirty = true;
    }
    if (dirty) drawEarth();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(base, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawMarkers();
    if (flight) invalidate();
  }

  function rotate(dx = 0, dy = 0) {
    flight = null; hovered = null;
    view.lon = wrap(view.lon + dx); view.lat = clamp(view.lat + dy, -90, 90);
    invalidate();
  }

  function zoomBy(factor) {
    if (!Number.isFinite(factor) || factor <= 0) return;
    view.zoom = clamp(view.zoom * factor, 0.65, 3.2);
    invalidate();
  }

  function reset() {
    flight = null; hovered = null; Object.assign(view, INITIAL_VIEW); invalidate();
  }

  function selectItem(group, id, { center = false } = {}) {
    selection = group || null;
    selectedId = group ? id : null;
    if (center && group) {
      const [lon, lat] = group.coords;
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        view.lon = lon; view.lat = lat; flight = null;
      } else {
        flight = { start: performance.now(), lon: view.lon, lat: view.lat, dx: wrap(lon - view.lon), dy: lat - view.lat };
      }
    }
    invalidate(center && Boolean(group));
  }

  function selectKind(kind, id, options) {
    const group = groups.find(entry => entry.kind === kind && entry.items.some(item => item.id === id));
    selectItem(group, id, options);
  }

  function setLayer(kind, items) {
    const next = makeGroups(items, kind);
    const other = groups.filter(group => group.kind !== kind);
    // Earthquakes are drawn over the larger editorial circles.
    groups = kind === 'earthquake' ? [...other, ...next] : [...next, ...other];
    if (selection?.kind === kind) {
      selection = next.find(group => group.items.some(item => item.id === selectedId)) || null;
      if (!selection) {
        selectedId = null;
        flight = null;
      }
    }
    if (hovered?.kind === kind) hovered = null;
    points = [];
    invalidate(false);
  }

  function openSelection() {
    if (selection?.kind === 'earthquake') onEarthquakeSelect(selectedId);
    else if (selection) onSelect(selectedId);
  }

  function hit(event) {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    let distance = 14, best = null;
    for (const p of points) {
      const delta = Math.hypot(x - p.x, y - p.y);
      if (delta <= distance) { distance = delta; best = p.group; }
    }
    return best;
  }

  listen('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    canvas.focus({ preventScroll: true }); canvas.setPointerCapture(event.pointerId);
    flight = null;
    drag = { x: event.clientX, y: event.clientY, lon: view.lon, lat: view.lat, moved: false };
    canvas.style.cursor = 'grabbing';
  });
  listen('pointermove', event => {
    if (!event.isPrimary) return;
    if (!drag) {
      const group = hit(event);
      if (group !== hovered) { hovered = group; invalidate(false); }
      canvas.style.cursor = group ? 'pointer' : 'grab';
      return;
    }
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (!drag.moved) return;
    const speed = 65 / Math.max(80, radius);
    view.lon = wrap(drag.lon - dx * speed); view.lat = clamp(drag.lat + dy * speed, -90, 90);
    hovered = null; invalidate();
  });
  function endDrag(event, activate) {
    if (!drag || !event.isPrimary) return;
    const group = activate && !drag.moved ? hit(event) : null;
    const wasMoved = drag.moved;
    drag = null; canvas.style.cursor = 'grab';
    if (wasMoved) invalidate();
    if (group) {
      const current = group === selection ? group.items.findIndex(item => item.id === selectedId) : -1;
      const item = group.items[(current + 1) % group.items.length];
      selectItem(group, item.id); openSelection();
    }
  }
  listen('pointerup', event => endDrag(event, true));
  listen('pointercancel', event => endDrag(event, false));
  listen('lostpointercapture', event => endDrag(event, false));
  listen('pointerleave', () => { if (!drag) { hovered = null; invalidate(false); } });
  listen('wheel', event => {
    if (document.activeElement !== canvas || event.ctrlKey) return;
    event.preventDefault();
    zoomBy(Math.exp(-clamp(event.deltaY, -100, 100) * 0.0025));
  }, { passive: false });
  listen('keydown', event => {
    const step = event.shiftKey ? 30 : 10;
    const arrows = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    if (event.key in arrows) rotate(...arrows[event.key]);
    else if (event.key === '+' || event.key === '=') zoomBy(1.2);
    else if (event.key === '-') zoomBy(1 / 1.2);
    else if (event.key === 'Home') reset();
    else if (event.key === '[' || event.key === ']') {
      const entries = groups.flatMap(group => group.items.map(item => ({ group, item })));
      if (!entries.length) { status.textContent = 'No mapped reports or events.'; return; }
      const i = entries.findIndex(({ group, item }) => group === selection && item.id === selectedId);
      const direction = event.key === ']' ? 1 : -1;
      const next = i < 0 ? (direction > 0 ? 0 : entries.length - 1) : (i + direction + entries.length) % entries.length;
      const { group, item } = entries[next];
      selectItem(group, item.id, { center: true });
      const description = group.kind === 'earthquake'
        ? 'USGS earthquake. ' + (item.title || item.place || 'Epicenter')
        : group.label + '. ' + item.title;
      status.textContent = description + '. Press Enter to open.';
    } else if (event.key === 'Enter' && selection) openSelection();
    else return;
    event.preventDefault();
  });

  const observer = new ResizeObserver(resize);
  observer.observe(container);
  window.addEventListener('resize', resize, { signal: controller.signal });
  resize();
  fetch(new URL('./assets/earth.json', import.meta.url), { signal: controller.signal })
    .then(response => { if (!response.ok) throw new Error('Local geography unavailable'); return response.json(); })
    .then(data => { geometry = data; invalidate(); })
    .catch(error => { if (!disposed) { status.textContent = 'Country boundaries unavailable.'; console.warn(error.message); } });
  loadRelief().then(data => { texture = data; invalidate(); })
    .catch(() => { if (!disposed) status.textContent = 'Showing the simplified atlas.'; });
  return {
    select: (id, options) => selectKind('report', id, options),
    selectEarthquake: (id, options) => selectKind('earthquake', id, options),
    setStories: items => setLayer('report', items),
    setEarthquakes: items => setLayer('earthquake', items),
    zoomBy, reset, rotate,
    destroy() {
      disposed = true; observer.disconnect(); controller.abort(); cancelAnimationFrame(frame);
      canvas.remove(); status.remove();
    },
  };
}
