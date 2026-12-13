import { geoDistance, geoEquirectangular, geoGraticule, geoOrthographic, geoPath } from './assets/d3-geo.js';

// Start on the equator so the standard north-up orientation reads clearly.
const INITIAL_VIEW = { lon: -20, lat: 0, zoom: 1 };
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

async function loadRelief(needLevels = false) {
  const image = new Image();
  image.src = new URL('./assets/relief.jpg', import.meta.url).href;
  await image.decode();
  if (!needLevels) return { width:image.naturalWidth, height:image.naturalHeight, image };
  const pixels = createSurface();
  pixels.width = image.naturalWidth;
  pixels.height = image.naturalHeight;
  const context = pixels.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, pixels.width, pixels.height).data;
  const levels = new Uint8Array(pixels.width * pixels.height);
  for (let i = 0; i < levels.length; i++) levels[i] = rgba[i * 4];
  return { width: pixels.width, height: pixels.height, levels, image };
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
        key: kind + ':' + key,
        coords: [lon, lat],
        label: item.location_label || item.where_description || item.region || item.country_code || 'Coverage area',
        items: [],
      });
    }
    groups.get(key).items.push(item);
  }
  return [...groups.values()];
}

function markerSize(group) {
  if (group.kind === 'conflict' && group.items.length > 1) {
    return clamp(8 + Math.log2(group.items.length) * 1.4, 10, 18);
  }
  return group.kind === 'report' ? 6 : 7;
}

function mergeConflictPoints(entries, key) {
  const count = entries.reduce((sum, entry) => sum + entry.group.items.length, 0);
  const items = entries.flatMap(entry => entry.group.items)
    .sort((a, b) => String(a.id).localeCompare(String(b.id)));
  let x = 0, y = 0, z = 0, screenX = 0, screenY = 0;
  for (const entry of entries) {
    const [lon, lat] = entry.group.coords.map(value => value * RAD);
    const weight = entry.group.items.length, cosLat = Math.cos(lat);
    x += cosLat * Math.cos(lon) * weight;
    y += cosLat * Math.sin(lon) * weight;
    z += Math.sin(lat) * weight;
    screenX += entry.x * weight;
    screenY += entry.y * weight;
  }
  const signature = items.length + ':' + items[0].id + ':' + items.at(-1).id;
  return {group:{kind:'conflict', key:'conflict-cluster:' + signature + ':' + key,
    coords:[Math.atan2(y, x) / RAD, Math.atan2(z, Math.hypot(x, y)) / RAD],
    label:'Conflict events', items, cluster:true, clusterCount:count},
    x:screenX / count, y:screenY / count};
}

const sphereVertexShader = `
attribute vec3 aPosition;
attribute vec2 aUv;
uniform vec2 uCenter;
uniform vec2 uRadius;
uniform float uLongitude;
uniform float uLatitude;
varying vec2 vUv;
varying vec3 vNormal;
void main() {
  float yaw = -uLongitude;
  float cy = cos(yaw);
  float sy = sin(yaw);
  vec3 rotated = vec3(cy * aPosition.x + sy * aPosition.z, aPosition.y,
                      -sy * aPosition.x + cy * aPosition.z);
  float cp = cos(uLatitude);
  float sp = sin(uLatitude);
  vec3 normal = vec3(rotated.x, cp * rotated.y - sp * rotated.z,
                     sp * rotated.y + cp * rotated.z);
  vec2 clip = uCenter + normal.xy * uRadius;
  gl_Position = vec4(clip, -normal.z * 0.6, 1.0);
  vUv = aUv;
  vNormal = normal;
}`;

const sphereFragmentShader = `
precision mediump float;
uniform sampler2D uMap;
uniform float uHasMap;
varying vec2 vUv;
varying vec3 vNormal;
void main() {
  vec3 normal = normalize(vNormal);
  vec3 light = normalize(vec3(-0.48, 0.31, 0.91));
  float daylight = max(dot(normal, light), 0.0);
  vec3 terrain = uHasMap > 0.5
    ? texture2D(uMap, vUv).rgb
    : vec3(0.10, 0.25, 0.30);
  vec3 color = terrain * (0.24 + daylight * 1.08);
  float rim = pow(1.0 - max(normal.z, 0.0), 2.6);
  color += vec3(0.035, 0.28, 0.34) * rim;
  color += vec3(0.018, 0.045, 0.060) * (1.0 - daylight);
  gl_FragColor = vec4(color, 1.0);
}`;

function shader(gl, type, source) {
  const value = gl.createShader(type);
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(value) || 'Globe shader failed';
    gl.deleteShader(value);
    throw new Error(message);
  }
  return value;
}

function sphereMesh(longitudes = 192, latitudes = 96) {
  const vertices = [];
  const point = (u, v) => {
    const lon = u * Math.PI * 2 - Math.PI;
    const lat = Math.PI / 2 - v * Math.PI;
    const cosLat = Math.cos(lat);
    return [cosLat * Math.sin(lon), Math.sin(lat), cosLat * Math.cos(lon), u, v];
  };
  for (let y = 0; y < latitudes; y++) {
    const v0 = y / latitudes, v1 = (y + 1) / latitudes;
    for (let x = 0; x < longitudes; x++) {
      const u0 = x / longitudes, u1 = (x + 1) / longitudes;
      const a = point(u0, v0), b = point(u1, v0), c = point(u0, v1), d = point(u1, v1);
      vertices.push(...a, ...b, ...c, ...b, ...d, ...c);
    }
  }
  return new Float32Array(vertices);
}

function createSphereRenderer(gl) {
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl, gl.VERTEX_SHADER, sphereVertexShader));
  gl.attachShader(program, shader(gl, gl.FRAGMENT_SHADER, sphereFragmentShader));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || 'Globe program failed');
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  const vertices = sphereMesh();
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, 'aPosition');
  const uv = gl.getAttribLocation(program, 'aUv');
  const uniforms = Object.fromEntries(['uCenter','uRadius','uLongitude','uLatitude','uMap','uHasMap']
    .map(name => [name, gl.getUniformLocation(program, name)]));
  const map = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, map);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.useProgram(program);
  gl.uniform1i(uniforms.uMap, 0);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.disable(gl.CULL_FACE);
  gl.clearColor(0, 0, 0, 0);
  // The sphere mesh uses v=0 at the north pole. HTML canvases are uploaded
  // with their top row at texture v=0, so flipping Y here reverses the atlas.
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
  let hasMap = false;

  return {
    setTexture(image) {
      gl.bindTexture(gl.TEXTURE_2D, map);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      hasMap = true;
    },
    draw(canvas, width, height, cx, cy, radius, view) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(position);
      gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(uv);
      gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, 20, 12);
      gl.uniform2f(uniforms.uCenter, cx / width * 2 - 1, 1 - cy / height * 2);
      gl.uniform2f(uniforms.uRadius, radius * 2 / width, radius * 2 / height);
      gl.uniform1f(uniforms.uLongitude, view.lon * RAD);
      gl.uniform1f(uniforms.uLatitude, view.lat * RAD);
      gl.uniform1f(uniforms.uHasMap, hasMap ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, map);
      gl.drawArrays(gl.TRIANGLES, 0, vertices.length / 5);
    },
    dispose() {
      gl.deleteTexture(map);
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
    },
  };
}

function makeEarthTexture(geometry, image) {
  const width = image?.naturalWidth || 1536;
  const height = image?.naturalHeight || 768;
  const source = createSurface();
  source.width = width; source.height = height;
  const sourceContext = source.getContext('2d', { willReadFrequently:true });
  if (image) sourceContext.drawImage(image, 0, 0, width, height);
  else { sourceContext.fillStyle = '#28494e'; sourceContext.fillRect(0, 0, width, height); }
  const relief = sourceContext.getImageData(0, 0, width, height).data;

  const mask = createSurface();
  mask.width = width; mask.height = height;
  const maskContext = mask.getContext('2d', { willReadFrequently:true });
  maskContext.fillStyle = '#fff';
  if (geometry?.land) {
    const projection = geoEquirectangular().scale(width / (2 * Math.PI)).translate([width / 2, height / 2]).precision(0.2);
    const path = geoPath(projection, maskContext);
    maskContext.beginPath(); path(geometry.land); maskContext.fill();
  }
  const land = maskContext.getImageData(0, 0, width, height).data;
  const output = sourceContext.createImageData(width, height);
  const mix = (a, b, t) => a + (b - a) * t;
  for (let p = 0; p < width * height; p++) {
    const gray = relief[p * 4] / 255;
    const cover = geometry?.land ? land[p * 4 + 3] / 255 : clamp((gray - 0.29) * 18, 0, 1);
    const offset = p * 4;
    if (cover > 0.01) {
      const elevation = clamp((gray - 0.16) / 0.86, 0, 1);
      const low = [20, 50, 55], high = [135, 164, 148];
      output.data[offset] = mix(low[0], high[0], elevation);
      output.data[offset + 1] = mix(low[1], high[1], elevation);
      output.data[offset + 2] = mix(low[2], high[2], elevation);
      const coast = 1 - cover;
      output.data[offset] = mix(output.data[offset], 29, coast);
      output.data[offset + 1] = mix(output.data[offset + 1], 111, coast);
      output.data[offset + 2] = mix(output.data[offset + 2], 125, coast);
    } else {
      const bathymetry = clamp(gray * 2.2, 0, 1);
      output.data[offset] = mix(5, 18, bathymetry);
      output.data[offset + 1] = mix(20, 49, bathymetry);
      output.data[offset + 2] = mix(34, 66, bathymetry);
    }
    output.data[offset + 3] = 255;
  }
  sourceContext.putImageData(output, 0, 0);
  if (geometry?.borders) {
    const projection = geoEquirectangular().scale(width / (2 * Math.PI)).translate([width / 2, height / 2]).precision(0.2);
    const path = geoPath(projection, sourceContext);
    sourceContext.beginPath(); path(geometry.borders);
    sourceContext.strokeStyle = 'rgba(173,215,207,.36)'; sourceContext.lineWidth = 0.72;
    sourceContext.stroke();
  }
  return source;
}

export function createGlobe(container, { onSelect = () => {}, onEarthquakeSelect = () => {}, onConflictSelect = () => {} } = {}) {
  const glCanvas = createSurface();
  glCanvas.style.cssText = 'position:absolute;inset:0;display:block;width:100%;height:100%;pointer-events:none;';
  container.append(glCanvas);
  const canvas = createSurface();
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'group');
  canvas.setAttribute('aria-label', 'Interactive globe. Drag or use arrow keys to rotate. Plus and minus zoom. Use brackets to move between map points. Enter opens details and the list of records at that point. Home resets the view.');
  canvas.style.cssText = 'position:absolute;inset:0;z-index:1;display:block;width:100%;height:100%;touch-action:pinch-zoom;cursor:grab;';
  container.append(canvas);
  const status = document.createElement('span');
  status.setAttribute('role', 'status');
  status.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)';
  container.append(status);
  const ctx = canvas.getContext('2d');
  const gl = glCanvas.getContext('webgl', { alpha:true, antialias:true, powerPreference:'high-performance' });
  let renderer = null;
  if (gl) {
    try { renderer = createSphereRenderer(gl); }
    catch (error) { console.warn('3D globe unavailable:', error.message); }
  }
  const reliefSurface = createSurface();
  const base = createSurface();
  const projection = geoOrthographic().clipAngle(90).precision(0.45);
  const controller = new AbortController();
  const listen = (kind, fn, options = {}) => canvas.addEventListener(kind, fn, { ...options, signal: controller.signal });
  const view = { ...INITIAL_VIEW };
  let geometry, texture, reliefImage, groups = [], selection = null, selectedId = null, hovered = null;
  const layerGroups = {report:[], conflict:[], earthquake:[]};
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
    canvas.width = glCanvas.width = base.width = Math.max(1, Math.round(width * ratio));
    canvas.height = glCanvas.height = base.height = Math.max(1, Math.round(height * ratio));
    invalidate();
  }

  function refreshGroups() {
    const selectedKind = selection?.kind;
    const previousId = selectedId;
    const priority = {report:0, conflict:1, earthquake:2};
    groups = [...layerGroups.report, ...layerGroups.conflict, ...layerGroups.earthquake]
      .sort((a, b) => priority[a.kind] - priority[b.kind]);
    if (selectedKind && previousId != null) {
      selection = groups.find(group => group.kind === selectedKind
        && group.items.some(item => item.id === previousId)) || null;
      if (!selection) { selectedId = null; flight = null; }
    }
    hovered = null;
    points = [];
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
    if (renderer) {
      renderer.draw(glCanvas, width, height, cx, cy, radius, view);
    } else {
      g.beginPath(); g.arc(cx, cy, radius, 0, Math.PI * 2);
      g.fillStyle = '#132a36'; g.fill();
      if (texture) {
        const fast = Boolean(drag?.moved || flight);
        const diameter = clamp(Math.ceil(radius * 2 * (fast ? 0.72 : Math.min(1.45, dpr))), 100, fast ? 360 : 900);
        paintRelief(reliefSurface, texture, view.lon, view.lat, diameter);
        g.drawImage(reliefSurface, cx - radius, cy - radius, radius * 2, radius * 2);
      } else if (geometry) {
        g.beginPath(); path(geometry.land); g.fillStyle = '#668486'; g.fill();
      }
    }
    g.save();
    g.beginPath(); g.arc(cx, cy, Math.max(0, radius - 0.45), 0, Math.PI * 2); g.clip();
    g.beginPath(); path(graticule); g.lineWidth = 0.56;
    g.strokeStyle = 'rgba(168,207,207,.26)'; g.stroke();
    if (geometry && !renderer) {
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
    const visible = [];
    for (const group of groups) {
      if (geoDistance([view.lon, view.lat], group.coords) >= Math.PI / 2 - 0.006) continue;
      const [x, y] = projection(group.coords);
      if (x < 0 || x > width || y < 0 || y > height) continue;
      visible.push({ group, x, y });
    }
    points = visible;
    if (view.zoom < 2) {
      // Numbered screen-space hex cells separate dense global views; zoom 2+ shows event points.
      const size = 25, bins = new Map(), otherPoints = [];
      for (const point of visible) {
        if (point.group.kind !== 'conflict') { otherPoints.push(point); continue; }
        let q = 2 / 3 * point.x / size;
        let r = (-point.x / 3 + Math.sqrt(3) / 3 * point.y) / size;
        const s = -q - r;
        let rq = Math.round(q), rr = Math.round(r), rs = Math.round(s);
        const dq = Math.abs(rq - q), dr = Math.abs(rr - r), ds = Math.abs(rs - s);
        if (dq > dr && dq > ds) rq = -rr - rs;
        else if (dr > ds) rr = -rq - rs;
        else rs = -rq - rr;
        const key = rq + ':' + rr;
        if (!bins.has(key)) bins.set(key, {entries:[],x:size * 1.5 * rq,y:size * Math.sqrt(3) * (rr + rq / 2)});
        bins.get(key).entries.push(point);
      }
      const conflictsAtScale = [];
      for (const [key, bucket] of bins) {
        const count = bucket.entries.reduce((sum, point) => sum + point.group.items.length, 0);
        if (count < 2) conflictsAtScale.push(bucket.entries[0]);
        else conflictsAtScale.push({...mergeConflictPoints(bucket.entries, key),x:bucket.x,y:bucket.y});
      }
      // Only the numbered aggregates may move. Individual event coordinates stay fixed.
      points = [...otherPoints, ...conflictsAtScale.filter(point => !point.group.cluster)];
      for (const point of conflictsAtScale.filter(point => point.group.cluster)) {
        const size = markerSize(point.group);
        const {x,y} = point;
        let best = -Infinity;
        for (let offset = 0; offset <= 24 && best < 0; offset += 6) {
          for (let step = 0; step < (offset ? 12 : 1); step++) {
            const px = x + offset * Math.cos(step * Math.PI / 6);
            const py = y + offset * Math.sin(step * Math.PI / 6);
            let gap = Math.min(px,width-px,py,height-py) - size - 2;
            gap = Math.min(gap,radius - Math.hypot(px-cx,py-cy));
            for (const other of points) {
              gap = Math.min(gap,Math.hypot(px-other.x,py-other.y) - size - markerSize(other.group) - 4);
              if (gap <= best) break;
            }
            if (gap > best) { best = gap; point.x = px; point.y = py; }
          }
        }
        points.push(point);
      }
    }
    const occupied = [];
    ctx.font = '600 11px ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const order = [...points].sort((a, b) =>
      Number(b.group.key === hovered?.key || b.group === selection) - Number(a.group.key === hovered?.key || a.group === selection));
    for (const { group, x, y } of order) {
      const active = group === selection || group.key === hovered?.key;
      const seismic = group.kind === 'earthquake';
      if ((seismic || group.cluster) && !active) continue;
      let label = group.label.toLocaleUpperCase();
      if (seismic) {
        const quake = group.items.find(item => group === selection && item.id === selectedId) || group.items[0];
        label = Number.isFinite(quake.magnitude) ? 'M ' + quake.magnitude.toFixed(1) : 'EPICENTER';
      } else if (group.kind === 'conflict') {
        label = group.cluster ? 'EVENTS · ' + group.clusterCount : 'CONFLICT · ' + label;
      }
      if (!group.cluster && group.items.length > 1) label += ' · ' + group.items.length;
      if (!active && (occupied.length >= 5 || Math.hypot(x - cx, y - cy) > radius * 0.89)) continue;
      const w = Math.ceil(ctx.measureText(label).width) + 12, h = 19;
      const gap = markerSize(group) + (active ? 9 : 5);
      const candidates = [[x + gap, y - h / 2], [x - gap - w, y - h / 2],
        [x - w / 2, y - gap - h], [x - w / 2, y + gap]];
      const inside = candidates.filter(([left, top]) => left >= 3 && left + w <= width - 3 && top >= 3 && top + h <= height - 3);
      const position = inside.find(([left, top]) => {
        if (occupied.some(box => left < box.x + box.w + 3 && left + w > box.x - 3
          && top < box.y + box.h + 3 && top + h > box.y - 3)) return false;
        return !points.some(point => {
          const r = markerSize(point.group) + 2;
          return point.x + r > left && point.x - r < left + w && point.y + r > top && point.y - r < top + h;
        });
      }) || (active && inside[0]);
      if (!position) continue;
      const [left, top] = position;
      ctx.fillStyle = '#101f27';
      ctx.fillRect(left, top, w, h);
      ctx.strokeStyle = active ? '#f2f6f4' : '#839a9e';
      ctx.lineWidth = 0.7; ctx.strokeRect(left + 0.5, top + 0.5, w - 1, h - 1);
      ctx.fillStyle = '#f2f6f4';
      ctx.fillText(label, left + 6, top + h / 2);
      occupied.push({ x:left, y:top, w, h });
    }
    // Draw focused markers last so neighbors cannot obscure the selection.
    const normal = points.filter(({group}) => group !== selection && group.key !== hovered?.key);
    const focused = points.filter(({group}) => group === selection || group.key === hovered?.key);
    for (const { group, x, y } of [...normal, ...focused]) {
      const active = group === selection || group.key === hovered?.key;
      const size = markerSize(group);
      if (active) {
        ctx.beginPath();
        ctx.arc(x, y, size + 5, 0, Math.PI * 2);
        ctx.lineWidth = 4; ctx.strokeStyle = '#0a141b'; ctx.stroke();
        ctx.lineWidth = 1.8; ctx.strokeStyle = '#ffffff'; ctx.stroke();
      }
      ctx.beginPath();
      if (group.kind === 'earthquake') {
        ctx.moveTo(x, y - size); ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size); ctx.lineTo(x - size, y); ctx.closePath();
        ctx.fillStyle = '#70ebde';
      } else if (group.kind === 'conflict' && group.items.length === 1) {
        ctx.moveTo(x, y - size); ctx.lineTo(x + size, y + size * 0.75);
        ctx.lineTo(x - size, y + size * 0.75); ctx.closePath();
        ctx.fillStyle = '#ff8b85';
      } else {
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fillStyle = group.kind === 'report' ? '#ffb575' : '#762d3a';
      }
      ctx.fill();
      ctx.strokeStyle = '#10212a'; ctx.lineWidth = 3.5; ctx.stroke();
      ctx.strokeStyle = group.kind === 'conflict' ? '#ffb1ab' : group.kind === 'earthquake' ? '#b2fff3' : '#ffcc9e';
      ctx.lineWidth = 1.3; ctx.stroke();
      if (group.kind === 'conflict' && group.items.length > 1) {
        ctx.font = '700 11px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#fff7f4';
        ctx.fillText(String(group.items.length), x, y + 0.5, size * 2 - 3);
      }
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
    refreshGroups();
    invalidate();
  }

  function reset() {
    selection = null; selectedId = null;
    flight = null; hovered = null; Object.assign(view, INITIAL_VIEW);
    refreshGroups();
    invalidate();
  }

  function selectItem(group, id, { center = false } = {}) {
    if (center && group?.kind === 'conflict' && view.zoom < 2) {
      view.zoom = 2.05;
      refreshGroups();
      group = groups.find(entry => entry.kind === 'conflict' && entry.items.some(item => item.id === id)) || group;
    }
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
    return group?.items || [];
  }

  function setLayer(kind, items) {
    layerGroups[kind] = makeGroups(items, kind);
    refreshGroups();
    invalidate(false);
  }

  function focusCluster(group) {
    const [lon, lat] = group.coords;
    selection = null; selectedId = null; hovered = null; flight = null;
    view.zoom = clamp(Math.max(2.05, view.zoom * 1.8), 0.65, 3.2);
    refreshGroups();
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      view.lon = lon; view.lat = lat;
    } else {
      flight = {start:performance.now(), lon:view.lon, lat:view.lat, dx:wrap(lon - view.lon), dy:lat - view.lat};
    }
    status.textContent = 'Zooming to a cluster of ' + group.clusterCount + ' UCDP conflict events.';
    invalidate();
  }

  function openSelection() {
    if (selection?.cluster) { focusCluster(selection); return; }
    if (selection?.kind === 'earthquake') onEarthquakeSelect(selectedId);
    else if (selection?.kind === 'conflict') onConflictSelect(selectedId);
    else if (selection) onSelect(selectedId);
  }

  function hit(event) {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    let distance = Infinity, best = null;
    for (const p of points) {
      const delta = Math.hypot(x - p.x, y - p.y);
      const tolerance = Math.max(markerSize(p.group) + 4, event.pointerType === 'touch' ? 22 : 14);
      if (delta <= tolerance && delta < distance) { distance = delta; best = p.group; }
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
      if (group !== selection) selectItem(group, group.items[0].id);
      openSelection();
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
      if (!groups.length) { status.textContent = 'No mapped reports or events.'; return; }
      const i = groups.indexOf(selection);
      const direction = event.key === ']' ? 1 : -1;
      const next = i < 0 ? (direction > 0 ? 0 : groups.length - 1) : (i + direction + groups.length) % groups.length;
      const group = groups[next], item = group.items[0];
      selectItem(group, item.id, { center: true });
      const description = group.kind === 'earthquake'
        ? 'USGS earthquake. ' + item.title + ', ' + item.occurred_at
        : group.kind === 'conflict'
          ? ['UCDP conflict event', item.country, item.where_description || item.admin1, item.date_end, item.conflict_name].filter(Boolean).join(', ')
          : group.label + '. ' + (item.displayTitle || item.title);
      const count = group.items.length > 1 ? group.items.length + ' records at this point. ' : '';
      status.textContent = 'Point ' + (next + 1) + ' of ' + groups.length + '. ' + count + description + '. Press Enter to open.';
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
    .then(data => {
      geometry = data;
      if (renderer && reliefImage) renderer.setTexture(makeEarthTexture(geometry, reliefImage));
      invalidate();
    })
    .catch(error => { if (!disposed) { status.textContent = 'Country boundaries unavailable.'; console.warn(error.message); } });
  loadRelief(!renderer).then(data => {
    texture = data; reliefImage = data.image;
    if (renderer) renderer.setTexture(makeEarthTexture(geometry, reliefImage));
    invalidate();
  })
    .catch(() => { if (!disposed) status.textContent = 'Showing the simplified atlas.'; });
  return {
    select: (id, options) => selectKind('report', id, options),
    selectEarthquake: (id, options) => selectKind('earthquake', id, options),
    selectConflict: (id, options) => selectKind('conflict', id, options),
    setStories: items => setLayer('report', items),
    setEarthquakes: items => setLayer('earthquake', items),
    setConflicts: items => setLayer('conflict', items),
    zoomBy, reset, rotate,
    destroy() {
      disposed = true; observer.disconnect(); controller.abort(); cancelAnimationFrame(frame);
      renderer?.dispose(); canvas.remove(); glCanvas.remove(); status.remove();
    },
  };
}
