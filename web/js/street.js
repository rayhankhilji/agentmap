// A street made by one call of survey_place, to walk through. Nothing here decides what a wall is or why it is plain:
// that is copied from the file by web/bake/street.py.
import * as T from '../vendor/three.module.min.js'

T.ColorManagement.enabled = false
// In the one-file page every picture and number is inside the page; otherwise they lie beside it.
// There nothing may be fetched, not even a data: address, because some hosts forbid it.
const INSIDE = globalThis.STREET_FILES, file = (name) => INSIDE ? INSIDE[name] : `../demo/lille/${name}`
const inside = (name) => new Response(Uint8Array.from(atob(INSIDE[name].split(',')[1]), (c) => c.charCodeAt(0)))
const get = async (name) => INSIDE ? inside(name) : need(await fetch(file(name)))
const EYE = 1.65, HIGH = 40
const $ = (id) => document.getElementById(id)
const canvas = $('view'), stage = $('stage'), small = matchMedia('(max-width: 820px)'), still = matchMedia('(prefers-reduced-motion: reduce)')

const unpack = async (r) => new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
const need = (r) => { if (!r.ok) throw new Error(`${r.url}: ${r.status}`); return r }
const [D, BIN, CREDITS] = await Promise.all([get('street.json').then((r) => r.json()), get('street.bin.gz').then(unpack), get('CREDITS.txt').then((r) => r.text())])
  .catch((e) => { $('wait').textContent = 'The street could not be loaded'; throw e })

// ---- numbers were stored column by column as differences
function column(at, k, n) {
  const d = new Uint16Array(BIN, at + 2 * k * n, n), out = new Uint16Array(n)
  for (let i = 0, v = 0; i < n; i++) out[i] = v = (v + d[i]) & 65535
  return out
}
function geometry(l) {
  const g = new T.BufferGeometry(), xyz = new Float32Array(l.n * 3)
  for (let k = 0; k < 3; k++) { const c = new Int16Array(column(l.at[0], k, l.n).buffer); for (let i = 0; i < l.n; i++) xyz[3 * i + k] = c[i] * D.step }
  g.setAttribute('position', new T.BufferAttribute(xyz, 3))
  if (l.uv) {
    const uv = new Uint16Array(l.n * 2)
    for (let k = 0; k < 2; k++) { const c = column(l.uv[0], k, l.n); for (let i = 0; i < l.n; i++) uv[2 * i + k] = c[i] }
    g.setAttribute('uv', new T.BufferAttribute(uv, 2, true))
  }
  g.setIndex(new T.BufferAttribute(column(l.index[0], 0, l.index[1]), 1))
  g.userData.tag = column(l.tag[0], 0, l.n)
  return g
}

// ---- where one can stand
const F = D.floor, high = new Int16Array(column(F.high[0], 0, F.high[1]).buffer), solid = new Uint8Array(BIN, F.solid[0], F.solid[1])
function ground(x, z) {
  const s = (F.side - 1) / (2 * F.half), c = Math.min(F.side - 1.001, Math.max(0, (x + F.half) * s)), r = Math.min(F.side - 1.001, Math.max(0, (z + F.half) * s))
  const i = Math.floor(c), j = Math.floor(r), a = c - i, b = r - j, q = (r, c) => high[r * F.side + c]
  return ((q(j, i) * (1 - a) + q(j, i + 1) * a) * (1 - b) + (q(j + 1, i) * (1 - a) + q(j + 1, i + 1) * a) * b) * D.step
}
function blocked(x, z) {
  if (Math.abs(x) > F.half - 2 || Math.abs(z) > F.half - 2) return true
  const k = F.cells / (2 * F.half), i = Math.floor((z + F.half) * k) * F.cells + Math.floor((x + F.half) * k)
  return (solid[i >> 3] >> (7 - (i & 7))) & 1
}
function onStreet(x, z) { // the nearest point of the middle of the street, and its direction
  let best = null
  for (const l of D.line) for (let i = 1; i < l.length; i++) {
    const [ax, az] = l[i - 1], dx = l[i][0] - ax, dz = l[i][1] - az, n = dx * dx + dz * dz
    const t = Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / n)), px = ax + t * dx, pz = az + t * dz, d = Math.hypot(px - x, pz - z)
    if (!best || d < best.d) best = { d, x: px, z: pz, dx: dx / Math.sqrt(n), dz: dz / Math.sqrt(n) }
  }
  return best
}

// ---- drawing
const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' })
renderer.outputColorSpace = T.LinearSRGBColorSpace
renderer.setClearColor(0xdce2e4)
const scene = new T.Scene(), camera = new T.PerspectiveCamera(60, 1, 0.12, 420)
camera.rotation.order = 'YXZ'
let dirty = true
const none = new T.DataTexture(new Uint8Array([120, 120, 120, 255]), 1, 1)
none.needsUpdate = true
const shared = { black: { value: 1 } }
const vert = `varying vec2 vUv; varying vec3 vW; varying vec3 vV;
void main(){ vUv=uv; vW=position; vec4 v=modelViewMatrix*vec4(position,1.); vV=v.xyz; gl_Position=projectionMatrix*v; }`
const frag = `varying vec2 vUv; varying vec3 vW; varying vec3 vV;
uniform sampler2D far, near, hidden; uniform float sharp, black; uniform vec4 rect;
const vec3 INK=vec3(.063,.071,.078), GREY=vec3(.80,.82,.83);
void main(){
#ifdef SOLID
  vec3 n=normalize(cross(dFdx(vW),dFdy(vW)));
  float up=max(n.y,0.), side=.5+.5*dot(normalize(vec3(n.x,0.,n.z)+1e-5),normalize(vec3(.45,0.,.9)));
  vec3 c=mix(GREY*(.70+.22*side+.10*up), INK*(.72+.62*side+.5*up), black);
#else
  #ifdef GROUND
    vec2 u=(vW.xz+vec2(HALF))/(2.*HALF);
  #else
    vec2 u=vUv;
  #endif
  vec3 c=mix(texture2D(far,u).rgb, texture2D(near,(u-rect.xy)/(rect.zw-rect.xy)).rgb, sharp);
  #ifdef GROUND
    float h=smoothstep(.4,.6,texture2D(hidden,u).r);
    c=mix(c, mix(GREY*.86,INK,black), h);
  #endif
#endif
  gl_FragColor=vec4(c,1.);
}`
function material(defines, extra = {}) {
  return new T.ShaderMaterial({
    vertexShader: vert, fragmentShader: frag, defines, side: T.DoubleSide,
    uniforms: { far: { value: none }, near: { value: none }, hidden: { value: none }, sharp: { value: 0 }, rect: { value: new T.Vector4(0, 0, 1, 1) }, black: shared.black, ...extra },
  })
}
const meshes = {}
for (const [name, l] of Object.entries(D.layout)) {
  const kind = name.startsWith('ground') ? 'ground' : name === 'roofs' ? 'roofs' : name.startsWith('front_') ? 'front' : 'solid'
  const m = material(kind === 'solid' ? { SOLID: 1 } : kind === 'ground' ? { GROUND: 1, HALF: (F.half + 10).toFixed(1) } : {})
  if (kind === 'solid') { m.polygonOffset = true; m.polygonOffsetFactor = 1; m.polygonOffsetUnits = 2 }
  if (kind === 'ground') m.uniforms.rect.value.fromArray(D.tiles[name])
  const mesh = meshes[name] = new T.Mesh(geometry(l), m)
  mesh.name = name
  mesh.userData.kind = kind
  mesh.geometry.computeBoundingSphere()
  mesh.geometry.computeBoundingBox()
  scene.add(mesh)
}

// A phone gets the sharp pictures at 0.7 of their width: half the memory, and still more pixels than its screen shows.
const shrink = (im, k) => {
  const c = document.createElement('canvas')
  c.width = Math.round(im.width * k)
  c.height = Math.round(im.height * k)
  const g = c.getContext('2d')
  g.imageSmoothingQuality = 'high'
  g.drawImage(im, 0, 0, c.width, c.height)
  return c
}
const load = (name) => new Promise((done, fail) => new T.TextureLoader().load(file(name), (t) => {
  if (name.includes('-near') && small.matches) t.image = shrink(t.image, .7)
  if (name.includes('-plain')) { t.image = shrink(t.image, .5); t.format = T.RedFormat }
  t.flipY = false
  t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy())
  t.generateMipmaps = true
  t.minFilter = T.LinearMipmapLinearFilter
  done(t)
}, undefined, fail))

// ---- sharp pictures for what is near; given back when one has walked on
const sharp = Object.values(meshes).filter((m) => m.userData.kind !== 'solid').map((mesh) => ({ mesh, state: '' }))
let loading = 0
function sharpen() {
  const p = camera.position, up = view.up
  for (const s of sharp) {
    const k = s.mesh.userData.kind, box = s.mesh.geometry.boundingBox
    s.d = k === 'roofs' ? (up > 6 ? 0 : 999) : box.distanceToPoint(p)
  }
  const reach = small.matches ? 22 : 45
  for (const s of sharp) if (s.state === 'on' && s.d > reach + 15) {
    const u = s.mesh.material.uniforms
    u.far.value = s.far
    u.sharp.value = 0
    u.near.value.dispose()
    u.near.value = none
    s.state = ''
  }
  for (const s of sharp.filter((s) => !s.state && s.d < reach).sort((a, b) => a.d - b.d)) {
    if (loading >= 3) break
    loading++
    s.state = 'loading'
    load(`${s.mesh.name}-near.webp`).then((t) => {
      const u = s.mesh.material.uniforms
      u.near.value = t
      s.far = u.far.value
      if (s.mesh.userData.kind !== 'ground') { u.far.value = none; s.far.dispose() } // comes back by itself when it is drawn again
      s.mesh.material.uniforms.sharp.value = 1
      s.state = 'on'
      dirty = true
    }, () => { s.state = 'failed' }).finally(() => { loading--; sharpen() })
  }
}

// ---- walking
const view = { x: 0, z: 0, yaw: 0, pitch: 0, up: 0 }, held = new Set()
let trip = null, wantUp = 0
function look(v) {
  camera.position.set(v.x, ground(v.x, v.z) + EYE + v.up, v.z)
  camera.rotation.set(v.pitch, v.yaw, 0)
  // Black in the street, where it reads as a gap; light grey from above, where black would cut the roofs to pieces.
  shared.black.value = 1 - T.MathUtils.smoothstep(v.up, 5, 26)
  dirty = true
}
const turn = (a) => Math.atan2(Math.sin(a), Math.cos(a))
function go(to, seconds = 1.6) {
  to = { ...view, ...to }
  wantUp = to.up
  $('rise').textContent = wantUp > 1 ? 'Back to the street' : 'Rise to 40 m'
  $('rise').setAttribute('aria-pressed', wantUp > 1)
  if (still.matches) { Object.assign(view, to); trip = null; look(view); sharpen(); return }
  trip = { from: { ...view }, to: { ...to, yaw: view.yaw + turn(to.yaw - view.yaw) }, t: 0, seconds }
}
function rise() {
  if (wantUp > 1) {
    const s = blocked(view.x, view.z) ? onStreet(view.x, view.z) : view
    go({ x: s.x, z: s.z, up: 0, pitch: .06 }, 2.4)
  } else go({ up: HIGH - EYE, pitch: -.62 }, 2.6)
}
function walk(dt) {
  const has = (...k) => k.some((c) => held.has(c))
  const f = has('ArrowUp', 'KeyW', 'walk') - has('ArrowDown', 'KeyS'), s = has('KeyD') - has('KeyA'), r = has('ArrowLeft', 'KeyQ') - has('ArrowRight', 'KeyE')
  if (!f && !s && !r) return false
  trip = null
  view.yaw += r * 1.5 * dt
  const v = (view.up > 5 ? 14 : 3.2) * (has('ShiftLeft', 'ShiftRight') ? 2.2 : 1) * dt, n = Math.hypot(f, s) || 1
  const dx = (-Math.sin(view.yaw) * f + Math.cos(view.yaw) * s) * v / n, dz = (-Math.cos(view.yaw) * f - Math.sin(view.yaw) * s) * v / n
  const free = (x, z) => view.up > 5 ? Math.abs(x) < F.half - 2 && Math.abs(z) < F.half - 2 : !blocked(x, z)
  if (free(view.x + dx, view.z + dz)) { view.x += dx; view.z += dz } else if (free(view.x + dx, view.z)) view.x += dx
  else if (free(view.x, view.z + dz)) view.z += dz
  look(view)
  return true
}

let last = 0, checked = 0
function frame(now) {
  requestAnimationFrame(frame)
  const dt = Math.min(.05, (now - last) / 1000)
  last = now
  if (trip) {
    trip.t = Math.min(1, trip.t + dt / trip.seconds)
    const e = trip.t < .5 ? 4 * trip.t ** 3 : 1 - (2 - 2 * trip.t) ** 3 / 2
    for (const k in view) view[k] = trip.from[k] + (trip.to[k] - trip.from[k]) * e
    look(view)
    if (trip.t === 1) trip = null
  }
  walk(dt)
  if (now - checked > 300 && dirty) { checked = now; sharpen() }
  if (!dirty) return
  dirty = false
  renderer.render(scene, camera)
  place()
  here()
}
function size() {
  const w = stage.clientWidth, h = stage.clientHeight
  renderer.setPixelRatio(Math.min(devicePixelRatio, small.matches ? 1.75 : 2))
  renderer.setSize(w, h, false)
  camera.aspect = w / h
  camera.fov = w > h ? 58 : 72
  camera.updateProjectionMatrix()
  dirty = true
}
new ResizeObserver(size).observe(stage)

// ---- asking about a wall
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e }
const link = (text, url) => { const a = el('a', text); a.href = url; a.rel = 'noreferrer'; return a }
const cm = (n) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n)} cm`
const day = (s) => s ? new Date(s).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'Europe/Paris' }) : 'unknown'
const byBuilding = new Map(D.plain.map((p) => [p.building, p]))
const pin = $('pin'), marks = new T.Group()
let at = null
scene.add(marks)
function place() {
  if (!at) return
  const p = at.clone().project(camera), w = stage.clientWidth, h = stage.clientHeight
  pin.hidden = p.z > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1
  pin.style.transform = `translate(${((p.x + 1) / 2 * w).toFixed(1)}px,${((1 - p.y) / 2 * h).toFixed(1)}px)`
}
function mark(point, text, measured) {
  at = point
  pin.textContent = text
  pin.className = measured ? 'measured' : 'none'
  dirty = true
}
function clear() { for (const m of [...marks.children]) { m.geometry.dispose(); marks.remove(m) } at = null; pin.hidden = true; dirty = true }

function span(name) { // the two ends of a front on the ground, and the way out of the wall
  const p = meshes[name].geometry.attributes.position, a = [p.getX(0), p.getZ(0)]
  const far = (o) => { let b = o, d = -1; for (let i = 0; i < p.count; i++) { const e = Math.hypot(p.getX(i) - o[0], p.getZ(i) - o[1]); if (e > d) { d = e; b = [p.getX(i), p.getZ(i)] } } return b }
  const b = far(a), c = far(b), mid = [(b[0] + c[0]) / 2, (b[1] + c[1]) / 2], n = Math.hypot(c[0] - b[0], c[1] - b[1]), s = onStreet(...mid)
  let out = [-(c[1] - b[1]) / n, (c[0] - b[0]) / n]
  if ((s.x - mid[0]) * out[0] + (s.z - mid[1]) * out[1] < 0) out = [-out[0], -out[1]]
  return { a: b, b: c, mid, out, width: n, foot: ground(mid[0] + out[0], mid[1] + out[1]) }
}
function ruler(s, y, colour) {
  const g = new T.BoxGeometry(s.width, .09, .05), m = new T.Mesh(g, new T.MeshBasicMaterial({ color: colour }))
  m.position.set(s.mid[0] + s.out[0] * .06, s.foot + y, s.mid[1] + s.out[1] * .06)
  m.rotation.y = -Math.atan2(s.b[1] - s.a[1], s.b[0] - s.a[0])
  marks.add(m)
}
function rows(list) { const dl = el('dl'); for (const [k, v, c] of list) { dl.append(el('dt', k)); const d = el('dd', typeof v === 'string' ? v : null, c); if (typeof v !== 'string') d.append(...[v].flat()); dl.append(d) } return dl }
function show(...parts) {
  const w = $('wall')
  w.replaceChildren(...parts)
  w.hidden = false
  w.className = parts[0].tagName === 'FIGURE' ? '' : 'plain'
  if (!small.matches) $('facts').scrollTop = 0
}
const height = (b) => b.height_m == null ? 'not known' : `${b.height_m.toFixed(1)} ± ${b.height_error_m.toFixed(1)} m, ${b.evidence}`

let current = -1
function front(f) {
  clear()
  current = f.number
  const s = span(f.name), fig = el('figure'), img = el('img'), p = f.photographs
  img.src = file(`${f.name}-near.webp`)
  img.alt = `Photograph on front ${f.number}, straightened`
  fig.append(img)
  const list = [['Taken', [...new Set(p.map((x) => day(x.taken)))].join(', ')], ['Source', p.flatMap((x, i) => [i ? ', ' : '', link(`${x.credit}${p.length > 1 ? ` (${i + 1})` : ''}`, x.url)])], ['Licence', link(p[0].license, p[0].license_url)]]
  if (f.misfit_cm == null) list.push(['Misfit', 'not checked'])
  else {
    list.push(['Misfit', `${cm(f.misfit_cm)} at the roof edge`, 'off'], ['', `${f.edge_photo_m.toFixed(1)} m in the photograph, ${f.edge_laser_m.toFixed(1)} m in the laser survey`])
    ruler(s, f.edge_laser_m, 0xd8330a)
    ruler(s, f.edge_photo_m, 0xf7f9f9)
  }
  if (!f.scale_measured) list.push(['Scale', 'not measured, rests on the recorded position of the camera'])
  list.push(['Width', `${f.width_m.toFixed(1)} m`])
  show(fig, el('h2', `Front ${f.number}, photographed`), rows(list))
  mark(new T.Vector3(s.mid[0], s.foot + (f.edge_laser_m ?? 8), s.mid[1]), f.misfit_cm == null ? `front ${f.number}` : cm(f.misfit_cm), f.misfit_cm != null)
}
function building(i, point) {
  clear()
  const b = D.buildings[i], p = byBuilding.get(b.id), has = D.fronts.find((f) => f.building === b.id)
  if (p) current = p.number
  const title = p ? `Front ${p.number}, no photograph on it` : 'No photograph on this wall'
  const why = p ? `${p.why[0].toUpperCase()}${p.why.slice(1)}.` : has ? `This building has its photograph on the street front, front ${has.number}. This side has none.` : `The call looked for photographs of the ${D.fronts.length + D.plain.length} fronts along ${D.name}. This building is not one of them.`
  show(el('h2', title), el('p', why), rows([...(p ? [['Width', `${p.width_m.toFixed(1)} m`]] : []), ...(b.name ? [['Name', b.name]] : []), ['Height', height(b)]]))
  mark(point, 'no photograph', false)
}
const above = D.above
function other(kind, hit) {
  clear()
  if (kind === 'roofs') {
    show(el('h2', 'Roof, photographed from above'), rows([['Source', above.picture], ['Taken', above.captured], ['Licence', `${above.license}, ${above.credit}`], ['Detail', `${(above.metres_per_pixel * 100).toFixed(1)} cm per pixel`], ['Height', height(D.buildings[hit.object.geometry.userData.tag[hit.face.a]])]]))
    mark(hit.point, 'roof', false)
  } else {
    show(el('h2', 'Tree'), el('p', 'Its place comes from OpenStreetMap or the laser survey, its height from the laser survey. Its shape is a stand-in.'))
    mark(hit.point, 'tree', false)
  }
}
const ray = new T.Raycaster()
function ask(x, y) {
  camera.updateMatrixWorld()
  ray.setFromCamera(new T.Vector2(x, y), camera)
  const hit = ray.intersectObjects(Object.values(meshes), false).find((h) => h.distance > .3)
  if (!hit) return
  const k = hit.object.userData.kind, name = hit.object.name
  if (k === 'front') front(D.fronts.find((f) => f.name === name))
  else if (k === 'ground') { if (view.up < 5 && !blocked(hit.point.x, hit.point.z)) go({ x: hit.point.x, z: hit.point.z }, Math.min(4, .6 + hit.distance / 9)) }
  else if (name.startsWith('height')) building(hit.object.geometry.userData.tag[hit.face.a], hit.point)
  else other(k === 'roofs' ? 'roofs' : 'tree', hit)
}

// ---- from front to front
const order = [...D.fronts.map((f) => ({ number: f.number, front: f })), ...D.plain.map((p) => ({ number: p.number, plain: p }))].sort((a, b) => a.number - b.number)
const wallOf = new Map()
for (const m of ['height_measured', 'height_recorded', 'height_guessed'].map((k) => meshes[k]).filter(Boolean)) {
  const p = m.geometry.attributes.position, tag = m.geometry.userData.tag
  for (let i = 0; i < p.count; i++) {
    const b = D.buildings[tag[i]].id
    if (!byBuilding.has(b)) continue
    const s = onStreet(p.getX(i), p.getZ(i)), w = wallOf.get(b) || { near: 99, pts: [] }
    w.near = Math.min(w.near, s.d)
    w.pts.push([p.getX(i), p.getZ(i), s.d, tag[i]])
    wallOf.set(b, w)
  }
}
function visit(step) {
  const i = order.findIndex((o) => o.number === current), o = order[i < 0 ? (step > 0 ? 0 : order.length - 1) : (i + step + order.length) % order.length]
  current = o.number
  let mid, tall = 12, tag
  if (o.front) { const s = span(o.front.name); mid = s.mid; tall = o.front.edge_photo_m || 12 } else {
    const w = wallOf.get(o.plain.building)
    if (!w) return
    const pts = w.pts.filter((p) => p[2] < w.near + 1.5)
    mid = [0, 1].map((k) => pts.reduce((a, p) => a + p[k], 0) / pts.length)
    tag = pts[0][3]
  }
  const s = onStreet(...mid), a = 8, x = s.x + s.dx * a, z = s.z + s.dz * a, st = blocked(x, z) ? s : { x, z }
  go({ x: st.x, z: st.z, up: 0, yaw: Math.atan2(st.x - mid[0], st.z - mid[1]), pitch: Math.atan2(tall * .5 - EYE, Math.hypot(st.x - mid[0], st.z - mid[1])) }, 1.8)
  if (o.front) front(o.front)
  else building(tag, new T.Vector3(mid[0], ground(...mid) + 4, mid[1]))
}

// ---- hands
let down = null
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); if (!down) down = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0 } })
canvas.addEventListener('pointermove', (e) => {
  if (!down || down.id !== e.pointerId) return
  const dx = e.clientX - down.x, dy = e.clientY - down.y, k = camera.fov * Math.PI / 180 / stage.clientHeight * 1.15
  down.moved += Math.abs(dx) + Math.abs(dy)
  down.x = e.clientX
  down.y = e.clientY
  if (down.moved < 6) return
  canvas.classList.add('drag')
  trip = null
  view.yaw += dx * k
  view.pitch = Math.max(-1.5, Math.min(1.4, view.pitch + dy * k))
  look(view)
})
const up = (e) => {
  if (!down || down.id !== e.pointerId) return
  const r = canvas.getBoundingClientRect()
  if (down.moved < 6 && e.type === 'pointerup') ask((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2)
  canvas.classList.remove('drag')
  down = null
}
canvas.addEventListener('pointerup', up)
canvas.addEventListener('pointercancel', up)
const KEYS = /^(Arrow(Up|Down|Left|Right)|Key[WASDQE]|Shift(Left|Right))$/
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || $('real').open || (e.target.matches('input') && e.code.startsWith('Arrow'))) return
  if (KEYS.test(e.code)) { held.add(e.code); if (e.code.startsWith('Arrow')) e.preventDefault() }
  else if (e.repeat) return
  else if (e.code === 'KeyR') rise()
  else if (e.code === 'KeyN') visit(1)
  else if (e.code === 'KeyP') visit(-1)
  else if (e.code === 'Enter' && e.target === canvas) ask(0, 0)
})
addEventListener('keyup', (e) => held.delete(e.code))
addEventListener('blur', () => held.clear())
const w = $('walk')
w.addEventListener('pointerdown', (e) => { w.setPointerCapture(e.pointerId); held.add('walk') })
for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) w.addEventListener(t, () => held.delete('walk'))
w.addEventListener('contextmenu', (e) => e.preventDefault())
w.addEventListener('keydown', (e) => { if (e.code === 'Space' || e.code === 'Enter') { held.add('walk'); e.preventDefault() } })
w.addEventListener('keyup', () => held.delete('walk'))
$('rise').addEventListener('click', rise)
$('ask').addEventListener('click', () => { $('real').showModal(); $('real').scrollTop = 0 })
$('next').addEventListener('click', () => visit(1))
$('prev').addEventListener('click', () => visit(-1))

// ---- the map: houses grey, fronts with a photograph white, fronts without one black
const map = $('map'), PLAN = 380, plan = document.createElement('canvas')
const px = (v) => (v + F.half) / (2 * F.half) * PLAN
plan.width = plan.height = map.width = map.height = PLAN
{
  const g = plan.getContext('2d'), im = g.createImageData(F.cells, F.cells), t = document.createElement('canvas')
  for (let i = 0; i < F.cells * F.cells; i++) im.data.set((solid[i >> 3] >> (7 - (i & 7))) & 1 ? [154, 165, 170, 255] : [220, 226, 228, 255], i * 4)
  t.width = t.height = F.cells
  t.getContext('2d').putImageData(im, 0, 0)
  g.drawImage(t, 0, 0, PLAN, PLAN)
  g.lineWidth = 7
  const bar = (a, b, c) => { g.strokeStyle = c; g.beginPath(); g.moveTo(px(a[0]), px(a[1])); g.lineTo(px(b[0]), px(b[1])); g.stroke() }
  for (const f of D.fronts) { const s = span(f.name); bar(s.a, s.b, '#ffffff') }
  for (const p of D.plain) {
    const w = wallOf.get(p.building)
    if (!w) continue
    const q = w.pts.filter((q) => q[2] < w.near + 1.5), s = onStreet(q[0][0], q[0][1]), along = (q) => q[0] * s.dx + q[1] * s.dz
    q.sort((a, b) => along(a) - along(b))
    bar(q[0], q[q.length - 1], '#101214')
  }
}
function here() {
  const g = map.getContext('2d')
  g.drawImage(plan, 0, 0)
  g.save()
  g.translate(px(view.x), px(view.z))
  g.rotate(-view.yaw)
  g.fillStyle = '#d8330a'
  g.strokeStyle = '#f7f9f9'
  g.lineWidth = 4
  g.beginPath()
  g.moveTo(0, -20); g.lineTo(13, 14); g.lineTo(0, 7); g.lineTo(-13, 14); g.closePath()
  g.stroke()
  g.fill()
  g.restore()
}
map.addEventListener('click', (e) => {
  const r = map.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width * 2 - 1) * F.half, z = ((e.clientY - r.top) / r.height * 2 - 1) * F.half
  const s = view.up > 5 ? { x: T.MathUtils.clamp(x, 2 - F.half, F.half - 2), z: T.MathUtils.clamp(z, 2 - F.half, F.half - 2) } : onStreet(x, z)
  if (view.up > 5 || !blocked(s.x, s.z)) go({ x: s.x, z: s.z, up: view.up }, 1.8)
})

// ---- what the page says, from the files
const all = D.fronts.length + D.plain.length
$('sum').textContent = `${D.fronts.length} of ${all} fronts along the street carry their photograph. Click any of the other ${D.plain.length} to read why it has none. Roofs and ground are photographed from above.`
$('credits').textContent = CREDITS
{
  const h = D.reply.building_heights, c = D.reply.counts, off = D.fronts.map((f) => Math.abs(f.misfit_cm)).filter((v) => v >= 0).sort((a, b) => a - b)
  const said = [
    ['Fronts', `${D.fronts.length} of ${all} are photographs, hung flat at their own scale. Balconies and door niches are only in the picture. At the roof edge they are ${Math.round((off[(off.length - 1) >> 1] + off[off.length >> 1]) / 2)} cm off the laser survey (median).`],
    ['Heights of buildings', `Of ${c.buildings} buildings: ${Object.entries(h).map(([k, n]) => `${n} ${k}`).join(', ')}.`],
    ['Roofs and ground', `Shape from the laser survey. The picture on them was taken from the air in ${above.captured}, ${(above.metres_per_pixel * 100).toFixed(1)} cm per pixel, so paving is blurred when you stand on it. Cars in it lie flat.`],
    ['Trees', 'Place from the map or the laser survey, height from the laser survey. The shape is a stand-in.'],
    ['People and cars on the walls', 'They stood in front when the photograph was taken.'],
    ['Black, and grey from above', 'Nobody photographed it, or its photograph did not fit and was left out.'],
    ['Not in it', 'Lamps, wires, bollards, benches and the sky. Nothing was put in to fill the gaps.'],
  ]
  for (const [a, b] of said) document.querySelector('#real dl').append(el('dt', a), el('dd', b))
}
$('typed').textContent = D.typed
$('took').textContent = `Run on ${day(D.recorded.at)}, ${D.recorded.seconds} seconds. It wrote one 3D file of ${(D.file_bytes / 1e6).toFixed(1)} MB, made smaller for this page.`
$('recorded').textContent = D.recorded_line
$('answered').textContent = D.reply.model_placed
$('sources').append(...[...new Set(D.fronts.flatMap((f) => f.photographs.map((p) => `${p.license}: ${p.credit}`))), `${above.license}: ${above.credit}, ${above.picture}, ${above.captured}`, ...D.reply.licenses].map((t) => el('li', t)))

// ---- first picture
// Begin where both sides ahead are photographed, looking along the street.
function start() {
  const spans = D.fronts.map((f) => span(f.name))
  let best = { score: -1 }
  for (const l of D.line) for (let i = 1; i < l.length; i++) {
    const [ax, az] = l[i - 1], n = Math.hypot(l[i][0] - ax, l[i][1] - az)
    for (let t = 0; t < n; t += 2) for (const way of [1, -1]) {
      const dx = (l[i][0] - ax) / n * way, dz = (l[i][1] - az) / n * way, x = ax + dx * way * t, z = az + dz * way * t
      if (blocked(x, z)) continue
      const side = [0, 0]
      for (const s of spans) {
        const u = [s.a, s.b].map(([px, pz]) => (px - x) * dx + (pz - z) * dz).sort((a, b) => a - b), v = (s.mid[0] - x) * dz - (s.mid[1] - z) * dx
        const from = Math.max(5, u[0]), to = Math.min(60, u[1])
        if (to > from && Math.abs(v) < 12) side[v > 0 ? 1 : 0] += Math.log(to / from) // as wide as it looks
      }
      const score = Math.min(...side)
      if (score > best.score) best = { score, x, z, yaw: Math.atan2(-dx, -dz) }
    }
  }
  return { x: best.x, z: best.z, yaw: best.yaw, pitch: .1, up: 0 }
}
Object.assign(view, start())
look(view)
const first = [load('ground-plain.webp').then((t) => { for (const m of Object.values(meshes)) if (m.userData.kind === 'ground') m.material.uniforms.hidden.value = t })]
for (const n of ['ground', 'roofs']) first.push(load(`${n}-far.webp`).then((t) => { for (const m of Object.values(meshes)) if (m.userData.kind === n) m.material.uniforms.far.value = t }))
for (const f of D.fronts) first.push(load(`${f.name}-far.webp`).then((t) => { meshes[f.name].material.uniforms.far.value = t }))
await Promise.all(first)
$('wait').remove()
canvas.dataset.ready = 1
requestAnimationFrame(frame)
window.street = { view, go, look, visit, ask, state: () => ({ trip: !!trip, loading, sharp: sharp.filter((s) => s.state === 'on').length, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, texture_MB: +(sharp.flatMap((s) => [s.mesh.material.uniforms.far.value, s.mesh.material.uniforms.near.value, s.mesh.material.uniforms.hidden.value]).filter((t, i, a) => t.image && a.indexOf(t) === i).reduce((a, t) => a + t.image.width * t.image.height * (t.format === T.RedFormat ? 1 : 4) * 4 / 3, 0) / 1e6).toFixed(0) }) }
