// The explorer. It reads an Agent Map workspace over HTTP, as plain files, and never writes to it:
//   <at>/index.json              record counts and files, asked for every two seconds on a local workspace
//   <at>/records/<kind>.jsonl    recognised by their fields, not by their name
//   <at>/files/ground/*/scene.json, files/site/place/place.json
import { loadPlace, makeRenderer, T } from './place.js'
import { sun } from './sun.js'
import { buildSurvey, readGrid } from './survey.js'

const $ = (s) => document.querySelector(s)
const DEMOS = { '../demo/paris/': 'Paris, by the Louvre' }
const LOCAL = '/workspace/'
const query = new URLSearchParams(location.search)
let at = query.get('at') || '../demo/paris/'
if (!at.endsWith('/')) at += '/'
if (new URL(at, location.href).origin !== location.origin) at = '../demo/paris/' // only folders this site itself serves
const small = matchMedia('(max-width: 820px)').matches, calm = matchMedia('(prefers-reduced-motion: reduce)').matches

const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props)
  for (const k of kids.flat()) if (k != null) e.append(k)
  return e
}
const json = async (p) => {
  const r = await fetch(at + p, { cache: 'no-cache' })
  if (!r.ok) throw new Error(`${at + p}: ${r.status}`)
  return r.json()
}
const inside = (p) => at + p.split('/').map(encodeURIComponent).join('/')
const webLink = (u) => (/^https?:\/\//.test(u || '') ? u : null)
const date = (s) => (s ? new Date(s).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' }) : 'date unknown')

// ---------------------------------------------------------------- state
const canvas = $('#view'), renderer = makeRenderer(canvas, { small }), camera = new T.PerspectiveCamera(45, 1, 0.3, 4000)
camera.up.set(0, 0, 1)
renderer.shadowMap.enabled = true
renderer.shadowMap.type = T.PCFSoftShadowMap
const world = new T.Scene(), data = { views: new Map(), measurements: new Map(), gaps: [], scene: null, place: null, index: null }
const light = new T.DirectionalLight(0xffffff, 2.3), fill = new T.HemisphereLight(0xffffff, 0x9aa7ad, 1.7)
light.shadow.mapSize.set(small ? 1024 : 2048, small ? 1024 : 2048)
light.shadow.bias = -0.0006
light.shadow.normalBias = 0.25
world.add(light, light.target, fill)
let survey, place, pins, spots = [], frame, mode = 'survey', dirty = true, chosen = null, tab = 'views'

// East, north, up in metres around the survey (or the painted place), the same frame as agentmap.core.Frame.
function makeFrame(origin) {
  const A = 6378137, E = 0.0066943799901413165, r = Math.PI / 180
  const ecef = (lat, lon, alt) => {
    const p = lat * r, q = lon * r, n = A / Math.sqrt(1 - E * Math.sin(p) ** 2)
    return [(n + alt) * Math.cos(p) * Math.cos(q), (n + alt) * Math.cos(p) * Math.sin(q), (n * (1 - E) + alt) * Math.sin(p)]
  }
  const base = origin.alt || 0, o = ecef(origin.lat, origin.lon, base), sp = Math.sin(origin.lat * r), cp = Math.cos(origin.lat * r), sq = Math.sin(origin.lon * r), cq = Math.cos(origin.lon * r)
  return (p) => {
    const [x, y, z] = ecef(p.lat, p.lon, p.alt ?? base).map((v, i) => v - o[i])
    return [-sq * x + cq * y, -sp * cq * x - sp * sq * y + cp * z, cp * cq * x + cp * sq * y + sp * z]
  }
}

// ---------------------------------------------------------------- camera
const orbit = { target: new T.Vector3(0, 0, 6), yaw: 215, pitch: 38, far: 260 }
let eye = null // standing in a photograph: { view, yaw, pitch, fov, mesh }
let fly = null
const aim = (yaw, pitch) => new T.Vector3(Math.sin(yaw * T.MathUtils.DEG2RAD) * Math.cos(pitch * T.MathUtils.DEG2RAD), Math.cos(yaw * T.MathUtils.DEG2RAD) * Math.cos(pitch * T.MathUtils.DEG2RAD), Math.sin(pitch * T.MathUtils.DEG2RAD))
function pose() {
  if (eye) return { p: eye.at.clone(), d: aim(eye.yaw, eye.pitch), fov: eye.fov }
  const d = aim(orbit.yaw, orbit.pitch)
  return { p: orbit.target.clone().addScaledVector(d, orbit.far), d: d.negate(), fov: 45 }
}
function travel(change) {
  const from = pose()
  change()
  fly = calm ? null : { from, t: 0 }
  dirty = true
}

const pointers = new Map()
let moved = 0, pinch = 0
canvas.addEventListener('contextmenu', (e) => e.preventDefault())
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId)
  pointers.set(e.pointerId, [e.clientX, e.clientY])
  if (pointers.size === 1) moved = 0
  canvas.classList.add('drag')
})
canvas.addEventListener('pointermove', (e) => {
  const last = pointers.get(e.pointerId)
  if (!last) return hover(e)
  const dx = e.clientX - last[0], dy = e.clientY - last[1]
  pointers.set(e.pointerId, [e.clientX, e.clientY])
  moved += Math.abs(dx) + Math.abs(dy)
  if (moved < 5) return
  fly = null
  document.body.classList.add('moved')
  if (pointers.size > 1) {
    const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1])
    if (pinch) zoom(pinch / d)
    pinch = d
    slide(dx / 2, dy / 2)
  } else if ((e.buttons & 2 || e.shiftKey) && !eye) slide(dx, dy)
  else turn(dx, dy)
  dirty = true
})
for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, (e) => {
  const single = pointers.size === 1
  pointers.delete(e.pointerId)
  pinch = 0
  if (!pointers.size) canvas.classList.remove('drag')
  if (n === 'pointerup' && single && moved < 5) click(e)
})
canvas.addEventListener('wheel', (e) => { e.preventDefault(); fly = null; zoom(Math.exp(e.deltaY * 0.0012)); document.body.classList.add('moved') }, { passive: false })
function turn(dx, dy) {
  if (eye) {
    const k = eye.fov / innerHeight
    eye.yaw -= dx * k
    eye.pitch = T.MathUtils.clamp(eye.pitch + dy * k, -85, 85)
  } else {
    orbit.yaw += dx * 0.3
    orbit.pitch = T.MathUtils.clamp(orbit.pitch + dy * 0.25, 3, 89)
  }
}
function slide(dx, dy) {
  if (eye) return turn(dx, dy)
  const k = (orbit.far * 0.83) / innerHeight, side = aim(orbit.yaw + 90, 0), ahead = aim(orbit.yaw, 0)
  orbit.target.addScaledVector(side, dx * k).addScaledVector(ahead, -dy * k)
}
function zoom(k) {
  if (eye) eye.fov = T.MathUtils.clamp(eye.fov * k, 20, 100)
  else orbit.far = T.MathUtils.clamp(orbit.far * k, 15, 1500)
  dirty = true
}
canvas.addEventListener('keydown', (e) => {
  const step = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 30], ArrowDown: [0, -30] }[e.key]
  if (step && e.shiftKey) slide(...step)
  else if (step) turn(...step)
  else if (e.key === '+' || e.key === '=') zoom(0.85)
  else if (e.key === '-') zoom(1.18)
  else if (e.key === 'Enter' && eye) walk()
  else return
  e.preventDefault()
  document.body.classList.add('moved')
  dirty = true
})
addEventListener('keydown', (e) => { if (e.key === 'Escape' && eye) leave() })

// ---------------------------------------------------------------- viewpoints
function placeViews() {
  if (pins) { world.remove(pins); pins.geometry.dispose() }
  spots = []
  const by = new Map(), limit = data.scene ? Math.max(...data.scene.size_m) / 2 + 30 : 400
  for (const v of data.views.values()) {
    const c = v.camera?.position
    if (!c) continue
    const p = frame(c), key = p.map((x) => Math.round(x * 2)).join()
    if (Math.hypot(p[0], p[1]) > limit * 1.5) continue
    v.local = p
    if (!by.has(key)) by.set(key, { p, views: [] })
    by.get(key).views.push(v)
  }
  spots = [...by.values()]
  const g = new T.CylinderGeometry(0.42, 0.42, 1, 10).rotateX(Math.PI / 2).translate(0, 0, 0.5)
  pins = new T.InstancedMesh(g, new T.MeshBasicMaterial(), Math.max(1, spots.length))
  pins.count = spots.length
  pins.frustumCulled = false
  const m = new T.Matrix4()
  spots.forEach((s, i) => {
    const ground = survey?.ground(s.p[0], s.p[1]) ?? s.p[2] - 2.4
    s.foot = ground
    s.eye = data.views.get(s.views[0].id)?.camera.position.alt == null ? ground + (s.views[0].camera.height_above_ground_m ?? 2.4) : s.p[2]
    pins.setMatrixAt(i, m.makeScale(1, 1, Math.max(1.5, s.eye - ground)).setPosition(s.p[0], s.p[1], ground))
  })
  paintPins()
  world.add(pins)
}
let hot = -1
function paintPins() {
  const c = new T.Color(), here = eye && spots.indexOf(eye.spot)
  spots.forEach((s, i) => pins.setColorAt(i, c.setHex(i === hot || i === here || s.fresh ? 0xd8330a : 0x101214)))
  if (pins.instanceColor) pins.instanceColor.needsUpdate = true
  dirty = true
}
const ray = new T.Raycaster()
const point = (e) => { const r = canvas.getBoundingClientRect(); ray.setFromCamera(new T.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera) }
/** The viewpoint under the pointer, with a margin that suits a finger. */
function spotAt(e) {
  const r = canvas.getBoundingClientRect(), q = new T.Vector3()
  let best = -1, d = e.pointerType === 'touch' ? 26 : 13
  spots.forEach((s, i) => {
    if (eye && s === eye.spot) return
    q.set(s.p[0], s.p[1], (s.foot + s.eye) / 2)
    if (eye && q.distanceTo(eye.at) > 45) return
    q.project(camera)
    if (q.z > 1) return
    const n = Math.hypot(((q.x + 1) / 2) * r.width - e.clientX + r.left, ((1 - q.y) / 2) * r.height - e.clientY + r.top)
    if (n < d) { d = n; best = i }
  })
  return best
}
function hover(e) {
  if (!pins || e.pointerType === 'touch') return
  const i = spotAt(e)
  canvas.classList.toggle('hot', i >= 0)
  if (i !== hot) { hot = i; paintPins() }
}
function click(e) {
  canvas.focus({ preventScroll: true })
  const i = pins ? spotAt(e) : -1
  if (i >= 0) return stand(nearestView(spots[i]))
  if (eye) return
  point(e)
  if (mode === 'survey' && survey) {
    const hit = ray.intersectObjects(survey.picks, false)[0]
    if (hit) return showBuilding(hit.object.userData.building)
  } else if (place) {
    const hit = ray.intersectObjects(place.group.children.filter((c) => c.name === 'walls' || c.name === 'ground'), false)[0], w = hit && place.sourceAt(hit)
    if (w != null && data.views.has(place.meta.views[w].id)) { place.uniforms.uPick.value = w; dirty = true; return showView(data.views.get(place.meta.views[w].id), true) }
    place.uniforms.uPick.value = -1
    dirty = true
  }
}
const nearestView = (s) => [...s.views].sort((a, b) => (b.camera.projection === 'equirectangular') - (a.camera.projection === 'equirectangular') || (b.provenance.captured_at || '').localeCompare(a.provenance.captured_at || ''))[0]

// ---------------------------------------------------------------- standing in a photograph
let asked = 0
async function stand(v) {
  const spot = spots.find((s) => s.views.includes(v))
  if (!spot) return showView(v)
  const ticket = ++asked, src = v.path && !v.path.startsWith('/') ? inside(v.path) : webLink(v.remote_url)
  showView(v)
  if (!src) return
  $('#wait').textContent = 'Fetching the photograph…'
  let picture
  try {
    const r = await fetch(src)
    if (!r.ok) throw new Error(r.status)
    const raw = await createImageBitmap(await r.blob()), max = Math.min(renderer.capabilities.maxTextureSize, small ? 4096 : 8192)
    picture = raw.width > max ? await createImageBitmap(raw, { resizeWidth: max, resizeHeight: Math.round((raw.height * max) / raw.width), resizeQuality: 'high' }) : raw
  } catch (e) {
    if (ticket === asked) $('#wait').textContent = 'The photograph could not be loaded. Its source may be out of reach.'
    return
  }
  if (ticket !== asked) return
  $('#wait').textContent = ''
  const tex = new T.Texture(picture)
  tex.flipY = false
  tex.minFilter = T.LinearFilter
  tex.generateMipmaps = false
  tex.wrapS = T.RepeatWrapping
  tex.needsUpdate = true
  const c = v.camera, where = new T.Vector3(spot.p[0], spot.p[1], spot.eye), pano = c.projection === 'equirectangular'
  const hf = c.hfov || 70, asp = picture.height / picture.width
  const rot = new T.Matrix4()
  { // camera axes: right, up, forward, from heading, pitch and roll
    const f = aim(c.heading ?? 0, c.pitch ?? 0), r0 = aim((c.heading ?? 0) + 90, 0), u0 = r0.clone().cross(f), a = (c.roll ?? 0) * T.MathUtils.DEG2RAD
    const right = r0.clone().multiplyScalar(Math.cos(a)).addScaledVector(u0, -Math.sin(a)), up = u0.clone().multiplyScalar(Math.cos(a)).addScaledVector(r0, Math.sin(a))
    rot.makeBasis(right, up, f).invert()
  }
  const mesh = new T.Mesh(new T.SphereGeometry(1, 32, 16), new T.ShaderMaterial({
    side: T.BackSide, transparent: true, depthTest: false, depthWrite: false,
    uniforms: { map: { value: tex }, m: { value: new T.Matrix3().setFromMatrix4(rot) }, mixing: { value: +$('#mix').value }, pano: { value: pano }, half_: { value: new T.Vector2(Math.tan((hf * Math.PI) / 360), Math.tan((hf * Math.PI) / 360) * asp) } },
    vertexShader: 'varying vec3 d; void main(){ d = position; vec4 q = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.); gl_Position = q; }',
    fragmentShader: `varying vec3 d; uniform sampler2D map; uniform mat3 m; uniform float mixing; uniform bool pano; uniform vec2 half_;
      void main(){ vec3 q = normalize(m * normalize(d)); vec2 uv;
        if (pano) uv = vec2(fract(atan(q.x, q.z) / 6.2831853 + .5), acos(clamp(q.y, -1., 1.)) / 3.14159265);
        else { if (q.z <= 0.) discard; uv = vec2(.5, .5) + vec2(q.x, -q.y) / q.z / half_ * .5; if (any(lessThan(uv, vec2(0.))) || any(greaterThan(uv, vec2(1.)))) discard; }
        gl_FragColor = vec4(textureLod(map, uv, 0.).rgb, mixing); }`,
  }))
  mesh.frustumCulled = false
  mesh.renderOrder = 10
  const old = eye
  travel(() => {
    eye = { view: v, spot, at: where, yaw: old && pano ? old.yaw : c.heading ?? 0, pitch: old && pano ? old.pitch : c.pitch ?? 0, fov: pano ? (small ? 85 : 72) : Math.min(95, 2 * Math.atan(Math.tan((hf * Math.PI) / 360) * asp) * T.MathUtils.RAD2DEG * 1.12), mesh }
  })
  drop(old)
  world.add(mesh)
  if (pins) pins.renderOrder = 11
  document.body.classList.add('inside')
  paintPins()
}
const drop = (e) => { if (e) { world.remove(e.mesh); e.mesh.material.uniforms.map.value.dispose(); e.mesh.material.dispose(); e.mesh.geometry.dispose() } }
function leave() {
  const old = eye
  asked++
  travel(() => { orbit.target.set(old.at.x, old.at.y, old.at.z); orbit.yaw = old.yaw + 180; orbit.pitch = 32; orbit.far = 90; eye = null })
  drop(old)
  document.body.classList.remove('inside')
  paintPins()
}
/** On to the next viewpoint in the direction one is looking. */
function walk() {
  const d = aim(eye.yaw, 0)
  let best, score = 0
  for (const s of spots) {
    const v = new T.Vector3(s.p[0], s.p[1], 0).sub(new T.Vector3(eye.at.x, eye.at.y, 0)), n = v.length(), q = v.dot(d) / n
    if (n > 1.5 && n < 40 && q > 0.75 && q / (n + 4) > score) { score = q / (n + 4); best = s }
  }
  if (best) stand(nearestView(best))
}
$('#leave').onclick = leave
$('#mix').oninput = (e) => { if (eye) eye.mesh.material.uniforms.mixing.value = +e.target.value; dirty = true }

// ---------------------------------------------------------------- what to show
function show(next) {
  mode = next
  if (place) { place.group.visible = mode !== 'survey'; place.uniforms.uMode.value = mode === 'source' ? 1 : 0; place.uniforms.uPick.value = -1 }
  if (survey) survey.group.visible = mode === 'survey' || !place
  $('#hours').style.visibility = mode === 'survey' && survey ? 'visible' : 'hidden'
  document.querySelectorAll('.seg button').forEach((b) => {
    b.setAttribute('aria-pressed', b.dataset.mode === mode)
    b.disabled = b.dataset.mode === 'survey' ? !survey : !place
  })
  $('.dock').hidden = $('#mix').parentElement.hidden = !survey && !place
  $('#leave').hidden = !survey && !place && spots.length < 2
  $('#photo').hidden = $('#leave').hidden
  dirty = true
}
document.querySelectorAll('.seg button').forEach((b) => (b.onclick = () => show(b.dataset.mode)))
function shine() {
  const h = +$('#hour').value, o = data.scene?.center || { lat: 48.86, lon: 2.341 }
  $('#clock').textContent = `${String(Math.floor(h) % 24).padStart(2, '0')}:${String(Math.round((h % 1) * 60)).padStart(2, '0')}`
  const d = new Date(), s = sun(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()) + (h - o.lon / 15) * 36e5, o.lat, o.lon)
  const up = T.MathUtils.smoothstep(s.elevation, -1, 8), size = data.scene ? Math.max(...data.scene.size_m) * 0.72 : 200
  light.position.copy(aim(s.azimuth, Math.max(1, s.elevation)).multiplyScalar(600))
  light.intensity = 2.3 * up
  fill.intensity = 0.75 + 0.95 * T.MathUtils.smoothstep(s.elevation, -8, 10)
  Object.assign(light.shadow.camera, { left: -size, right: size, top: size, bottom: -size, near: 50, far: 1200 })
  light.shadow.camera.updateProjectionMatrix()
  renderer.shadowMap.needsUpdate = true
  dirty = true
}
renderer.shadowMap.autoUpdate = false
$('#hour').oninput = shine

// ---------------------------------------------------------------- the list
const lines = (pairs) => el('dl', { className: 'facts' }, pairs.filter((p) => p && p[1] != null && p[1] !== '').map(([k, v]) => el('div', {}, el('dt', { textContent: k }), el('dd', {}, v))))
const link = (text, u) => (webLink(u) ? el('a', { href: u, textContent: text, rel: 'noreferrer', target: '_blank' }) : text)
const known = (how) => el('p', { className: 'how' }, el('i', { className: `key ${how}` }), how ? how[0].toUpperCase() + how.slice(1) : 'Not recorded')
const origin = (p) => (!p ? [] : [['Source', link(p.source + (p.source_id ? ` ${p.source_id}` : ''), p.url)], ['Licence', link(p.license.id + (p.license.share_alike ? ', share alike' : ''), p.license.url)], ['Credit', p.license.attribution], ['Recorded', p.captured_at && date(p.captured_at)]])
const back = () => el('button', { className: 'more', textContent: 'Back to the list', onclick: () => { chosen = null; if (place) place.uniforms.uPick.value = -1; dirty = true; list() } })
function pane(...kids) { $('#pane').replaceChildren(...kids.flat().filter(Boolean)); $('#pane').scrollTop = 0 }

function showView(v, painted) {
  chosen = v
  const c = v.camera
  pane(
    el('h2', { textContent: painted ? 'This surface was seen from here' : 'Photograph' }),
    !eye || eye.view !== v ? el('button', { className: 'more', textContent: 'Stand here', onclick: () => stand(v) }) : null,
    lines([['Taken', date(v.provenance.captured_at)], ...origin(v.provenance).slice(0, 3),
      ['Position', c.position ? `${c.position.lat.toFixed(6)}, ${c.position.lon.toFixed(6)}` : 'unknown'], ['Position error', c.position_error_m != null ? `${c.position_error_m} m` : 'not stated'],
      ['Heading', c.heading != null ? `${Math.round(c.heading)}°` : 'unknown'], ['Size', v.width ? `${v.width} × ${v.height}` : null], ['File', v.path], ['Id', v.id]]),
    back(),
  )
  open(!small || painted)
}
function showBuilding(b) {
  chosen = b
  const h = b.height
  pane(
    el('h2', { textContent: b.name || 'Building' }),
    h ? [el('p', { className: 'big' }, `${h.value.toFixed(1)} m `, el('small', { textContent: h.error != null ? `± ${h.error.toFixed(1)}` : 'error not stated' })), known(h.evidence), el('p', { textContent: h.method || h.what })] : [known(null), el('p', { textContent: 'No source gives a height.' })],
    h ? lines(origin(h.provenance)) : null,
    b.height_claims?.length > 1 ? [el('h3', { textContent: 'What each source says' }), lines(b.height_claims.map((q) => [`${q.value.toFixed(1)} m`, `${q.evidence}, ${q.method || q.provenance.source}`]))] : null,
    el('h3', { textContent: 'Outline' }), lines([...origin(b.provenance), ['Floors', b.floors && `${b.floors.value} (${b.floors.evidence})`], ['Use', b.use], ['Id', b.id]]),
    back(),
  )
  open(true)
}
const NAMES = { views: 'Photographs', buildings: 'Buildings', measurements: 'Measured', gaps: 'Missing' }
const many = {}
let TABS = NAMES
function list() {
  if (chosen) return
  const n = { views: data.views.size, buildings: survey?.picks.length || 0, measurements: data.measurements.size, gaps: data.gaps.length }
  TABS = Object.fromEntries(Object.entries(NAMES).filter(([k]) => k === 'views' || n[k])) // only what leads somewhere
  if (!(tab in TABS)) tab = 'views'
  $('#tabs').replaceChildren(...Object.entries(TABS).map(([k, name]) => el('button', { role: 'tab', ariaSelected: String(k === tab), tabIndex: k === tab ? 0 : -1, textContent: name, onclick: () => { chosen = null; tab = k; list() }, onkeydown: (e) => {
    const i = Object.keys(TABS), d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
    if (d) { chosen = null; tab = i[(i.indexOf(k) + d + i.length) % i.length]; list(); $('#tabs [aria-selected=true]').focus() }
  } })))
  const rows = (items, make) => { const max = many[tab] || 40; return [el('ul', {}, items.slice(0, max).map((i) => el('li', {}, make(i)))), items.length > max ? el('button', { className: 'more', textContent: `Show more of ${items.length.toLocaleString('en')}`, onclick: () => { many[tab] = max + 200; list() } }) : null] }
  const line = (a, b, onclick) => el('button', { onclick }, el('b', { textContent: a }), el('span', { textContent: b }))
  if (tab === 'views') {
    const v = [...data.views.values()].sort((a, b) => (b.provenance.captured_at || '').localeCompare(a.provenance.captured_at || ''))
    pane(el('h2', { textContent: `${n.views.toLocaleString('en')} photographs` }), n.views ? null : el('p', { textContent: 'None in this workspace yet.' }), rows(v, (i) => line(date(i.provenance.captured_at), `${i.provenance.source}, ${i.provenance.license.id}`, () => stand(i))))
  } else if (tab === 'buildings') {
    const b = (survey?.picks || []).map((p) => p.userData.building).filter((b, i, a) => a.indexOf(b) === i), count = {}
    b.forEach((x) => (count[x.height?.evidence || 'gap'] = (count[x.height?.evidence || 'gap'] || 0) + 1))
    pane(el('h2', { textContent: `${b.length} buildings` }), el('p', { textContent: b.length ? 'How their heights are known:' : 'This workspace holds no survey.' }),
      el('dl', { className: 'facts' }, ['observed', 'measured', 'derived', 'assumed', 'gap'].filter((k) => count[k]).map((k) => el('div', {}, el('dt', {}, el('i', { className: `key ${k}` })), el('dd', { textContent: `${count[k]} ${k === 'gap' ? 'without any height' : k}` })))),
      rows(b.sort((p, q) => (q.height?.value || 0) - (p.height?.value || 0)), (i) => line(i.name || 'Building', i.height ? `${i.height.value.toFixed(1)} m, ${i.height.evidence}` : 'no height', () => showBuilding(i))))
  } else if (tab === 'measurements') {
    pane(el('h2', { textContent: `${n.measurements} measurements` }), el('ul', {}, [...data.measurements.values()].map((m) => el('li', {}, el('p', { className: 'big' }, `${m.value} ${m.unit} `, el('small', { textContent: m.error != null ? `± ${m.error}` : '' })), el('p', { textContent: m.what }), known(m.evidence), lines(origin(m.provenance)), el('br')))))
  } else pane(el('h2', { textContent: n.gaps ? `${n.gaps} known gaps` : 'No gaps recorded' }), el('p', { textContent: 'Looked for and not found.' }), el('ul', {}, data.gaps.map((g) => el('li', {}, el('h3', { textContent: g.what }), el('p', { textContent: g.why }), g.tried?.length ? el('p', { textContent: `Tried: ${g.tried.join(', ')}` }) : null, el('br')))))
}
function open(on) {
  $('#side').classList.toggle('shut', !on)
  document.body.classList.toggle('wide-open', on)
  $('#fold').textContent = on ? 'Hide list' : 'Show list'
  $('#fold').setAttribute('aria-expanded', on)
  resize()
}
$('#fold').onclick = () => open($('#side').classList.contains('shut'))

// ---------------------------------------------------------------- reading the workspace
async function records(kind) {
  const r = await fetch(`${at}records/${kind}.jsonl`, { cache: 'no-cache' })
  if (!r.ok) return []
  const out = []
  for (const l of (await r.text()).split('\n')) if (l.trim()) try { out.push(JSON.parse(l)) } catch { /* a line still being written */ }
  return out
}
async function take(kinds) {
  let fresh = 0
  for (const kind of kinds) {
    const all = await records(kind)
    if (all.some((r) => r.what && r.why && !('value' in r))) data.gaps = data.gaps.filter((g) => g.kind !== kind)
    for (const r of all) {
      if (r.camera && r.provenance) { if (!data.views.has(r.id)) fresh++; data.views.set(r.id, r) }
      else if ('value' in r && r.evidence) data.measurements.set(r.id, r)
      else if (r.what && r.why) data.gaps.push({ ...r, kind })
    }
  }
  return fresh
}
async function takeSurvey() {
  const f = data.index.files.filter((f) => /^files\/ground\/[^/]+\/scene\.json$/.test(f.path)).sort((a, b) => (b.changed || 0) - (a.changed || 0))[0]
  const stamp = f && `${f.path}:${f.size}:${f.changed}`
  if (!f || stamp === data.stamp) return false
  data.stamp = stamp
  const scene = await json(f.path)
  let grid = null
  if (scene.terrain) try { grid = readGrid(await (await fetch(inside(scene.terrain.path))).arrayBuffer()) } catch (e) { console.warn('terrain:', e.message) }
  if (survey) world.remove(survey.group)
  data.scene = scene
  data.gaps = [...data.gaps.filter((g) => g.kind !== 'survey'), ...scene.gaps.map((g) => ({ ...g, kind: 'survey' }))]
  survey = buildSurvey(scene, grid)
  world.add(survey.group)
  frame = makeFrame(scene.frame.origin)
  return true
}
async function takePlace() {
  if (place || !data.index.files.some((f) => f.path === 'files/site/place/place.json')) return
  place = await loadPlace(`${at}files/site/place/`, { small })
  const [lat, lon, alt] = place.meta.origin
  if (!frame) frame = makeFrame({ lat, lon, alt: alt || 0 })
  place.group.position.set(...frame({ lat, lon, alt: alt || 0 }))
  place.uniforms.uSeen.value = 999
  world.add(place.group)
}

function home() {
  const s = data.scene ? Math.max(...data.scene.size_m) : 220
  Object.assign(orbit, place ? { yaw: 222, pitch: 30, far: 185 } : { yaw: 205, pitch: 40, far: s * 0.95 })
  orbit.target.set(...(place ? [0, 0, 8] : [0, 0, 0]))
}
function resize() {
  const side = !small && !$('#side').classList.contains('shut') ? 372 : 0, sheet = small && !$('#side').classList.contains('shut') ? innerHeight * 0.54 : 0
  renderer.setSize(innerWidth, innerHeight, false)
  camera.aspect = innerWidth / innerHeight
  camera.setViewOffset(innerWidth, innerHeight, side / 2, sheet / 2, innerWidth, innerHeight)
  dirty = true
}
addEventListener('resize', resize)

let last = 0
function draw(ms) {
  requestAnimationFrame(draw)
  const dt = Math.min(0.05, (ms - last) / 1000)
  last = ms
  if (!dirty && !fly) return
  dirty = false
  const to = pose()
  if (fly) {
    fly.t = Math.min(1, fly.t + dt / 0.9)
    const k = fly.t * fly.t * (3 - 2 * fly.t)
    to.p.lerpVectors(fly.from.p, to.p, k)
    to.d.lerpVectors(fly.from.d, to.d, k).normalize()
    to.fov = T.MathUtils.lerp(fly.from.fov, to.fov, k)
    if (eye) eye.mesh.material.uniforms.mixing.value = +$('#mix').value * T.MathUtils.smoothstep(fly.t, 0.55, 1)
    if (fly.t === 1) fly = null
  }
  camera.fov = innerWidth < innerHeight && !eye ? to.fov * 1.35 : to.fov
  camera.position.copy(to.p)
  camera.lookAt(to.p.clone().add(to.d))
  camera.updateProjectionMatrix()
  if (place) place.uniforms.uSize.value = (innerHeight * renderer.getPixelRatio()) / 2 / Math.tan((camera.fov * Math.PI) / 360)
  renderer.render(world, camera)
}

/** Without a survey there is nothing to look at from above: start in the newest photograph, and follow the agent. */
const newest = () => [...data.views.values()].findLast((v) => v.path && v.camera?.position)
function follow() {
  const v = newest()
  if (!spots.some((s) => s.views.includes(v))) { // it is in another town: the ground moves there
    frame = makeFrame({ ...v.camera.position, alt: v.camera.position.alt ?? 0 })
    placeViews()
  }
  stand(v)
}

async function watch() {
  const before = data.index.records, following = !survey && !place && (!eye || eye.view === newest())
  try { data.index = await json('index.json') } catch { return }
  const kinds = Object.keys(data.index.records).filter((k) => data.index.records[k] !== before[k])
  const old = new Set(data.views.keys()), fresh = kinds.length ? await take(kinds) : 0, built = await takeSurvey()
  if (!fresh && !built && !kinds.length) return
  if (!frame && data.views.size) frameFromViews()
  if (frame) placeViews()
  if (built) { shine(); show(mode); home() }
  else if (following && fresh && newest()) { show(mode); follow() }
  if (fresh) {
    spots.forEach((s) => (s.fresh = s.views.some((v) => !old.has(v.id))))
    paintPins()
  }
  $('#live').textContent = built ? 'New survey' : fresh ? `${fresh} new photograph${fresh > 1 ? 's' : ''}` : 'New records'
  $('#live').classList.add('on')
  clearTimeout(watch.t)
  watch.t = setTimeout(() => $('#live').classList.remove('on'), 6000)
  $('#wait').textContent = ''
  list()
}
const frameFromViews = () => { const p = [...data.views.values()].find((v) => v.camera.position)?.camera.position; if (p) frame = makeFrame({ ...p, alt: p.alt ?? 0 }) }

async function start() {
  const pick = $('#place'), options = {}
  for (const k in DEMOS) try { if ((await fetch(`${k}index.json`, { method: 'HEAD' })).ok) options[k] = DEMOS[k] } catch { /* the installed program comes without them */ }
  if (['localhost', '127.0.0.1'].includes(location.hostname)) try { const r = await fetch(`${LOCAL}index.json`); if (r.ok) options[LOCAL] = `This computer: ${(await r.json()).name}` } catch { /* the site is served without a workspace */ }
  if (!(at in options)) options[at] = at
  for (const [k, v] of Object.entries(options)) pick.append(el('option', { value: k, textContent: v, selected: k === at }))
  pick.onchange = () => (location.search = `?at=${pick.value}`)
  open(!small)
  data.index = await json('index.json')
  await take(Object.keys(data.index.records))
  await takeSurvey()
  shine()
  if (frame) placeViews()
  home()
  show('survey')
  list()
  requestAnimationFrame(draw)
  await takePlace()
  if (!frame) frameFromViews()
  if (frame && !survey) placeViews()
  if (place) { home(); show('photo') } else show('survey')
  const empty = !data.views.size && !survey && !place
  $('#wait').textContent = empty ? 'This workspace is empty. It fills as your agent works, and this page follows.' : ''
  if (!survey && !place && newest()) follow()
  if (at.startsWith(LOCAL)) setInterval(() => { if (!document.hidden && !watch.busy) { watch.busy = true; watch().finally(() => (watch.busy = false)) } }, 2000)
  if (place) await place.points
  dirty = true
  window.explorer = { ready: true, data, stand, show, spots: () => spots, showBuilding, survey: () => survey }
}
start().catch((e) => { console.error(e); $('#wait').textContent = 'This workspace could not be opened. Is its folder being served?' })
