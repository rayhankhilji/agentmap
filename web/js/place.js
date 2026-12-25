// Draws a place bundle: every surface known from survey data in black, and photographs only where a camera saw them.
// Axes: x = east, y = north, z = up, metres, from the origin in place.json.
import * as T from '../vendor/three.module.min.js'

T.ColorManagement.enabled = false // photographs are shown as they are, so no conversion anywhere

const get = async (url, as) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r[as]()
}

const head = /* glsl */ `
uniform float uSeen, uMode, uSpread, uFocus, uWave, uTurn, uDistance; uniform sampler2D uEyes, uPano; uniform samplerCube uDepth;
uniform vec3 uEye; uniform int uPick;
vec3 hue(float w){ float h = fract(w * .61803); return .62 + .3 * cos(6.2832 * (h + vec3(0., .33, .67))); }
// A pixel shows its colour once the photo it came from has arrived, spreading out from where that photo was taken.
float arrived(int w, vec3 p){
  if (w > 254 || float(w) >= uSeen) return 0.;
  vec3 e = texelFetch(uEyes, ivec2(w, 0), 0).xyz;
  return smoothstep(0., 1.5, (uSeen - float(w)) * uSpread - distance(p, e));
}
vec3 card(vec3 n){ return vec3(.030, .032, .036) + vec3(.052, .054, .058) * max(0., dot(n, normalize(vec3(-.45, -.6, .66)))); }
// One photograph thrown back onto the street from where it was taken. It colours only what it could see.
vec3 thrown(vec3 base, vec3 p){
  vec3 d = p - uEye; float r = length(d); d /= r;
  float seen = texture(uDepth, d).r;
  float a = smoothstep(.02, 0., r - seen - .22 - .008 * r) * step(-.45, d.z) * smoothstep(0., 2., uWave - r);
  vec2 uv = vec2(fract((atan(d.x, d.y) - uTurn) / 6.283185 + .5), acos(clamp(d.z, -1., 1.)) / 3.141593);
  vec3 c = textureLod(uPano, uv, 0.).rgb;
  bool sky = d.z > .12 && (min(c.r, min(c.g, c.b)) > .86 || (c.b - c.r > .06 && c.b > .55));
  return mix(base, c, sky ? 0. : a);
}
vec3 paint(vec3 photo, int w, vec3 p, vec3 n){
  if (uDistance > .5) return vec3(distance(p, uEye));
  float a = arrived(w, p);
  vec3 c = uMode > .5 ? mix(vec3(dot(photo, vec3(.3, .6, .1))), hue(float(w)), .55) : photo;
  if (uPick >= 0) c = w == uPick ? photo : c * .22;
  c = mix(card(n), c, a);
  return uFocus > 0. ? mix(c, thrown(card(n), p), uFocus) : c;
}`

const surfaceVert = `varying vec3 vP, vN; varying vec2 vUv; void main(){ vP = position; vN = normal; vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`
const surfaceFrag = head + `
varying vec3 vP, vN; varying vec2 vUv; uniform sampler2D uPhoto, uWho;
void main(){
  bool inside = all(greaterThanEqual(vUv, vec2(0.))) && all(lessThanEqual(vUv, vec2(1.)));
  int w = inside ? int(texture2D(uWho, vUv).r * 255. + .5) : 255;
  if (w == 254) discard; // sky in the photograph: there is no wall here
  vec3 n = normalize(vN) * (gl_FrontFacing ? 1. : -1.);
  gl_FragColor = vec4(paint(texture2D(uPhoto, vUv).rgb, w, vP, n), 1.);
}`

export async function loadPlace(base, { small = false } = {}) {
  const s = small ? '-s' : ''
  const tex = async (f, data) => {
    const img = await createImageBitmap(await get(base + f, 'blob'), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
    const t = new T.Texture(img)
    t.flipY = false
    t.minFilter = data ? T.NearestFilter : T.LinearMipmapLinearFilter
    t.magFilter = data ? T.NearestFilter : T.LinearFilter
    t.generateMipmaps = !data
    t.anisotropy = data ? 1 : 8
    t.needsUpdate = true
    return t
  }
  const [meta, wallPhoto, wallWho, groundPhoto, groundWho, gz, rv, ri] = await Promise.all([
    get(base + 'place.json', 'json'),
    tex(`walls${s}.webp`), tex('walls-who.png', true), tex(`ground${s}.webp`), tex('ground-who.png', true),
    get(base + 'ground-z.bin', 'arrayBuffer'), get(base + 'roof-v.bin', 'arrayBuffer'), get(base + 'roof-i.bin', 'arrayBuffer'),
  ])
  const eyes = new Float32Array(256 * 4)
  meta.views.forEach((v, i) => eyes.set([...v.p, 1], i * 4))
  const uEyes = new T.DataTexture(eyes, 256, 1, T.RGBAFormat, T.FloatType)
  uEyes.needsUpdate = true
  const uniforms = {
    uSeen: { value: 0 }, uMode: { value: 0 }, uSpread: { value: 60 }, uEyes: { value: uEyes }, uPick: { value: -1 },
    uSize: { value: 1 }, uFocus: { value: 0 }, uWave: { value: 999 }, uTurn: { value: 0 }, uDistance: { value: 0 },
    uEye: { value: new T.Vector3() }, uPano: { value: null }, uDepth: { value: null },
  }
  const surface = (photo, who) => new T.ShaderMaterial({
    uniforms: { ...uniforms, uPhoto: { value: photo }, uWho: { value: who } },
    vertexShader: surfaceVert, fragmentShader: surfaceFrag, side: T.DoubleSide,
  })
  const group = new T.Group()
  const [rx, rz] = meta.range
  const metres = (u16) => {
    const f = new Float32Array(u16.length)
    for (let i = 0; i < u16.length; i += 3) {
      f[i] = (u16[i] / 65535) * 2 * rx - rx
      f[i + 1] = (u16[i + 1] / 65535) * 2 * rx - rx
      f[i + 2] = (u16[i + 2] / 65535) * rz
    }
    return f
  }

  { // walls
    // The painted part of a wall is a rectangle of the atlas; the rest of the wall is split off so it stays black.
    const P = [], N = [], U = []
    const quad = (w, s0, s1, t0, t1, u) => {
      const at = (s, t) => [w.a[0] + (w.b[0] - w.a[0]) * s, w.a[1] + (w.b[1] - w.a[1]) * s, w.z[1] + (w.z[0] - w.z[1]) * t]
      const L = Math.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]), nn = [(w.b[1] - w.a[1]) / L, -(w.b[0] - w.a[0]) / L, 0]
      const c = [at(s0, t0), at(s0, t1), at(s1, t1), at(s1, t0)]
      const q = u ? [[u[0], u[1]], [u[0], u[3]], [u[2], u[3]], [u[2], u[1]]] : [[-1, -1], [-1, -1], [-1, -1], [-1, -1]]
      for (const k of [0, 1, 2, 0, 2, 3]) { P.push(...c[k]); N.push(...nn); U.push(...q[k]) }
    }
    for (const w of meta.walls) {
      if (!w.uv) { quad(w, 0, 1, 0, 1); continue }
      const [a, b, c, d] = w.s
      quad(w, a, b, c, d, w.uv)
      if (a > 0) quad(w, 0, a, 0, 1)
      if (b < 1) quad(w, b, 1, 0, 1)
      if (c > 0) quad(w, a, b, 0, c)
      if (d < 1) quad(w, a, b, d, 1)
    }
    const g = new T.BufferGeometry()
    g.setAttribute('position', new T.Float32BufferAttribute(P, 3))
    g.setAttribute('normal', new T.Float32BufferAttribute(N, 3))
    g.setAttribute('uv', new T.Float32BufferAttribute(U, 2))
    const m = new T.Mesh(g, surface(wallPhoto, wallWho))
    m.name = 'walls'
    group.add(m)
  }
  { // ground
    const [x0, x1, y0, y1] = meta.ground, nx = x1 - x0 + 1, ny = y1 - y0 + 1, z = new Uint16Array(gz)
    const pos = new Float32Array(nx * ny * 3), uv = new Float32Array(nx * ny * 2), idx = []
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const k = j * nx + i
      pos.set([x0 + i, y0 + j, (z[k] / 65535) * rz], k * 3)
      uv.set([i / (nx - 1), 1 - j / (ny - 1)], k * 2)
      if (i < nx - 1 && j < ny - 1) idx.push(k, k + 1, k + nx + 1, k, k + nx + 1, k + nx)
    }
    const g = new T.BufferGeometry()
    g.setAttribute('position', new T.BufferAttribute(pos, 3))
    g.setAttribute('uv', new T.BufferAttribute(uv, 2))
    g.setIndex(idx)
    g.computeVertexNormals()
    const m = new T.Mesh(g, surface(groundPhoto, groundWho))
    m.name = 'ground'
    group.add(m)
  }
  { // roofs and everything else the laser hit, always black: photographs of them arrive as points
    const g = new T.BufferGeometry()
    g.setAttribute('position', new T.BufferAttribute(metres(new Uint16Array(rv)), 3))
    g.setIndex(new T.BufferAttribute(new Uint32Array(ri), 1))
    g.computeVertexNormals()
    const m = new T.Mesh(g, new T.ShaderMaterial({
      uniforms, side: T.DoubleSide, vertexShader: surfaceVert, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4,
      fragmentShader: head + `varying vec3 vP, vN; void main(){ gl_FragColor = vec4(paint(vec3(0.), 255, vP, normalize(vN) * (gl_FrontFacing ? 1. : -1.)), 1.); }`,
    }))
    m.name = 'roof'
    group.add(m)
  }

  // Points come last and can be cut short: they are stored in random order, so any prefix is an even sample.
  const points = (async () => {
    const limit = small ? 200000 : 550000
    const r = await fetch(base + 'points.bin', small ? { headers: { Range: `bytes=0-${limit * 10 - 1}` } } : {})
    const buf = await r.arrayBuffer(), n = Math.min(limit, Math.floor(buf.byteLength / 10)), v = new DataView(buf)
    const p = new Uint16Array(n * 3), c = new Uint8Array(n * 4)
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) p[i * 3 + k] = v.getUint16(i * 10 + k * 2, true)
      for (let k = 0; k < 4; k++) c[i * 4 + k] = v.getUint8(i * 10 + 6 + k)
    }
    const g = new T.BufferGeometry()
    g.setAttribute('position', new T.BufferAttribute(p, 3, true))
    g.setAttribute('aC', new T.BufferAttribute(c, 4))
    g.boundingSphere = new T.Sphere(new T.Vector3(0, 0, 40), 200)
    const m = new T.Points(g, new T.ShaderMaterial({
      uniforms,
      vertexShader: head + `attribute vec4 aC; uniform float uSize; flat varying vec3 vP; flat varying vec4 vC;
        void main(){
          vec3 p = position * vec3(${2 * rx}., ${2 * rx}., ${rz}.) - vec3(${rx}., ${rx}., 0.);
          int w = int(aC.a + .5);
          vC = aC; vP = p;
          vec4 q = modelViewMatrix * vec4(p, 1.);
          gl_Position = projectionMatrix * q;
          gl_PointSize = clamp(uSize * ${small ? '.36' : '.27'} / -q.z, 1., 40.);
        }`,
      fragmentShader: head + `flat varying vec3 vP; flat varying vec4 vC;
        void main(){
          vec2 d = gl_PointCoord - .5; if (dot(d, d) > .25) discard;
          gl_FragColor = vec4(paint(vC.rgb / 255., int(vC.a + .5), vP, vec3(0., 0., 1.)), 1.);
        }`,
    }))
    m.name = 'points'
    m.frustumCulled = false
    group.add(m)
    return m
  })()

  // For "which photograph did this come from": the source maps, read back on the computer's side.
  const maps = Object.fromEntries([['walls', wallWho], ['ground', groundWho]].map(([k, t]) => {
    const c = document.createElement('canvas')
    c.width = t.image.width
    c.height = t.image.height
    const g = c.getContext('2d', { willReadFrequently: true })
    return [k, () => { if (!g.done) { g.drawImage(t.image, 0, 0); g.done = true } return g }]
  }))
  /** Index of the photograph behind a raycast hit on a wall or the ground, or null where nobody looked. */
  function sourceAt({ object, uv }) {
    if (!maps[object.name] || uv.x < 0) return null
    const g = maps[object.name](), w = g.getImageData(uv.x * g.canvas.width, uv.y * g.canvas.height, 1, 1).data[0]
    return w < 254 ? w : null
  }
  const root = new T.Scene()
  root.add(group)
  let cube
  /** Measure, from `eye`, how far every surface is, so that a photograph taken there can be thrown back. */
  function focus(renderer, { eye, heading, picture }) {
    cube ??= new T.WebGLCubeRenderTarget(small ? 512 : 1024, { type: T.HalfFloatType, minFilter: T.NearestFilter, magFilter: T.NearestFilter })
    const f = uniforms.uFocus.value, size = uniforms.uSize.value, camera = new T.CubeCamera(.4, 400, cube)
    uniforms.uDepth.value = null
    uniforms.uEye.value.set(...eye)
    uniforms.uTurn.value = (heading * Math.PI) / 180
    uniforms.uDistance.value = 1
    uniforms.uFocus.value = 0
    uniforms.uSize.value = cube.width / 2
    camera.position.set(...eye)
    camera.update(renderer, root)
    uniforms.uDistance.value = 0
    uniforms.uFocus.value = f
    uniforms.uSize.value = size
    uniforms.uDepth.value = cube.texture
    uniforms.uPano.value?.dispose()
    const t = new T.Texture(picture)
    t.flipY = false
    t.generateMipmaps = false
    t.minFilter = t.magFilter = T.LinearFilter
    t.wrapS = T.RepeatWrapping
    t.needsUpdate = true
    uniforms.uPano.value = t
  }
  return { root, group, meta, uniforms, points, focus, sourceAt }
}

export { T }

export function makeRenderer(canvas, { small = false } = {}) {
  const r = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' })
  r.outputColorSpace = T.LinearSRGBColorSpace
  r.setClearColor(0, 0)
  r.setPixelRatio(Math.min(devicePixelRatio, small ? 1.75 : 2))
  return r
}
