// Draws a survey (files/ground/<id>/scene.json). How a thing is known decides how it looks:
// observed and measured are solid, derived is hatched, assumed is a dotted outline, unknown height is a black footprint.
import * as T from '../vendor/three.module.min.js'

const INK = 0x101214, MARK = 0xd8330a

export function readGrid(buffer) {
  const v = new DataView(buffer), long = v.getUint8(6) > 1
  const n = long ? v.getUint32(8, true) : v.getUint16(8, true), at = (long ? 12 : 10) + n
  const head = new TextDecoder().decode(new Uint8Array(buffer, long ? 12 : 10, n))
  if (!/'<f4'/.test(head) || /'fortran_order': True/.test(head)) throw new Error('terrain is not a float32 grid')
  return new Float32Array(buffer.slice(at))
}

function hatch() {
  const c = document.createElement('canvas')
  c.width = c.height = 64
  const g = c.getContext('2d')
  g.fillStyle = '#e9eded'
  g.fillRect(0, 0, 64, 64)
  g.strokeStyle = '#101214'
  g.lineWidth = 7
  for (const o of [-64, 0, 64]) { g.beginPath(); g.moveTo(o - 8, 72); g.lineTo(o + 72, -8); g.stroke() }
  const t = new T.CanvasTexture(c)
  t.wrapS = t.wrapT = T.RepeatWrapping
  t.anisotropy = 8
  t.generateMipmaps = true
  return t
}

export function buildSurvey(scene, grid) {
  const group = new T.Group(), t = scene.terrain
  const ground = (x, y) => {
    if (!grid) return 0
    const [rows, cols] = t.shape
    const c = Math.min(cols - 1.001, Math.max(0, (x - t.x0) / t.step)), r = Math.min(rows - 1.001, Math.max(0, (y - t.y0) / t.step))
    const c0 = Math.floor(c), r0 = Math.floor(r), f = c - c0, g = r - r0, q = (a, b) => grid[a * cols + b] || 0
    return (q(r0, c0) * (1 - f) + q(r0, c0 + 1) * f) * (1 - g) + (q(r0 + 1, c0) * (1 - f) + q(r0 + 1, c0 + 1) * f) * g
  }
  const half = scene.size_m.map((s) => s / 2)

  { // ground: the plan drawn once and laid over the terrain
    const px = Math.min(2048, Math.round(Math.max(...scene.size_m) * 6)), c = document.createElement('canvas'), k = px / Math.max(...scene.size_m)
    c.width = Math.round(scene.size_m[0] * k)
    c.height = Math.round(scene.size_m[1] * k)
    const g = c.getContext('2d'), X = (x) => (x + half[0]) * k, Y = (y) => (half[1] - y) * k
    g.fillStyle = '#c3ccd0'
    g.fillRect(0, 0, c.width, c.height)
    const area = (p) => {
      g.beginPath()
      for (const ring of [p.outer, ...(p.holes || [])]) { ring.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.closePath() }
      g.fill('evenodd')
    }
    const tone = (kind) => /^water/.test(kind) ? '#8fa9b5' : /grass|garden|park$|meadow|scrub|wood|flower/.test(kind) ? '#a9b8a2' : /carriageway|parking/.test(kind) ? '#aab4b9' : /pedestrian|sidewalk|plaza/.test(kind) ? '#cfd6d9' : null
    for (const a of scene.areas) { const f = tone(a.kind); if (f) { g.fillStyle = f; a.polygons.forEach(area) } }
    g.lineCap = g.lineJoin = 'round'
    const path = (l) => { g.beginPath(); l.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.stroke() }
    const foot = /foot|path|steps|cycle|corridor|pedestrian/
    if (!scene.areas.some((a) => a.kind === 'carriageway')) for (const r of scene.roads) {
      if (foot.test(r.kind) || r.level < 0) continue
      g.strokeStyle = '#aab4b9'
      g.lineWidth = (r.width?.value || 4) * k
      path(r.line)
    }
    g.strokeStyle = '#7d898f'
    g.lineWidth = 0.18 * k
    for (const l of scene.lines) if (l.kind === 'kerb') path(l.line)
    const nx = Math.min(160, Math.ceil(scene.size_m[0] / 3)), ny = Math.min(160, Math.ceil(scene.size_m[1] / 3))
    const geo = new T.PlaneGeometry(...scene.size_m, nx, ny), p = geo.attributes.position
    for (let i = 0; i < p.count; i++) p.setZ(i, ground(p.getX(i), p.getY(i)))
    geo.computeVertexNormals()
    const tex = new T.CanvasTexture(c)
    tex.anisotropy = 8
    const m = new T.Mesh(geo, new T.MeshLambertMaterial({ map: tex }))
    m.receiveShadow = true
    m.name = 'ground'
    group.add(m)
  }

  const white = new T.MeshLambertMaterial({ color: 0xf4f7f7 }), hatched = new T.MeshLambertMaterial({ map: hatch() })
  const ghost = new T.MeshBasicMaterial({ color: 0xf7f9f9, transparent: true, opacity: 0.16, depthWrite: false })
  const black = new T.MeshBasicMaterial({ color: INK })
  const solidEdge = new T.LineBasicMaterial({ color: INK }), top = new T.LineBasicMaterial({ color: MARK })
  const dots = new T.LineDashedMaterial({ color: INK, dashSize: 0.5, gapSize: 0.9 })
  const picks = []
  for (const b of scene.buildings) {
    if (b.has_parts || !b.polygons.length) continue
    const known = b.height?.value, how = b.height?.evidence, h = known ?? 0.3
    for (const poly of b.polygons) {
      const cx = poly.outer.reduce((s, p) => s + p[0], 0) / poly.outer.length, cy = poly.outer.reduce((s, p) => s + p[1], 0) / poly.outer.length
      if (Math.abs(cx) > half[0] + 20 || Math.abs(cy) > half[1] + 20) continue
      const z = b.ground_z ?? ground(cx, cy), sh = new T.Shape(poly.outer.map(([x, y]) => new T.Vector2(x, y)))
      for (const hole of poly.holes || []) sh.holes.push(new T.Path(hole.map(([x, y]) => new T.Vector2(x, y))))
      const geo = new T.ExtrudeGeometry(sh, { depth: Math.max(0.2, h - (b.base || 0)), bevelEnabled: false })
      geo.translate(0, 0, z + (b.base || 0))
      { // hatch lines at one real spacing everywhere
        const p = geo.attributes.position, n = geo.attributes.normal, uv = geo.attributes.uv
        for (let i = 0; i < p.count; i++) {
          const flat = Math.abs(n.getZ(i)) > 0.5
          uv.setXY(i, (flat ? p.getX(i) : p.getX(i) * -n.getY(i) + p.getY(i) * n.getX(i)) / 2.4, (flat ? p.getY(i) : p.getZ(i)) / 2.4)
        }
      }
      const m = new T.Mesh(geo, known == null ? black : how === 'assumed' ? ghost : how === 'derived' ? hatched : white)
      m.castShadow = m.receiveShadow = how !== 'assumed'
      m.userData = { building: b }
      group.add(m)
      picks.push(m)
      const e = new T.LineSegments(new T.EdgesGeometry(geo, 25), how === 'assumed' ? dots : solidEdge)
      if (how === 'assumed') e.computeLineDistances()
      m.add(e)
      if (how === 'measured') {
        const r = new T.LineLoop(new T.BufferGeometry().setFromPoints(poly.outer.map(([x, y]) => new T.Vector3(x, y, z + h + 0.05))), top)
        m.add(r)
      }
    }
  }
  if (scene.trees.length) {
    const n = scene.trees.length, crown = new T.InstancedMesh(new T.IcosahedronGeometry(1, 1), new T.MeshLambertMaterial({ color: 0x7f9478, flatShading: true }), n)
    const trunk = new T.InstancedMesh(new T.CylinderGeometry(0.16, 0.2, 1, 6).rotateX(Math.PI / 2).translate(0, 0, 0.5), new T.MeshLambertMaterial({ color: 0x4b4f4c }), n), m = new T.Matrix4()
    scene.trees.forEach((q, i) => {
      const h = q.height?.value ?? 7, r = Math.max(0.6, (q.crown_diameter?.value ?? h * 0.5) / 2), v = Math.min(h * 0.38, r * 1.4), z = ground(...q.position)
      crown.setMatrixAt(i, m.makeScale(r, r, v).setPosition(q.position[0], q.position[1], z + h - v))
      trunk.setMatrixAt(i, m.makeScale(1, 1, h - v).setPosition(q.position[0], q.position[1], z))
    })
    crown.castShadow = true
    crown.name = trunk.name = 'trees'
    group.add(crown, trunk)
  }
  return { group, ground, picks }
}
