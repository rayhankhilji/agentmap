// The front page street. Scrolling moves one camera through five states of the same real place.
const $ = (s) => document.querySelector(s)
$('#sheet').innerHTML = Array.from({ length: 48 }, (_, i) => `<i style="--c:${i % 12};--r:${Math.floor(i / 12)}"></i>`).join('')

const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
const small = matchMedia('(max-width: 820px)').matches
const canvas = $('#street'), stage = $('.stage'), steps = [...document.querySelectorAll('.step')]
// Where the one photograph was taken (Panoramax 199ea2dd-4f5c-4e14-a792-0efe4af7b6be).
const ONE = { eye: [-3.74, 3.19, 36.41], heading: 22.34 }

// eye, target, field of view across the shorter side,
// and how far the picture is pushed right and down to leave room for the words
const wide = [
  { eye: [-96, -86, 92], at: [6, 12, 44], fov: 40, right: 0.2, down: 0.17 },
  { eye: [-17, -21, 46], at: [3, 18, 41], fov: 52, right: 0.06, down: 0 },
  { eye: [-52, -46, 66], at: [4, 10, 42], fov: 44, right: 0.06, down: 0.02 },
  { eye: [-84, -16, 60], at: [2, 6, 49], fov: 42, right: 0.06, down: 0 },
  { eye: [-34, -96, 132], at: [6, 2, 36], fov: 44, right: 0.06, down: 0 },
]
const tall = [
  { eye: [-96, -96, 112], at: [-2, 2, 44], fov: 33, right: 0, down: 0.2 },
  { eye: [-15, -18, 45], at: [3, 18, 38], fov: 46, right: 0, down: -0.06 },
  { eye: [-60, -52, 70], at: [0, 6, 40], fov: 36, right: 0, down: -0.08 },
  { eye: [-104, -26, 72], at: [-2, 6, 46], fov: 36, right: 0, down: -0.1 },
  { eye: [-40, -104, 138], at: [0, -4, 36], fov: 36, right: 0, down: -0.1 },
]

async function start() {
  const { loadPlace, makeRenderer, T } = await import('./place.js')
  const place = await loadPlace('demo/paris/files/site/place/', { small })
  const renderer = makeRenderer(canvas, { small }), camera = new T.PerspectiveCamera(40, 1, 0.5, 900)
  camera.up.set(0, 0, 1)
  const u = place.uniforms
  const { lines, tags } = await measures(place, T)
  let W = 0, H = 0, path = wide, dirty = true
  const size = () => {
    W = stage.clientWidth
    H = stage.clientHeight
    path = W < H ? tall : wide
    renderer.setSize(W, H, false)
    dirty = true
  }
  size()
  new ResizeObserver(size).observe(stage)

  const picture = fetch(small ? 'img/one-s.webp' : 'img/one.webp').then((r) => r.blob()).then((b) => createImageBitmap(b))
  await place.points
  place.focus(renderer, { ...ONE, picture: await picture })

  const ease = (t) => t * t * (3 - 2 * t), clamp = (t) => Math.min(1, Math.max(0, t)), mix = (a, b, t) => a + (b - a) * t
  let intro = calm ? 1 : 0, held = false, last = 0, on = true, shown = -1
  /** Position in the story: 0 at the top, 1 when the first note has settled, and so on. */
  const where = () => {
    const mid = innerHeight * 0.75
    let s = 0
    for (let i = 1; i < steps.length; i++) s += clamp((mid - steps[i].getBoundingClientRect().top) / (innerHeight * 0.75))
    return s
  }
  new IntersectionObserver(([e]) => { on = e.isIntersecting; dirty = true }).observe(stage)
  addEventListener('scroll', () => (dirty = true), { passive: true })
  let now = 0
  function frame(ms) {
    requestAnimationFrame(frame)
    const dt = Math.min(0.05, (ms - last) / 1000)
    last = ms
    if (!on || document.hidden) return
    const target = where()
    now = calm ? Math.round(target) : Math.abs(target - now) < 0.0005 ? target : mix(now, target, 1 - Math.exp(-dt * 7))
    if (intro < 1 && !held) intro = Math.min(1, intro + dt / 6.5)
    const key = now + intro * 10
    if (key === shown && !dirty) return
    shown = key
    dirty = false

    const i = Math.min(path.length - 2, Math.floor(now)), t = ease(now - i), a = path[i], b = path[i + 1]
    const v = (k) => mix(a[k], b[k], t)
    camera.position.set(...a.eye.map((x, k) => mix(x, b.eye[k], t)))
    if (now < 1) camera.position.x += (1 - ease(intro)) * -14 * (1 - t)
    const aspect = W / H
    camera.aspect = aspect
    camera.fov = aspect >= 1 ? v('fov') : 2 * Math.atan(Math.tan((v('fov') * Math.PI) / 360) / aspect) * (180 / Math.PI)
    camera.setViewOffset(W, H, -v('right') * W, -v('down') * H, W, H)
    camera.lookAt(...a.at.map((x, k) => mix(x, b.at[k], t)))
    u.uSize.value = (H * renderer.getPixelRatio()) / 2 / Math.tan((camera.fov * Math.PI) / 360)
    // The painted street gives way to black, one photograph opens like a wave, then all of them arrive.
    u.uSeen.value = now < 1 ? 53 * ease(intro) * (now > 0.55 ? 0 : 1) : now < 2 ? 53 * clamp((now - 1.25) / 0.7) : 53
    u.uFocus.value = now < 0.55 ? 0 : now < 1.25 ? 1 : 1 - clamp((now - 1.25) / 0.5)
    u.uWave.value = 90 * clamp((now - 0.6) / 0.4)
    const l = clamp((now - 2.5) / 0.45) * (1 - clamp((now - 3.35) / 0.3))
    lines.visible = l > 0
    lines.children.forEach((m) => m.scale.set(1, 1, Math.max(0.001, l)))
    renderer.render(place.root, camera)
    for (const g of tags) {
      const p = g.p.clone().project(camera)
      g.el.style.opacity = l > 0.9 ? 1 : 0
      const x = Math.max(6, Math.min(W - g.el.offsetWidth - 6, ((p.x + 1) / 2) * W + 14))
      g.el.style.transform = `translate(${x}px, ${((1 - p.y) / 2) * H - 14}px)`
    }
    document.body.classList.add('live')
  }
  requestAnimationFrame(frame)
  window.street = { set: (n, i = 1, hold = false) => { intro = i; held = hold; now = n; dirty = true }, ready: true }
}

async function measures(place, T) {
  const text = await (await fetch('demo/paris/records/measurements.jsonl')).text()
  const lines = new T.Group(), tags = []
  for (const m of text.trim().split('\n').map((l) => JSON.parse(l))) {
    const [a, b] = place.meta.lines[m.id].map((p) => new T.Vector3(...p)), L = a.distanceTo(b)
    const bar = new T.Mesh(new T.BoxGeometry(0.32, 0.32, L).translate(0, 0, L / 2), new T.MeshBasicMaterial({ color: 0xd8330a, depthTest: false }))
    bar.renderOrder = 5
    for (const z of [0, L]) {
      const cap = new T.Mesh(new T.BoxGeometry(2.2, 2.2, 0.32).translate(0, 0, z), bar.material)
      cap.renderOrder = 5
      bar.add(cap)
    }
    bar.position.copy(a)
    bar.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), b.clone().sub(a).normalize())
    lines.add(bar)
    const el = document.createElement('p')
    el.className = 'tag'
    el.innerHTML = `${m.value.toFixed(1)} m <small>± ${m.error.toFixed(1)}</small>`
    stage.append(el)
    tags.push({ el, p: a.clone().lerp(b, 0.62) })
  }
  place.root.add(lines)
  return { lines, tags }
}

// Text first: the street loads once the page is readable, and never if the reader asked to save data.
if (!navigator.connection?.saveData) (window.requestIdleCallback || setTimeout)(() => start().catch((e) => { console.warn('The street could not be drawn:', e); finished() }))
else finished()

/** Without the live street, show the finished picture of it. */
function finished() {
  $('.stage source').srcset = 'img/seen-phone.webp'
  $('.stage img').src = 'img/seen.webp'
}
