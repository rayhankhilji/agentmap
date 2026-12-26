// Pictures of a scene for blind judging: the same viewer, light and views whoever made it.
//
//     npm install three        (in any folder; its path is the second argument)
//     node proof/score/scene_view.js <model.glb> <node_modules/three> <views.json> <out folder>
//
// views: [{"name", "eye": [east, north, up], "look": [east, north, up], "fov"}] for eye level, or with "width", "height", "deep" in metres
// instead of "fov" for a front straight on and to scale: nothing nearer than the eye or further than `deep` is shown.
// Prints what the browser complained about, so that a model that doesn't open is seen.
const fs = require('fs'), http = require('http'), path = require('path');
const { chromium } = require('playwright');
const [model, three, viewsFile, out] = process.argv.slice(2);
const PAGE = `<!DOCTYPE html><meta charset=utf-8><body style="margin:0"><script type=importmap>
{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><script type=module>
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {DRACOLoader} from 'three/addons/loaders/DRACOLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
const r = new T.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
document.body.append(r.domElement);
const s = new T.Scene(); s.background = new T.Color(0xcfd8e0);
s.add(new T.HemisphereLight(0xffffff, 0x888888, 2.2));
const sun = new T.DirectionalLight(0xffffff, 1.4); sun.position.set(-60, 120, 80); s.add(sun);
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setDRACOLoader(new DRACOLoader().setDecoderPath('/three/examples/jsm/libs/draco/'));
const at = p => new T.Vector3(p[0], p[2], -p[1]);
window.view = v => {
  let w = 1600, h = 900, c;
  if (v.fov) c = new T.PerspectiveCamera(v.fov, w / h, 0.1, 3000);
  else {
    const k = Math.min(100, 1600 / v.width, 1600 / v.height); w = Math.round(v.width * k); h = Math.round(v.height * k);
    c = new T.OrthographicCamera(-v.width / 2, v.width / 2, v.height / 2, -v.height / 2, 0, v.deep);
  }
  r.setSize(w, h); c.position.copy(at(v.eye)); c.lookAt(at(v.look)); r.render(s, c);
  return r.domElement.toDataURL('image/png');
};
try { s.add((await loader.loadAsync('/model.glb')).scene); window.ready = 'ok'; } catch (e) { window.ready = 'does not open: ' + e.message; }
</script>`;
const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary' };

(async () => {
  const root = path.resolve(three);
  const server = http.createServer((q, a) => {
    const url = decodeURIComponent(q.url.split('?')[0]);
    if (url === '/') return a.setHeader('content-type', 'text/html'), a.end(PAGE);
    const file = url === '/model.glb' ? model : path.join(root, url.replace(/^\/three\//, ''));
    if (url !== '/model.glb' && !file.startsWith(root + path.sep) || !fs.existsSync(file)) return a.statusCode = 404, a.end();
    a.setHeader('content-type', TYPES[path.extname(file)] || 'application/octet-stream');
    fs.createReadStream(file).pipe(a);
  }).listen(0, '127.0.0.1');
  await new Promise(go => server.on('listening', go));
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage(), said = [];
  page.on('console', m => m.type() === 'error' && said.push(m.text()));
  page.on('pageerror', e => said.push(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => window.ready, null, { timeout: 180000 });
  const state = await page.evaluate(() => window.ready);
  fs.mkdirSync(out, { recursive: true });
  if (state === 'ok') for (const v of JSON.parse(fs.readFileSync(viewsFile))) {
    const url = await page.evaluate(v => window.view(v), v);
    fs.writeFileSync(path.join(out, v.name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
  }
  console.log(JSON.stringify({ state, errors: said }));
  await browser.close(); server.close();
})();
