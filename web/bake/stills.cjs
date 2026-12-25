// The pictures shown before, or instead of, the live street. Needs the site on localhost:8420 and Playwright.
//   node bake/stills.cjs <folder for PNGs>
const { chromium } = require('playwright')
;(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] })
  await Promise.all([['', 1440, 810, 1.35], ['-phone', 390, 844, 2]].map(async ([name, width, height, deviceScaleFactor]) => {
    const p = await b.newPage({ viewport: { width, height }, deviceScaleFactor })
    await p.goto('http://localhost:8420/')
    await p.waitForFunction(() => window.street?.ready, null, { timeout: 60000 })
    await p.addStyleTag({ content: '.steps,.bar,.where{visibility:hidden}' })
    for (const [file, painted] of [['still', 0.0001], ['seen', 1]]) {
      await p.evaluate((i) => window.street.set(0, i, true), painted)
      await p.waitForTimeout(1200)
      await p.screenshot({ path: `${process.argv[2]}/${file}${name}.png` })
    }
  }))
  await b.close()
})()
