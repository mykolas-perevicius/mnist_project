"""Measure trusted touch release through the next frame after all three guesses."""
import json
from pathlib import Path
import statistics

from playwright.sync_api import expect, sync_playwright

paths = [
    [(22, 22), (75, 20), (42, 83)],
    [(34, 32), (48, 17), (68, 22), (69, 39), (32, 78), (72, 79)],
    [(55, 18), (33, 22), (29, 39), (67, 64), (64, 79), (42, 82),
     (29, 69), (37, 53), (67, 34), (60, 18), (55, 18)],
    [(66, 24), (43, 16), (30, 36), (29, 66), (43, 81), (60, 80),
     (72, 62), (68, 30), (61, 22)],
]

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={'width': 402, 'height': 874}, has_touch=True, offline=True)
    cdp = page.context.new_cdp_session(page)
    cdp.send('Emulation.setCPUThrottlingRate', {'rate': 6})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(Path('docs/index.html').resolve().as_uri())
    expect(page.locator('strong')).to_have_text(['8'] * 3, timeout=15000)
    page.evaluate("""() => {
      const models=document.querySelector('#models');
      document.querySelector('#ink').addEventListener('pointerdown', () => window.answerTime=null);
      document.querySelector('#ink').addEventListener('pointerup', event => {
        window.answerTime = new Promise(resolve => {
          function afterAnswers(){
            if(models.getAttribute('aria-busy')==='true'){
              requestAnimationFrame(afterAnswers);
              return;
            }
            if([...models.querySelectorAll('strong')].some(el=>el.textContent==='–'))
              throw Error("Missing prediction");
            resolve(performance.now()-event.timeStamp);
          }
          requestAnimationFrame(afterAnswers);
        });
      });
    }""")
    results = {}
    for mode in ['draw', 'why', 'stress']:
        page.locator(f'[data-mode="{mode}"]').click()
        times = []
        for path in paths * 2:
            page.locator('#clear').press('Enter')
            expect(page.locator('strong').first).to_have_text('–')
            box = page.locator('#ink').bounding_box()
            for i, (x, y) in enumerate(path):
                point = dict(x=box['x'] + box['width']*x/100, y=box['y'] + box['height']*y/100)
                cdp.send('Input.dispatchTouchEvent', dict(type='touchMove' if i else 'touchStart',
                                                         touchPoints=[point]))
            cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
            elapsed = page.evaluate('window.answerTime')
            assert elapsed and elapsed > 0
            times.append(round(elapsed, 1))
            print(mode, times[-1], flush=True)
        results[mode] = times
    assert not errors, errors
    browser.close()
    values = sum(results.values(), [])
    report = dict(chromium=browser.version, cpu_slowdown=6, viewport=[402, 874],
                  milliseconds=results, median_ms=round(statistics.median(values), 2),
                  max_ms=max(values))
    print(json.dumps(report))
    assert max(values) < 200
    Path('results/latency.json').write_text(json.dumps(report, indent=2) + '\n')
