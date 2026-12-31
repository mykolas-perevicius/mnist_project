"""Measure rAF frame intervals during trusted Chromium touch gestures."""
from math import ceil, sin, pi
import json
from pathlib import Path
from statistics import median

from playwright.sync_api import expect, sync_playwright


def measure(page, cdp, gesture):
    box = page.locator('#mapView').bounding_box()
    page.evaluate("""() => {
      const view=document.querySelector('#mapView');
      const frames=[];
      let active=true, moves=0, changes=0;
      const count = () => moves++;
      view.addEventListener('pointermove',count);
      const observer=new MutationObserver(()=>changes++);
      observer.observe(document.querySelector('#cloud'),{attributes:true,attributeFilter:['style']});
      function tick(time){if(active){frames.push(time);requestAnimationFrame(tick)}}
      requestAnimationFrame(tick);
      window.finish=()=>{
        active=false;
        observer.disconnect();
        view.removeEventListener('pointermove',count);
        return {frames,moves,changes};
      };
    }""")
    for i in range(65):
        wave = sin(2*pi*i/64)
        if gesture == 'pinch':
            points = [(.5-d, .5) for d in (.18+.11*wave, -.18-.11*wave)]
        else:
            points = [(.5+.32*wave, .5+.23*sin(4*pi*i/64))]
        touch = [dict(id=k+1, x=box['x']+box['width']*x, y=box['y']+box['height']*y)
                 for k,(x,y) in enumerate(points)]
        cdp.send('Input.dispatchTouchEvent', dict(type='touchMove' if i else 'touchStart',
                                                 touchPoints=touch))
    cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd',touchPoints=[]))
    data = page.evaluate("window.finish()")
    times = data.pop("frames")
    intervals = [round(b-a, 1) for a,b in zip(times,times[1:])]
    assert len(intervals) > 20 and data["changes"] > 15, data
    data.update(median_ms=median(intervals), p95_ms=sorted(intervals)[ceil(.95*len(intervals))-1],
                max_ms=max(intervals), intervals_ms=intervals)
    print(gesture, {k:v for k,v in data.items() if k!='intervals_ms'},flush=True)
    return data


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(offline=True, viewport={'width':402,'height':874}, has_touch=True,
                            device_scale_factor=2, is_mobile=True)
    cdp = page.context.new_cdp_session(page)
    page.goto(Path('docs/index.html').resolve().as_uri())
    page.locator('[data-mode="map"]').tap()
    expect(page.locator('#pin')).to_be_visible(timeout=15000)
    for _ in range(2):
        page.locator('#plus').tap()
    expect(page.locator('#zoom')).to_have_text('2.6×')
    page.locator('#mapView').scroll_into_view_if_needed()
    cdp.send('Emulation.setCPUThrottlingRate', {'rate': 4})
    result = dict(chromium=browser.version, cpu_slowdown=4, viewport=[402,874], dpr=2)
    for name in ['pan','pinch']:
        result[name] = measure(page, cdp, name)
    browser.close()
    Path('results/map-frames.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Frame trace', json.dumps(result, separators=(',', ':')))
