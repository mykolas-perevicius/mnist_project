"""Offline end-to-end tests. Set SHOTS to an existing screenshot directory."""
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

def capture(name):
    if 'SHOTS' in os.environ:
        page.screenshot(full_page=name == 'gallery', path=str(Path(os.environ['SHOTS']) / (name + '.png')))

with sync_playwright() as playwright:
    engine = os.getenv('ENGINE', 'chromium')
    browser = getattr(playwright, engine).launch()
    for width, height in [(1380, 1030), (402, 874)]:
        page = browser.new_page(viewport=dict(width=width, height=height),
                                offline=engine!='webkit', has_touch=width == 402)
        errors, requests = [], []
        page.on('pageerror', lambda error: (print(error.stack), errors.append(str(error))))
        page.on('request', lambda req: requests.append(req.url))
        # With offline=True at navigation WebKit rejects even file: URLs.
        # Deny external traffic before loading, then force offline for all interactions.
        page.route('https://**/*', lambda route: route.abort())
        page.route('http://**/*', lambda route: route.abort())
        page.goto(Path('docs/index.html').resolve().as_uri())
        page.context.set_offline(True)
        guesses = page.locator('strong')
        expect(guesses.first).to_have_text("8")
        print(width, guesses.all_text_contents(), errors)
        assert page.evaluate('document.documentElement.scrollWidth') <= width
        assert page.locator('.bar').count() == 30
        assert guesses.all_text_contents() == ['8'] * 3
        if width > 402:
            capture('desktop')
        page.locator('#clear').click()
        expect(guesses.first).to_have_text("–")
        pad = page.locator('#ink')
        pad.focus()
        page.keyboard.press('Space')
        for _ in range(8):
            page.keyboard.press('ArrowDown')
        page.keyboard.press('Space')
        expect(guesses.first).not_to_have_text("–")
        page.keyboard.press('Delete')
        expect(guesses.first).to_have_text("–")
        box = pad.bounding_box()
        def move(x, y):
            page.mouse.move(box['x'] + x*box['width'], box['y'] + y*box['height'], steps=8)
        if width == 402:
            pad.evaluate("""el => el.addEventListener('pointerdown',
                e => el.dataset.pointerType = e.pointerType, {once:true})""")
            page.touchscreen.tap(box['x']+60, box['y']+60)
            expect(pad).to_have_attribute('data-pointer-type', 'touch')
            expect(guesses.first).not_to_have_text("–")
            page.locator('#clear').click()
        move(.23, .22)
        page.mouse.down()
        move(.74, .2)
        move(.43, .85)
        page.mouse.up()
        expect(guesses).to_have_text(["7"]*3)
        if width == 402:
            capture('mobile')
        def activate(selector):
            button = page.locator(selector)
            if width == 402:
                button.tap()
            else:
                button.click()

        def mode(name):
            activate(f'[data-mode="{name}"]')
            expect(page.locator('#'+name)).to_be_visible()
            assert page.evaluate('document.documentElement.scrollWidth') <= width

        def line(vertical):
            pad.scroll_into_view_if_needed()
            bounds = pad.bounding_box()
            x, y = bounds['x'], bounds['y']
            size = bounds['width']
            page.mouse.move(x+(.5 if vertical else .2)*size, y+(.2 if vertical else .5)*size)
            page.mouse.down()
            page.mouse.move(x+(.5 if vertical else .8)*size, y+(.8 if vertical else .5)*size, steps=3)
            page.mouse.up()

        mode("map")
        pin = page.locator("#pin")
        expect(pin).to_be_visible()
        expect(page.locator("#matches button:visible")).to_have_count(5)
        expect(page.locator("#reading")).to_contain_text("CNN guesses 7")
        expect(page.locator("#overlap")).to_contain_text("%")
        view = page.locator("#mapView")
        view.scroll_into_view_if_needed()
        # Tap the plotted coordinate of a real image, then compare each winner.
        row = page.evaluate("""() => {
          const m = mapModel(globalThis.digitPoints);
          const el = document.querySelector('#mapView');
          const x = i => m.xy[2*i]*el.clientWidth/65535;
          const y = i => m.xy[2*i+1]*el.clientHeight/65535;
          const i = m.ids.findIndex((_,i) => m.ids.every((_,j) =>
            i===j || Math.hypot(x(i)-x(j), y(i)-y(j))>5));
          return [el.clientLeft+x(i),el.clientTop+y(i),m.ids[i],m.labels[i],
                  ...Array.from(m.guesses.slice(3*i,3*i+3),v=>Math.floor(v/1001))];
        }""")
        (view.tap if width == 402 else view.click)(position=dict(x=row[0], y=row[1]))
        expect(page.locator("#answers > b")).to_have_text(f"Test #{row[2]} · Label {row[3]}")
        expect(page.locator("#answers span b")).to_have_text(list(map(str,row[4:])))
        expect(page.locator("#picked")).to_be_visible()
        view.press("n")
        view.press("p")
        expect(page.locator("#answers > b")).to_contain_text(f"#{row[2]} ")
        activate("#matches button:first-child")
        expect(page.locator("#zoom")).to_have_text("3.0×")
        view.press("Home")
        expect(page.locator("#zoom")).to_have_text("1.0×")
        assert page.evaluate('document.documentElement.scrollWidth') <= width
        mode("why")
        expect(page.locator("#progress")).to_contain_text("log odds", timeout=45000)
        expect(page.locator("#heat canvas")).to_have_count(3)
        if width > 402:
            page.evaluate("window.scrollTo(0,0)")
            capture("explain")
        mode("stress")
        page.locator("#level").press("End")
        expect(page.locator("#amount")).to_have_text("60°")
        page.locator("#kind").select_option("blur")
        expect(page.locator("#amount")).to_have_text("0 px")
        page.locator("#level").press("End")
        expect(page.locator("#amount")).to_have_text("5 px")
        expect(page.locator("#curve")).to_have_attribute("data-ready","yes",timeout=20000)
        change = page.locator("#flips button:enabled").first
        expect(change).to_be_visible()
        label = change.inner_text()
        change.click()
        expect(page.locator("#amount")).to_have_text(label.splitlines()[-1].split(" → ")[0])
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator("#kind").select_option("thicken")
        page.locator("#level").press("End")
        expect(page.locator("#amount")).to_have_text("3 px")
        page.locator("#kind").select_option("shift")
        for _ in range(4):
            page.locator("#level").press("ArrowRight")
        expect(page.locator("#amount")).to_have_text("4 px")
        expect(page.locator("#legend span")).to_have_count(3)
        expect(page.locator("#curve")).to_have_attribute("data-ready","yes",timeout=20000)
        if width == 402:
            page.evaluate("window.scrollTo(0,0)")
            capture("shift")
        mode("fool")
        expect(page.locator("#submit")).to_be_disabled()
        line(True)
        activate("#readable")
        activate("#submit")
        expect(page.locator("#verdict")).to_contain_text("3 of 3")
        expect(page.locator("#score")).to_contain_text("3 pts")
        activate("#submit")
        expect(page.locator("#target")).to_have_text("Draw a 9")
        expect(page.locator("#submit")).to_be_disabled()
        mode("morph")
        line(True)
        activate("#saveA")
        line(False)
        activate("#saveB")
        expect(page.locator("#mix")).to_be_enabled()
        expect(page.locator("#mix")).to_be_focused()
        page.keyboard.press("Home")
        expect(page.locator("#ratio")).to_have_text("0%")
        expect(guesses.last).to_have_text("1")
        page.locator("#mix").press("End")
        expect(page.locator("#ratio")).to_have_text("100%")
        expect(page.locator("#steps canvas")).to_have_count(5)
        mode("teach")
        for i in range(20):
            line(i<10)
            activate("#add")
        expect(page.locator("#metrics")).to_contain_text("21 / 21", timeout=15000)
        expect(page.locator("#metrics")).to_contain_text("20/20")
        line(True)
        # Intermediate frames can still show the first dot of the test stroke.
        expect(page.locator("#answer")).to_have_text(re.compile(r"^A\s+(?:[89]\d|100)\.\d%.*"))
        activate("#forget")
        expect(page.locator("#metrics")).to_be_empty()
        mode("fool")
        expect(page.locator("#score")).to_contain_text("3 pts")
        activate('[data-mode="draw"]')
        page.locator('#more').click()
        assert page.locator('figure:visible').count() == 33
        page.locator('#more').click()
        expect(page.locator('#examples .truth').first).to_have_text("Correct 2")
        expect(page.locator('#examples .miss').first).to_have_text("All guessed 7")
        activate('#examples button:first-child')
        expect(page.locator('#why')).to_be_visible()
        expect(page.locator('#match0')).to_contain_text("7 vs")
        expect(guesses).to_have_text(['7'] * 3)
        expect(page.locator('#examples button')).to_have_count(4)
        page.locator('#examples button').nth(1).click()
        expect(guesses).to_have_text(['0'] * 3)
        page.locator('#theme').click()
        page.locator('footer').scroll_into_view_if_needed()
        if width > 402:
            capture('gallery')
        if width == 402:
            mode("fool")
            if 'on device' in page.locator('#score').inner_text():
                if engine == 'webkit':
                    page.context.set_offline(False)
                page.reload()
                page.context.set_offline(True)
                mode("fool")
                expect(page.locator("#score")).to_contain_text("3 pts")
        assert not errors, errors
        assert all(url.startswith(('file:', 'blob:')) for url in requests), requests
        print("Passed",engine,width)
        page.close()
    browser.close()
