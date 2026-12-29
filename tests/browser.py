"""Offline end-to-end tests. Set SHOTS to an existing screenshot directory."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

def capture(name):
    if 'SHOTS' in os.environ:
        page.screenshot(full_page=name == 'gallery', path=str(Path(os.environ['SHOTS']) / (name + '.png')))

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=os.getenv('CHROMIUM'))
    for width, height in [(1380, 1030), (402, 874)]:
        page = browser.new_page(viewport=dict(width=width, height=height),
                                offline=True, has_touch=width == 402)
        errors, requests = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda req: requests.append(req.url))
        page.goto(Path('docs/index.html').resolve().as_uri())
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
        box = pad.bounding_box()
        def move(x, y):
            page.mouse.move(box['x'] + x*box['width'], box['y'] + y*box['height'], steps=8)
        if width == 402:
            page.touchscreen.tap(box['x']+60, box['y']+60)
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
        page.locator('#more').click()
        assert page.locator('figure:visible').count() == 33
        page.locator('#more').click()
        page.locator('#examples button').first.click()
        expect(guesses).to_have_text(['7'] * 3)
        expect(page.locator('#examples button')).to_have_count(4)
        page.locator('#examples button').nth(1).click()
        expect(guesses).to_have_text(['0'] * 3)
        page.locator('#theme').click()
        page.locator('footer').scroll_into_view_if_needed()
        if width > 402:
            capture('gallery')
        assert not errors, errors
        assert all(url.startswith('file:') for url in requests), requests
        page.close()
    browser.close()
