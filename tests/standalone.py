"""Ensure the portable download works with no neighbouring assets."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

with TemporaryDirectory() as folder, sync_playwright() as pw:
    output = Path(folder) / 'Digit Lab.html'
    subprocess.run([sys.executable, 'scripts/standalone.py', output], check=True)
    for name in os.getenv('ENGINE', 'webkit firefox chromium').split():
        browser = getattr(pw, name).launch()
        page = browser.new_page(has_touch=True, viewport={'width': 402, 'height': 874},
                                offline=name != 'webkit')
        requests = []
        page.on('request', lambda request: requests.append(request.url))
        page.route('http://**/*', lambda route: route.abort())
        page.route('https://**/*', lambda route: route.abort())
        page.goto(output.as_uri())
        page.context.set_offline(True)
        expect(page.locator('strong')).to_have_text(['8'] * 3, timeout=15000)
        page.locator('[data-mode="map"]').tap()
        expect(page.locator('#pin')).to_be_visible()
        page.locator('#clear').tap()
        expect(page.locator('#pin')).to_be_hidden()
        expect(page.locator('#matches button:visible')).to_have_count(0)
        page.locator('#ink').tap()
        expect(page.locator('#pin')).to_be_visible()
        expect(page.locator('#matches button:visible')).to_have_count(5)
        page.locator('[data-mode="stress"]').tap()
        expect(page.locator('#curve')).to_have_attribute('data-ready', 'yes', timeout=20000)
        # Firefox can load a local document without emitting a request event.
        assert page.url == output.as_uri()
        assert all(url == page.url or url.startswith("blob:") for url in requests), requests
        assert not page.evaluate("performance.getEntriesByType('resource').filter(e => !e.name.startsWith('data:') && !e.name.startsWith('blob:')).length")
        print(name, 'standalone OK')
        browser.close()
