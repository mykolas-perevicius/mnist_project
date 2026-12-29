"""Two live game tabs, including a submission before a storage event arrives."""
import os
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

with sync_playwright() as pw:
    engine = os.environ.get("ENGINE", "chromium")
    browser = getattr(pw, engine).launch()
    context = browser.new_context()
    # file: storage areas are browser-dependent. Give both tabs the same origin
    # without a server or any traffic outside the Playwright context.
    def local(route):
        path = Path("docs") / route.request.url.split("/")[-1]
        if path.is_file():
            route.fulfill(path=path)
        else:
            route.abort()

    context.route("**/*", local)
    a, b = context.new_page(), context.new_page()
    for page in (a, b):
        page.goto("https://digit.test/index.html")
        page.locator('[data-mode="fool"]').click()
        expect(page.locator("#score")).to_have_text("0 pts · on device")
        pad = page.locator("#ink")
        pad.press("Space")
        for _ in range(8):
            pad.press("ArrowDown")
        pad.press("Space")
        page.locator("#readable").check()
        expect(page.locator("strong")).to_have_text(["1"] * 3)

    a.locator("#submit").click()
    for page in (a, b):
        expect(page.locator("#score")).to_have_text("3 pts · on device")
    # A local write doesn't fire a storage event in the writing page.
    # B must read again at submit time even though its displayed total is 3.
    b.evaluate("localStorage.setItem('digit-lab-score', '6')")
    b.locator("#submit").click()
    for page in (a, b):
        expect(page.locator("#score")).to_have_text("9 pts · on device")
    a.evaluate("localStorage.removeItem('digit-lab-score')")
    expect(b.locator("#score")).to_have_text("0 pts · on device")
    browser.close()
