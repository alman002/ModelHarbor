"""Capture a real browser workflow (optional: pip install playwright pillow). Start a fresh app first."""

import argparse, asyncio
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright


async def capture(url, executable, out):
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=executable, headless=True)
        page = await browser.new_page(
            viewport={"width": 1180, "height": 935}, device_scale_factor=1
        )
        await page.goto(url)
        await page.locator("#active").get_by_text("Training mean").wait_for()
        await page.screenshot(path=str(out / "console.png"))
        frames = []

        async def record():
            from io import BytesIO

            for _ in range(32):
                raw = await page.screenshot()
                with Image.open(BytesIO(raw)) as f:
                    frames.append(f.convert("RGB").resize((885, 701)))
                await asyncio.sleep(0.18)

        task = asyncio.create_task(record())
        await asyncio.sleep(1)
        before = await page.locator("#prediction").inner_text()
        winner = await page.locator("#winner").inner_text()
        await page.locator("#promote").click()
        await page.locator("#active").get_by_text(winner).wait_for()
        assert await page.locator("#prediction").inner_text() != before
        await asyncio.sleep(1.7)
        await page.locator("#rollback").click()
        await page.locator("#active").get_by_text("Training mean").wait_for()
        assert await page.locator("#prediction").inner_text() == before
        await task
        frames[0].save(
            out / "workflow.gif",
            save_all=True,
            append_images=frames[1:],
            duration=250,
            loop=0,
            optimize=True,
        )
        await page.set_viewport_size({"width": 390, "height": 844})
        await page.locator("#probe").select_option("zero")
        assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        print(
            "PASS: real screenshot, promotion/rollback UI, mobile viewport, 32 captured frames"
        )
        await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8788")
    p.add_argument("--browser")
    p.add_argument("--out", default="docs", type=Path)
    a = p.parse_args()
    asyncio.run(capture(a.url, a.browser, a.out))
