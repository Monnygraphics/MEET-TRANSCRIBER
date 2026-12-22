"""
Headless UI QA using the page's ?demo= mode (no microphone, no backend needed).

    python tests/ui/qa_ui.py            # prints PASS/FAIL per check, saves screenshots to tests/ui/shots/

Fails on any uncaught JS error or console.error, and checks the key interactions.
"""
import functools
import http.server
import os
import sys
import threading

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHOTS = os.path.join(HERE, "shots")
os.makedirs(SHOTS, exist_ok=True)

handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                            directory=os.path.join(ROOT, "templates"))
handler.log_message = lambda *a, **k: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{PORT}/index.html"

results, errors = [], []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {detail}" if detail and not ok else ""))


def new_page(pw_browser, w=1280, h=860, scheme="dark"):
    ctx = pw_browser.new_context(viewport={"width": w, "height": h}, color_scheme=scheme)
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return ctx, page


def shot(page, name):
    page.screenshot(path=os.path.join(SHOTS, name + ".png"))


with sync_playwright() as pw:
    br = pw.chromium.launch(channel="chrome", headless=True)

    # ---------------- idle / setup ----------------
    ctx, p = new_page(br)
    p.goto(BASE + "?demo=idle"); p.wait_for_timeout(600)
    check("idle: record button visible", p.locator("#startBtn").is_visible())
    check("idle: 4 accuracy cards", p.locator("#models .model").count() == 4)
    check("idle: Accurate preselected", p.locator("#models input[value=small]").is_checked())
    check("idle: Turbo disabled for live", p.locator("#models input[value=turbo]").is_disabled())
    check("idle: devices populated", p.locator("#device option").count() >= 3)
    shot(p, "01_idle_dark")
    p.click("#modeFile"); p.wait_for_timeout(200)
    check("file mode: dropzone shown", p.locator("#dropzone").is_visible())
    check("file mode: Turbo enabled", p.locator("#models input[value=turbo]").is_enabled())
    shot(p, "02_upload_dark")
    p.click("#modeLive")
    p.click("#themeBtn"); p.wait_for_timeout(150)
    check("theme toggles to light", p.evaluate("document.documentElement.dataset.theme") == "light")
    shot(p, "03_idle_light")
    ctx.close()

    # ---------------- live recording ----------------
    ctx, p = new_page(br)
    p.goto(BASE + "?demo=live"); p.wait_for_timeout(7500)
    check("live: dock visible", p.locator("#dock").is_visible())
    check("live: status says Recording", "Recording" in p.inner_text("#recText"))
    check("live: both speakers appear", p.locator(".turn.you").count() >= 1 and p.locator(".turn.remote").count() >= 1)
    check("live: meters move", float(p.evaluate("parseFloat(document.getElementById('lvRemote').style.width)||0")) +
          float(p.evaluate("parseFloat(document.getElementById('lvYou').style.width)||0")) > 0)
    check("live: setup hidden while recording", not p.locator("#setup").is_visible())
    shot(p, "04_live_dark")
    ctx.close()

    ctx, p = new_page(br)
    p.goto(BASE + "?demo=done"); p.wait_for_timeout(36000)
    check("done: saved card shown", p.locator("#saved").is_visible())
    check("done: transcript kept on screen", p.locator("#feed .turn").count() >= 10)
    check("done: dock gone", not p.locator("#dock").is_visible())
    shot(p, "05_finished_dark")
    p.click("#saved >> text=New recording"); p.wait_for_timeout(200)
    check("new recording: setup returns, feed cleared", p.locator("#setup").is_visible() and p.locator("#feed .turn").count() == 0)
    ctx.close()

    # ---------------- library ----------------
    ctx, p = new_page(br)
    p.goto(BASE + "?demo=library"); p.wait_for_timeout(900)
    check("library: 6 items", p.locator(".item").count() == 6)
    check("library: day groups", p.locator(".day").count() >= 3)
    check("library: count badge", p.inner_text("#libCount").strip() == "6")
    shot(p, "06_library_dark")
    p.fill("#libSearch", "kubernetes"); p.wait_for_timeout(250)
    check("library: search filters", p.locator(".item").count() == 1)
    p.fill("#libSearch", ""); p.click("#libFilter >> text=Dictations"); p.wait_for_timeout(250)
    check("library: Dictations filter shows only dictations", p.locator(".item").count() == 2)
    check("library: dictation rows have a copy button", p.locator(".item button[aria-label='Copy dictated text']").count() == 2)
    shot(p, "06b_library_dictations")
    p.click("#libFilter >> text=Meetings"); p.wait_for_timeout(250)
    check("library: Meetings filter hides dictations", p.locator(".item").count() == 4)
    p.click("#libFilter >> text=All"); p.wait_for_timeout(250)
    p.fill("#libSearch", "zzzzzz"); p.wait_for_timeout(250)
    check("library: no-results message", "No recordings match" in p.inner_text("#libItems"))
    p.fill("#libSearch", ""); p.wait_for_timeout(250)
    p.locator(".item").first.click(); p.wait_for_timeout(500)
    check("detail: opens", p.locator("#libDetail").is_visible() and p.locator("#vfeed .turn").count() > 3)
    check("detail: speaker filter present", p.locator("text=Remote").count() > 0)
    shot(p, "07_detail_dark")
    p.fill("#detSearch", "deadline"); p.wait_for_timeout(250)
    mc = p.inner_text("#matchCount")
    check("detail: search shows match count", "of" in mc, mc)
    check("detail: marks rendered", p.locator("#vfeed mark").count() >= 2)
    p.press("#detSearch", "Enter"); p.wait_for_timeout(200)
    check("detail: Enter steps to match 2", p.inner_text("#matchCount").startswith("2 of"), p.inner_text("#matchCount"))
    shot(p, "08_detail_search")
    p.fill("#detSearch", "")
    p.click("#libDetail button[aria-pressed] >> text=You"); p.wait_for_timeout(200)
    only_you = p.locator("#vfeed .turn.remote").count() == 0 and p.locator("#vfeed .turn.you").count() > 0
    check("detail: You filter hides Remote", only_you)
    p.click("#libDetail button[aria-pressed] >> text=All")
    p.click("#libDetail button[aria-pressed] >> text=Timestamps"); p.wait_for_timeout(200)
    check("detail: timestamps view = one row per line", p.locator("#vfeed .turn.plain").count() == 14, str(p.locator("#vfeed .turn.plain").count()))
    p.click("summary >> text=Export"); p.wait_for_timeout(150)
    check("detail: export menu lists txt/md/srt", all(p.locator(f"a[href$='/export/{k}']").count() for k in ("txt", "md", "srt")))
    shot(p, "09_detail_export")
    ctx.close()

    # ---------------- settings ----------------
    ctx, p = new_page(br)
    p.goto(BASE + "?demo=settings"); p.wait_for_timeout(800)
    check("settings: general visible", p.locator("#tab-general").is_visible())
    shot(p, "10_settings_general")
    p.click("#settingsTabs >> text=Dictation"); p.wait_for_timeout(500)
    check("dictation: tab opens with the imported hotkey", p.input_value("#dHotkey") == "ctrl+shift", p.input_value("#dHotkey"))
    check("dictation: 5 engine cards, Parakeet selected", p.locator("#dEngines .engine").count() == 5 and p.locator("#dEngines input[value='parakeet-v3']").is_checked())
    check("dictation: Handy-running warning shown", p.locator("#handyRunning").is_visible())
    check("dictation: custom words loaded", "Wanjiru Kamau" in p.input_value("#dWords"))
    p.fill("#dHotkey", "ctrl+alt+r"); p.wait_for_timeout(500)
    check("dictation: warns when the hotkey equals the meeting hotkey", "meeting" in p.inner_text("#dHotkeyWarning").lower(), p.inner_text("#dHotkeyWarning"))
    p.fill("#dHotkey", "r"); p.wait_for_timeout(500)
    check("dictation: warns when no modifier is used", "ordinary typing" in p.inner_text("#dHotkeyWarning"))
    p.fill("#dHotkey", "ctrl+shift"); p.wait_for_timeout(500)
    check("dictation: modifier-only hotkey is accepted without a warning", not p.locator("#dHotkeyWarning").is_visible())
    p.select_option("#dMode", "toggle"); p.wait_for_timeout(100)
    check("dictation: mode hint follows the selection", "press again" in p.inner_text("#dModeHint").lower())
    shot(p, "10b_settings_dictation")
    p.click("#handyImport"); p.wait_for_timeout(700)
    check("dictation: Handy import reports success", "Imported" in p.inner_text("#toast"), p.inner_text("#toast"))
    p.click("#settingsTabs >> text=Meetings"); p.wait_for_timeout(200)
    check("settings: meetings tab + model cards", p.locator("#setModels .model").count() == 4 and p.locator("#setModels input[value=turbo]").is_enabled())
    check("settings: speaker labels toggle", p.locator("#setSpeakerLabels").is_checked())
    shot(p, "11_settings_transcription")
    p.click("#settingsTabs >> text=Storage"); p.wait_for_timeout(150)
    shot(p, "12_settings_storage")
    p.click("#settingsSave"); p.wait_for_timeout(400)
    check("settings: save confirms", "Saved" in p.inner_text("#settingsSavedHint"))
    ctx.close()

    # ---------------- light + mobile ----------------
    ctx, p = new_page(br, scheme="light")
    p.goto(BASE + "?demo=detail&x=1"); p.wait_for_timeout(900)
    p.evaluate("applyTheme('light')"); p.wait_for_timeout(200)
    shot(p, "13_detail_light")
    ctx.close()

    ctx, p = new_page(br, 390, 844)
    p.goto(BASE + "?demo=idle"); p.wait_for_timeout(600)
    check("mobile: no horizontal scroll", p.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"),
          str(p.evaluate("document.documentElement.scrollWidth")))
    check("mobile: menu button shown", p.locator("#menuToggle").is_visible())
    shot(p, "14_mobile_idle")
    p.goto(BASE + "?demo=live"); p.wait_for_timeout(6500)
    check("mobile live: no horizontal scroll", p.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
    shot(p, "15_mobile_live")
    ctx.close()

    # ---------------- accessibility basics ----------------
    ctx, p = new_page(br)
    p.goto(BASE + "?demo=idle"); p.wait_for_timeout(500)
    unlabeled = p.evaluate("""[...document.querySelectorAll('button,input,select')].filter(e=>{
        if(e.type==='hidden'||e.closest('.hidden')) return false;
        const n=(e.getAttribute('aria-label')||e.title||e.textContent||'').trim();
        const lab=e.id&&document.querySelector('label[for="'+e.id+'"]');
        const wrapped=e.closest('label');
        return !(n||lab||wrapped); }).map(e=>e.id||e.outerHTML.slice(0,60))""")
    check("a11y: every control has a name", not unlabeled, str(unlabeled))
    p.keyboard.press("Tab"); p.keyboard.press("Tab")
    ring = p.evaluate("getComputedStyle(document.activeElement).outlineStyle")
    check("a11y: focus ring visible on keyboard focus", ring != "none", ring)
    ctx.close()
    br.close()

bad = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
real_errors = [e for e in errors if "favicon" not in e and "Failed to load resource" not in e]
print(f"JS errors: {len(real_errors)}")
for e in real_errors[:10]:
    print("  ", e)
sys.exit(1 if bad or real_errors else 0)
