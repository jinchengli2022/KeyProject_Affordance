"""Test input-first rendering, result identity and timing without a camera or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest.mock import patch
from playwright.sync_api import expect, sync_playwright

from affordance_jev.realtime import server
from verify_camera_pull import Backend, Camera, runtime


def check(folder):
    app = runtime(folder)
    app.source = 'realman-head-rgbd'
    app.args.source_image = None
    app.args.realman_local = True
    app.camera = Camera()
    http = server.make_server(app)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    go = threading.Event()
    cloud = threading.Event()
    encode = server.cloud_packet

    class SlowBackend(Backend):
        def predict(self, rgb, settings):
            assert go.wait(timeout=12)
            return super().predict(rgb, settings)

    def delayed(frame, item):
        if frame.sequence == 1:
            cloud.wait(12)
        return encode(frame, item)

    with patch('affordance_jev.realtime.backend.Backend', SlowBackend), \
            patch.object(server, 'cloud_packet', delayed), sync_playwright() as p:
        app.start()
        browser = p.chromium.launch(args=['--no-sandbox', '--enable-unsafe-swiftshader'])
        try:
            page = browser.new_page(viewport=dict(width=1440, height=1000))
            page.set_default_timeout(7000)
            errors, paths = [], []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('request', lambda request: paths.append(request.url))
            page.goto(f'http://127.0.0.1:{http.server_port}')
            expect(page.locator('#once')).to_be_enabled()
            expect(page.locator('#camera-dot')).to_have_class('dot')
            assert not page.locator('[data-compare], [data-cloud], #run').count()
            assert not app.camera.requests
            for seq in (1, 2):
                go.clear()
                page.click('#once')
                expect(page.locator('#live-frame')).to_have_text(f'输入帧 #{seq}')
                expect(page.locator('#live')).to_be_visible()
                expect(page.locator('#result')).to_be_hidden()
                expect(page.locator('#result-placeholder')).to_contain_text('正在推理')
                assert len(app.camera.requests) == seq
                go.set()
                expect(page.locator('#result-frame')).to_have_text(f'结果帧 #{seq}')
                expect(page.locator('#result-badge')).to_have_text('推理耗时 0.090 s')
                expect(page.locator('#live')).to_have_attribute('data-sequence', str(seq))
                expect(page.locator('#result')).to_have_attribute('data-sequence', str(seq))
            cloud.set()
            expect(page.locator('#cloud-frame')).to_have_text('推理帧 #2')
            page.click('[data-view=mask_url]')
            expect(page.locator('#result')).to_have_attribute('data-sequence', '2')
            page.reload()
            expect(page.locator('#inference-samples')).to_have_text('本次服务 · 2 次')
            expect(page.locator('#average-inference-time')).to_have_text('0.090 s')
            expect(page.locator('#latest-inference-time')).to_have_text('0.090 s')
            expect(page.locator('#latest-inference-source')).to_have_text('网页手动 · #2')
            expect(page.locator('#inference-time')).to_have_text('90 ms')
            page.set_viewport_size(dict(width=390, height=844))
            assert page.evaluate("""() => [...document.querySelectorAll('.inference-times, .inference-times .panel')]
                                  .every(el => el.scrollWidth <= el.clientWidth)""")
            assert not errors, errors
            assert not any('/api/live' in path for path in paths)
            assert len(app.camera.requests) == 2
            print('输入先显示、旧结果清除、点云延迟、同帧结果与耗时、刷新、手机布局通过')
        finally:
            go.set()
            cloud.set()
            browser.close()
            http.shutdown()
            http.server_close()
            app.close()


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
