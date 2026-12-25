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
    status = app.status

    def frozen_elapsed():
        data = status()
        if data['busy']:
            data['busy']['elapsed_seconds'] = 0.0
        return data

    class SlowBackend(Backend):
        def predict(self, rgb, settings, *, camera_id=None):
            assert go.wait(timeout=12)
            return super().predict(rgb, settings, camera_id=camera_id)

    def delayed(frame, item):
        if frame.sequence == 1:
            cloud.wait(12)
        return encode(frame, item)

    with patch('affordance_jev.realtime.backend.Backend', SlowBackend), \
            patch.object(server, 'cloud_packet', delayed), patch.object(app, 'status', frozen_elapsed), \
            sync_playwright() as p:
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
            expect(page.locator('[data-camera=head]')).to_have_attribute('aria-pressed', 'true')
            elapsed = page.locator('#task-elapsed')
            task = page.locator('#task-status')

            def wait_elapsed(seconds):
                page.wait_for_function("""seconds =>
                    parseFloat(document.getElementById('task-elapsed').innerText.split(' ').at(-2)) >= seconds
                """, arg=seconds)

            for seq, camera in enumerate(('left_wrist', 'right_wrist'), 1):
                choice = page.locator(f'[data-camera={camera}]')
                choice.click()
                expect(choice).to_have_attribute('aria-pressed', 'true')
                expect(page.locator('#live')).to_be_hidden()
                expect(page.locator('#result')).to_be_hidden()
                assert len(app.camera.requests) == seq - 1
                go.clear()
                app.camera.gate.clear()
                start = page.locator('#once').evaluate("""button => {
                    button.click();
                    return document.getElementById('task-status').textContent;
                }""")
                assert '正在获取输入图像… · 已用 0.0 s' in start, start
                wait_elapsed(0.3)
                app.camera.gate.set()
                expect(page.locator('#live-frame')).to_have_text(f'输入帧 #{seq}')
                expect(page.locator('#live')).to_be_visible()
                expect(page.locator('#result')).to_be_hidden()
                expect(page.locator('#result-placeholder')).to_contain_text('正在推理')
                expect(task).to_contain_text('正在推理 · 已用')
                expect(page.locator('[data-camera=head]')).to_be_disabled()
                assert app.camera.requests[-1][2] == camera
                current = float(elapsed.inner_text().split()[-2])
                assert current >= 0.3
                wait_elapsed(current + 0.3)
                assert len(app.camera.requests) == seq
                go.set()
                expect(page.locator('#result-frame')).to_have_text(f'结果帧 #{seq}')
                expect(page.locator('#result-badge')).to_have_text('推理耗时 0.090 s')
                expect(task).to_contain_text('推理耗时 0.090 s · 总用时')
                total = elapsed.inner_text()
                assert float(total.split()[-2]) >= current + 0.3
                expect(page.locator('#live')).to_have_attribute('data-sequence', str(seq))
                expect(page.locator('#result')).to_have_attribute('data-sequence', str(seq))
            cloud.set()
            expect(page.locator('#cloud-frame')).to_have_text('推理帧 #2')
            page.wait_for_timeout(250)
            expect(elapsed).to_have_text(total)
            page.click('[data-view=mask_url]')
            expect(page.locator('#result')).to_have_attribute('data-sequence', '2')
            page.reload()
            expect(page.locator('[data-camera=right_wrist]')).to_have_attribute('aria-pressed', 'true')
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
            page.locator('[data-camera=head]').click()
            expect(page.locator('#source-title')).to_have_text('RealMan 头部相机')
            assert [e['camera'] for e in app.history.entries('recent', 0)['items']] == ['right_wrist', 'left_wrist']
            gap = page.locator('#fridge-gap-preset')
            expect(gap).to_be_hidden()
            page.locator('[data-camera=left_wrist]').click()
            gap.click()
            expect(page.locator('#object')).to_have_value('dark vertical gap on white surface')
            expect(page.locator('#pipeline-description')).to_contain_text('夹爪上方')
            expect(page.locator('#direct-object')).to_be_checked()
            page.locator('#fridge-door-preset').click()
            expect(page.locator('#task-title')).to_contain_text('refrigerator door')
            page.locator('[data-camera=right_wrist]').click()
            expect(gap).to_be_hidden()
            assert len(app.camera.requests) == 2 and not errors, errors
            print('取帧和推理连续计时、完成停表、再次清零、输入先显示、点云延迟、同帧结果、刷新、手机布局通过')
        finally:
            app.camera.gate.set()
            go.set()
            cloud.set()
            browser.close()
            http.shutdown()
            http.server_close()
            app.close()


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
