"""Run with PYTHONPATH=src and Playwright Chromium. No camera or GPU required."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from affordance_jev.realtime import server
from verify_web_history import runtime


def receive(app, number):
    rgb = Image.new("RGB", (320, 180), (40, 110, number * 10))
    jpeg = server.encode_image(rgb)
    depth = server.encode_image(Image.new("I;16", rgb.size, 1200), "PNG")
    intrinsics = dict(width=320, height=180, frame_id="test", k=[300, 0, 160, 0, 300, 90, 0, 0, 1])
    camera = dict(name="测试", width=320, height=180, depth_info=intrinsics, color_info=intrinsics)
    meta = dict(camera=camera, color_frame_id="test", depth_frame_id="test",
                color_stamp_ns=time.time_ns() - 120_000_000, remote_time=time.time())
    app.receive(meta, jpeg, len(jpeg), depth)


def publish(app):
    frame = app.frame
    mask = np.zeros((180, 320), bool)
    mask[60:120, 110:210] = True
    pred = dict(settings=app.settings, result_mode="functional", mask=mask,
                foreground=mask, seconds=frame.sequence / 10, error=None, regions=[], candidates=[], timing={},
                function_decisions=[], forward_calls={}, requests={})
    time.sleep(.03)
    app.publish(frame, Image.open(io.BytesIO(frame.jpeg)), pred, app.revision, app.auto_epoch)


def check_page(app, url):
    fetching, release = threading.Event(), threading.Event()
    encode = server.cloud_packet

    def delayed(frame, item):
        if frame.sequence == 2:
            fetching.set()
            release.wait(8)
        return encode(frame, item)

    with patch.object(server, 'cloud_packet', delayed), sync_playwright() as p:
        browser = p.chromium.launch(args=['--no-sandbox', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        page.set_default_timeout(7000)
        errors, paths = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: paths.append(request.url))
        page.goto(url)
        expect(page.locator('#compare-status')).to_have_text('同帧显示 · #1')
        expect(page.locator('#cloud-frame')).to_have_text('推理帧 #1')
        expect(page.locator('#average-inference-time')).to_have_text('0.100 s')
        expect(page.locator('#latest-inference-time')).to_have_text('0.100 s')
        expect(page.locator('#inference-samples')).to_have_text('本次服务 · 1 次')
        assert not any(path.endswith('/timeline.js') for path in paths)
        assert '/api/live.mjpg' not in ' '.join(paths)
        assert not any(path.endswith('/rgb.jpg') for path in paths)
        page.evaluate("""() => {
          window.mixed = [];
          new MutationObserver(() => {
            const seq = document.querySelector('#result').dataset.sequence;
            const rgb = document.querySelector('#live');
            const cloud = document.querySelector('#cloud-frame').textContent;
            if (seq && document.querySelector('[data-compare=sync]').classList.contains('active')
                && !rgb.hidden && (rgb.dataset.sequence !== seq || (cloud && !cloud.endsWith('#' + seq)))) {
              window.mixed.push([seq, rgb.dataset.sequence, cloud]);
            }
          }).observe(document.querySelector('.workspace'), {childList:true,subtree:true});
        }""")
        receive(app, 2)
        publish(app)
        assert fetching.wait(4)
        for sequence in range(3, 6):
            receive(app, sequence)
            publish(app)
        page.wait_for_timeout(450)
        assert page.locator('#result').get_attribute('data-sequence') == '1'
        release.set()
        expect(page.locator('#compare-status')).to_have_text('同帧显示 · #5')
        expect(page.locator('#cloud-frame')).to_have_text('推理帧 #5')
        assert not any('/api/result/3/' in path or '/api/result/4/' in path for path in paths)
        expect(page.locator('#average-inference-time')).to_have_text('0.300 s')
        expect(page.locator('#latest-inference-time')).to_have_text('0.500 s')
        expect(page.locator('#latest-inference-source')).to_have_text('自动推理 · #5')
        page.click('[data-compare=live]')
        receive(app, 6)
        expect(page.locator('#live-frame')).to_have_text('实时帧 #6')
        expect(page.locator('#result-frame')).to_have_text('输入帧 #5')
        expect(page.locator('#inference-samples')).to_have_text('本次服务 · 5 次')
        page.click('[data-cloud=live]')
        expect(page.locator('#cloud-frame')).to_have_text('实时帧 #6')
        page.click('[data-compare=sync]')
        expect(page.locator('#cloud-frame')).to_have_text('推理帧 #5')
        page.click('#cloud-panel summary')
        page.click('[data-view=mask_url]')
        expect(page.locator('#compare-status')).to_have_text('同帧显示 · #5')
        page.wait_for_timeout(300)
        assert any(path.endswith('/5/mask.png') for path in paths)
        assert not page.evaluate('window.mixed'), page.evaluate('window.mixed')
        for selector in ('#capture-time','#inference-time','#network-time','#browser-time'):
            expect(page.locator(selector)).to_contain_text('ms')
        page.set_viewport_size(dict(width=390,height=844))
        assert page.evaluate("""() => [...document.querySelectorAll('.inference-times, .inference-times .panel')]
                                .every(el => el.scrollWidth <= el.clientWidth)""")
        page.reload()
        expect(page.locator('#inference-samples')).to_have_text('本次服务 · 5 次')
        expect(page.locator('#average-inference-time')).to_have_text('0.300 s')
        expect(page.locator('#latest-inference-time')).to_have_text('0.500 s')
        assert not errors, errors
        browser.close()
        print('同帧、慢点云、跳帧、平均与最新推理时长、页面刷新、实时 RGB 与点云同步、切回、掩膜和手机布局通过')


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        app = runtime(Path(tmp))
        app.source = "realman-head-rgbd"
        app.running = True
        receive(app, 1)
        publish(app)
        http = server.make_server(app)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            url = f'http://127.0.0.1:{http.server_port}'
            with urlopen(url + '/api/live.jpg') as r:
                assert r.headers['X-Frame-Sequence'] == "1" and r.read() == app.frame.jpeg
            with urlopen(url + '/api/live.jpg?after=1') as r:
                assert r.status == 204
            check_page(app, url)
        finally:
            http.shutdown()
            http.server_close()
            app.close()
