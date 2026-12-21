'use strict';

// One in-flight request group per display. While busy, status polling only
// replaces the target; intermediate frames never enter a download queue.
window.frameViewer = (() => {
  const el = id => document.getElementById(id);
  const text = (id, value) => { el(id).textContent = value; };
  const cloud = window.pointCloud;
  const result = {}, live = {};
  let state, epoch, view = 'overlay_url', paired = true;
  const ms = value => value == null ? '—' : Math.round(value) + ' ms';
  const age = lane => performance.now() - lane.origin;
  const seconds = value => (value / 1000).toFixed(2) + ' s';
  const nextPaint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

  function resetRequest(lane) {
    if (lane.request && !lane.displayed) lane.key = null;
    lane.request?.abort();
    lane.request = null;
    lane.error = '';
  }
  function hideRGB() {
    el('live').hidden = true;
    el('live-placeholder').hidden = false;
    text('live-frame', '等待画面');
    text('jpeg-size', '—');
    live.sequence = null;
  }
  function reset() {
    resetRequest(result);
    resetRequest(live);
    result.key = result.id = result.sequence = result.displayed = null;
    hideRGB();
    for (const id of ['capture-time','inference-time','preview-time','network-time','browser-time','first-paint','result-age']) {
      text(id, '—');
    }
    text('timing-frame', '当前结果');
    cloud.clear('等待同帧点云…');
    cloud.reset();
    window.frameTimeline.reset();
  }

  function setMode(sync) {
    if (paired === sync) return;
    paired = sync;
    if (paired) cloud.select('result');
    resetRequest(live);
    resetRequest(result);
    hideRGB();
    result.key = null;
    for (const b of document.querySelectorAll('[data-compare]')) {
      const active = (b.dataset.compare === 'sync') === paired;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active);
    }
    text('rgb-title', paired ? '推理输入 RGB' : '实时 RGB');
    text('rgb-note', paired ? '与右侧结果使用同一帧' : '按需获取最新帧');
    text('live-placeholder', paired ? '等待同帧结果，可切换到实时预览' : '等待最新 RGB…');
    el('compare-status').classList.toggle('independent', !paired);
    refresh();
  }
  for (const b of document.querySelectorAll('[data-compare]')) b.onclick = () => setMode(b.dataset.compare === 'sync');

  function describe() {
    if (!state) return;
    const left = live.sequence, right = result.sequence;
    if (paired) {
      text('compare-status', left && left === right ? '同帧显示 · #' + right : '等待同帧结果');
    } else {
      const gap = left && right ? ' · 左侧' + (left === right ? '与结果同帧' :
        (left > right ? '领先 ' : '落后 ') + Math.abs(left - right) + ' 帧') : '';
      text('compare-status', '左右独立更新' + gap);
      if (left) text('rgb-note', '实时帧距现在约 ' + seconds(age(live)));
    }
    if (result.sequence) text('result-age', seconds(age(result)));
    const errors = [result.error, live.error].filter(Boolean);
    text('frame-error', errors.join(' · '));
    el('frame-error').hidden = !errors.length;
    window.frameTimeline.update(state, result, live, paired);
  }

  async function read(url, signal, session, expected) {
    const start = performance.now();
    const response = await fetch(url, {signal, cache: 'no-store'});
    const headerAt = performance.now();
    if (response.status === 204) return null;
    if (!response.ok) throw new Error((await response.json()).error || '读取图像失败');
    const headers = response.headers;
    const sequence = Number(headers.get('X-Frame-Sequence'));
    if (headers.get('X-Session') !== session || (expected && sequence !== expected)) {
      throw new Error('画面已切换，正在重新获取');
    }
    const data = await response.arrayBuffer();
    const end = performance.now();
    const processing = Number(headers.get('X-Processing-Ms'));
    const capture = headers.has('X-Capture-Ms') ? Number(headers.get('X-Capture-Ms')) : null;
    // Both clocks are monotonic durations. Estimate one-way header transit
    // from the round trip, without subtracting wall clocks on different hosts.
    const transit = Math.max(0, headerAt - start - processing) / 2;
    const elapsed = Number(headers.get('X-Frame-Age-Ms')) + transit;
    return {data, sequence, type: headers.get('Content-Type'), capture, end,
      received: headerAt - elapsed, network: Math.max(0, end - start - processing)};
  }

  async function image(blob, id, sequence) {
    const img = new Image();
    const url = URL.createObjectURL(blob);
    try {
      img.src = url;
      img.id = id;
      img.alt = el(id).alt;
      img.dataset.sequence = sequence;
      await img.decode();
      return img;
    } finally { URL.revokeObjectURL(url); }
  }

  function presentRGB(img, sequence, bytes) {
    el('live').replaceWith(img);
    el('live-placeholder').hidden = true;
    live.sequence = sequence;
    text('live-frame', (paired ? '输入帧 #' : '实时帧 #') + sequence);
    text('jpeg-size', Math.round(bytes / 1000) + ' KB');
  }

  async function load(lane, item, withCloud, key) {
    const controller = new AbortController();
    const {signal} = controller;
    const session = state.session, displayEpoch = epoch;
    const timeout = setTimeout(() => controller.abort(), 15000);
    lane.request = controller;
    try {
      const fetchOnce = url => read(url, signal, session, item?.sequence);
      const needRGB = !item || paired || view === 'rgb_url';
      const preview = item && view !== 'rgb_url' ? fetchOnce(item[view]) : null;
      // The cloud packet already contains the original RGB JPEG, depth,
      // intrinsics and labels. Do not send the same JPEG a second time.
      const after = '?after=' + (live.sequence || 0);
      const url = item ? item.rgb_url : '/api/live.jpg' + after;
      const cloudUrl = item ? item.cloud_url : '/api/live/cloud.bin' + after;
      const frame = withCloud ? fetchOnce(cloudUrl) : needRGB ? fetchOnce(url) : null;
      const [picture, input] = await Promise.all([preview, frame]);
      if (signal.aborted || (!picture && !input)) return;
      const timing = picture && (!input || picture.end > input.end) ? picture : input;
      const seq = timing.sequence;
      const points = withCloud ? await cloud.decode(input.data) : null;
      if (points && points.info.sequence !== seq) throw new Error('点云与图像帧号不一致');
      const rgb = points?.image || (input && new Blob([input.data], {type: input.type}));
      const output = picture ? new Blob([picture.data], {type: picture.type}) : rgb;
      const [left, right] = await Promise.all([
        (!item || paired) && image(rgb, 'live', seq),
        item && image(output, 'result', seq)
      ]);
      if (signal.aborted || document.hidden) return;

      // No await between commits. A repaint can only see the complete group.
      if (points) cloud.present(points);
      if (left) presentRGB(left, seq, rgb.size);
      if (right) {
        el('result').replaceWith(right);
        lane.key = key;
        lane.sequence = seq;
        window.frameViewer.onResult(item);
      }
      lane.error = '';
      // Switching result views must not move the original first-paint marker.
      if (item && item.id === lane.id && lane.displayed) return;
      lane.origin = timing.received - (timing.capture || 0);
      if (item) {
        lane.id = item.id;
        lane.started = timing.received + item.inference_start_seconds * 1000;
        lane.ready = timing.received + item.latency_seconds * 1000;
        lane.displayed = null;
        text('timing-frame', '结果 #' + seq);
        text('capture-time', ms(timing.capture));
        text('inference-time', ms(item.seconds * 1000));
        text('preview-time', ms(item.preview_seconds * 1000));
        text('network-time', ms(timing.network));
        text('browser-time', '—');
        text('first-paint', '—');
        text('timing-note', (timing.capture == null ? '未提供采集时间，帧龄从服务收到图像起算。' :
          '采集从相机时间戳算到 RGB-D 打包。') +
          '首显估计含等待推理、传输、解码与绘制。网络往返按最后传完的请求估算。显示帧率只统计新结果。');
      }
      describe();
      await nextPaint();
      if (signal.aborted || !item) return;
      lane.displayed = performance.now();
      text('first-paint', seconds(age(lane)));
      text('browser-time', ms(performance.now() - timing.end));
      window.frameViewer.onPaint(item, displayEpoch);
    } catch (error) {
      if (lane.request === controller) {
        lane.error = (signal.aborted ? '图像传输超时，正在重试' : error.message) +
          (withCloud ? '。可折叠点云窗口，只加载图像。' : '');
        controller.abort();
        describe();
      }
    } finally {
      clearTimeout(timeout);
      if (lane.request === controller) {
        lane.request = null;
        if (!lane.error) refresh();
      }
    }
  }

  function refresh() {
    if (!state || document.hidden) return;
    const {camera, result: item} = state;
    if (!paired && !live.request && camera.connected && camera.sequence > (live.sequence || 0)) {
      void load(live, null, cloud.wants('live'));
    }
    if (!result.request && item) {
      const withCloud = !!item.cloud_url && cloud.wants('result');
      const key = [item.id, view, paired, withCloud].join('/');
      if (result.key !== key) void load(result, item, withCloud, key);
    }
    describe();
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      resetRequest(live);
      resetRequest(result);
    } else refresh();
  });
  return {
    update(data, nextView, displayEpoch) {
      if (!state || state.session !== data.session || state.revision !== data.revision || (state.result && !data.result)) reset();
      state = data;
      epoch = displayEpoch;
      el('cloud-panel').hidden = data.camera.source !== 'realman-head-rgbd';
      if (nextView !== view) resetRequest(result);
      view = nextView;
      refresh();
    },
    cloudChanged(source) {
      resetRequest(live);
      resetRequest(result);
      if (source === 'live' && paired) setMode(false);
      if (cloud.wants('live')) hideRGB();
      result.key = null;
      refresh();
    }
  };
})();
