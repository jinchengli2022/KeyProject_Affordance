'use strict';

// Fetch the pinned input first. Neither a later API call nor a slow cloud
// download can replace or delay this query's RGB.
window.frameViewer = (() => {
  const el = id => document.getElementById(id);
  const text = (id, value) => { el(id).textContent = value; };
  const cloud = window.pointCloud;
  const ms = value => value == null ? '—' : Math.round(value) + ' ms';
  const nextPaint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  let state, view, displayed, inputReady = false;
  const input = {}, output = {}, points = {};

  function cancel(lane) {
    lane.controller?.abort();
    lane.controller = null;
    lane.done = false;
    lane.error = '';
  }

  function errors() {
    const message = [input.error, output.error, points.error].filter(Boolean).join(' · ');
    text('frame-error', message);
    el('frame-error').hidden = !message;
  }

  function reset() {
    for (const lane of [input, output, points]) cancel(lane);
    inputReady = displayed = false;
    el('live').hidden = true;
    el('live-placeholder').hidden = false;
    text('live-frame', '等待画面');
    text('jpeg-size', '—');
    text('timing-frame', '当前结果');
    for (const id of ['capture-time','inference-time','preview-time','network-time','browser-time','first-paint']) {
      text(id, '—');
    }
    cloud.clear('等待推理结果…');
    cloud.reset();
    errors();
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

  async function load(lane, item, url) {
    if (lane.controller || lane.done) return;
    const controller = new AbortController();
    lane.controller = controller;
    const {signal} = controller;
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      const seq = item.sequence;
      const packet = await read(url, signal, state.session, seq);
      if (lane === points) {
        const decoded = await cloud.decode(packet.data);
        if (signal.aborted) return;
        if (decoded.info.sequence !== seq) throw new Error('点云与图像帧号不一致');
        cloud.present(decoded);
      } else {
        const isInput = lane === input;
        const id = isInput ? 'live' : 'result';
        const blob = new Blob([packet.data], {type: packet.type});
        const img = await image(blob, id, seq);
        if (signal.aborted) return;
        el(id).replaceWith(img);
        if (isInput) {
          el('live-placeholder').hidden = true;
          text('live-frame', '输入帧 #' + seq);
          text('jpeg-size', Math.round(blob.size / 1024) + ' KB');
          text('timing-frame', '第 ' + seq + ' 帧');
          text('capture-time', ms(packet.capture));
          await nextPaint();
          if (signal.aborted) return;
          inputReady = true;
        } else {
          window.frameViewer.onResult(item);
          text('inference-time', ms(item.seconds * 1000));
          text('preview-time', ms(item.preview_seconds * 1000));
          if (!displayed) {
            await nextPaint();
            if (signal.aborted) return;
            displayed = true;
            text('network-time', ms(packet.network));
            text('browser-time', ms(performance.now() - packet.end));
            text('first-paint', ms(performance.now() - packet.received + (packet.capture || 0)));
          }
        }
      }
      lane.done = true;
      lane.error = '';
    } catch (e) {
      if (lane.controller === controller) lane.error = signal.aborted ? '图像读取超时，正在重试' : e.message;
    } finally {
      clearTimeout(timer);
      if (lane.controller === controller) {
        lane.controller = null;
        errors();
        if (lane.done) refresh();
      }
    }
  }

  function refresh() {
    if (!state?.input || document.hidden) return;
    const item = state.result;
    if (!inputReady) {
      void load(input, state.input, state.input.rgb_url);
      return;
    }
    if (!item || item.sequence !== state.input.sequence) return;
    void load(output, item, item[view]);
    if (item.cloud_url && cloud.wants()) void load(points, item, item.cloud_url);
  }

  document.addEventListener('visibilitychange', refresh);
  return {
    update(data, nextView) {
      if (!state || data.session !== state.session || data.revision !== state.revision ||
          data.input?.sequence !== state.input?.sequence) reset();
      if (view !== nextView) cancel(output);
      state = data;
      view = nextView;
      el('cloud-panel').hidden = data.camera.source !== 'realman-head-rgbd';
      refresh();
    },
    cloudChanged() {
      cancel(points);
      refresh();
    }
  };
})();
