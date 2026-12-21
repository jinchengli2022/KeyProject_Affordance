'use strict';

// Place each frame on the browser's performance clock using measured durations.
// Never compare the robot's wall clock with the browser's wall clock.
window.frameTimeline = (() => {
  const el = id => document.getElementById(id);
  const freeze = el('freeze-timeline');
  const labels = [...el('timeline-ruler').querySelectorAll('span')];
  const rows = new Map();
  let frozen = false, latest;
  for (const [name, title] of [
    ['camera', '相机最新'], ['live', '左图采集'], ['input', '推理输入'],
    ['start', '开始推理'], ['ready', '结果就绪'], ['screen', '结果显示']
  ]) {
    const row = document.createElement('div');
    row.className = 'time-event ' + name;
    row.hidden = true;
    const label = document.createElement('span');
    const track = document.createElement('div');
    const span = document.createElement('i');
    const marker = document.createElement('b');
    const age = document.createElement('span');
    track.append(span, marker);
    row.append(label, track, age);
    rows.set(name, {row, label, title, span, marker, age});
    el('time-events').append(row);
  }
  function draw() {
    if (!latest || frozen || document.hidden) return;
    const {sample, result, live, paired} = latest;
    const camera = sample.camera;
    const now = performance.now();
    const events = new Map();
    // The same frame can arrive via status, live JPEG and result requests,
    // each with a different RTT. Anchor all copies to one capture instant.
    const latestSequence = Math.max(camera.sequence, live.sequence || 0, result.sequence || 0);
    function origin(sequence) {
      if (sequence === result.sequence) return result.origin;
      if (!paired && sequence === live.sequence) return live.origin;
      return sample.sampleAt - camera.received_age_seconds * 1000 - (camera.capture_ms || 0);
    }
    if (latestSequence) events.set('camera', [origin(latestSequence), latestSequence]);
    if (!paired && live.sequence) events.set('live', [origin(live.sequence), live.sequence]);
    if (result.sequence) {
      events.set('input', [result.origin, result.sequence]);
      events.set('start', [result.started, null, result.origin]);
      events.set('ready', [result.ready, null, result.started]);
      if (result.displayed) events.set('screen', [result.displayed, result.sequence, result.ready]);
    }
    const oldest = Math.max(1000, ...Array.from(events.values(), ([time]) => now - time));
    // Use stable 1, 2, 5, 10 ... second windows instead of stretching each sample.
    const unit = 10 ** Math.floor(Math.log10(oldest));
    const range = unit * [1, 2, 5, 10].find(n => n * unit >= oldest);
    const position = time => Math.max(0, Math.min(100, 100 - (now - time) * 100 / range));
    labels.forEach((label, i) => { label.textContent = '−' + range * (4 - i) / 4000 + ' s'; });
    for (const [name, {row, label, title, span, marker, age}] of rows) {
      const event = events.get(name);
      row.hidden = !event;
      if (!event) continue;
      const [time, seq, from] = event;
      const end = position(time);
      const start = from == null ? end : position(from);
      label.textContent = title + (seq ? ' #' + seq : '');
      span.style.left = start + '%';
      span.style.width = Math.max(0, end - start) + '%';
      marker.style.left = end + '%';
      age.textContent = (Math.max(0, now - time) / 1000).toFixed(2) + ' s';
      row.title = from == null ? label.textContent : title + ' · 上一节点至此约 ' + Math.round(time - from) + ' ms';
    }
    const distance = latestSequence - result.sequence;
    el('timeline-gap').textContent = !camera.connected ? '相机未连接' : !result.sequence ? '等待推理结果' :
      distance ? '结果比最新采集早 ' + distance + ' 帧' : '结果与最新采集同帧';
    el('timeline-clock').textContent = '现实时间 ' + new Date().toTimeString().slice(0, 8);
    el('timeline-note').textContent = (camera.capture_ms == null ?
      '此来源没有采集时间戳，起点按服务收到图像的时间估算。' :
      '采集点按相机时间戳估算，最右侧为浏览器当前时刻。') +
      '彩条依次表示采集与等待、推理至结果就绪、传输至页面显示。';
  }
  function setFrozen(value) {
    frozen = value;
    freeze.setAttribute('aria-pressed', value);
    freeze.textContent = value ? '继续时间轴' : '定格时间轴';
    el('timeline').classList.toggle('frozen', value);
    if (value) el('timeline-note').textContent = '时间轴已定格，显示的是定格时的快照。画面与推理继续更新。';
    else draw();
  }
  freeze.onclick = () => setFrozen(!frozen);
  return {
    update(sample, result, live, paired) {
      latest = {sample, result, live, paired};
      draw();
    },
    reset() { latest = null; setFrozen(false); }
  };
})();
