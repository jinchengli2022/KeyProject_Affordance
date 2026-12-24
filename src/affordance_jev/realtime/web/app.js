'use strict';
const $ = id => document.getElementById(id);
const promptFields = [...document.querySelectorAll('[data-prompt]')].map(el => el.id);
let status = null, defaults = null, initialized = false, dirty = false;
let shown = null, view = 'overlay_url';
let displayActive = false, displayStarted = 0, displayTimes = [], displayCount = 0, displayLastId = null, displayEpoch = 0;
let applying = false, detailsId = null;
let recordingPending = false;
function resetDisplayStats(active) {
  displayActive = active;
  displayStarted = performance.now();
  displayTimes = []; displayCount = 0; displayLastId = shown?.id; displayEpoch++;
}
function renderDisplayStats() {
  const now = performance.now();
  displayTimes = displayTimes.filter(t => t > now - 10000);
  const seconds = Math.min(10, (now - displayStarted) / 1000);
  text('display-fps', displayActive ? `${(seconds > 0 ? displayTimes.length / seconds : 0).toFixed(2)} FPS` : '—');
  text('display-count', document.hidden ? '页面在后台' : !displayActive ? '自动推理未开启' : `近 10 秒 · 本页 ${displayCount} 帧`);
}
function text(id, value) { $(id).textContent = value; }
function state(id, online) { $(id).className = `dot ${online ? 'online' : 'offline'}`; }
function notice(value) { text('notice', value); $('notice').hidden = !value; }
function markDirty(value = true) {
  dirty = value;
  text('dirty-state', value ? '有未应用的修改' : '设置已应用');
  document.querySelectorAll('.apply-settings').forEach(b => { b.disabled = !initialized || applying; });
  $('direct-object').disabled = !initialized || applying || !defaults?.supports_direct_object;
  $('fridge-door-preset').disabled = $('direct-object').disabled;
}
function fill(settings) {
  for (const key of ['object', 'action']) $(key).value = settings[key];
  $('direct-object').checked = !!settings.direct_object;
  for (const key of promptFields) $(key).value = settings.prompts[key];
  $('preset').value = defaults.presets[settings.action]?.definition === settings.definition ? settings.action : '';
  initialized = true;
  markDirty(false);
}
function settingsFromForm() {
  const settings = {definition: "", prompts: {}};
  for (const key of ['object', 'action']) settings[key] = $(key).value.trim();
  if (defaults?.supports_direct_object) settings.direct_object = $('direct-object').checked;
  for (const key of promptFields) settings.prompts[key] = $(key).value;
  return settings;
}
async function post(path, data) {
  const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}
async function control(command) {
  try { render(await post('/api/control', command)); notice(''); }
  catch (error) { notice(error.message); }
}
async function apply(mode) {
  if (applying) return;
  const sent = settingsFromForm();
  applying = true;
  markDirty(dirty);
  try {
    const data = await post('/api/control', {settings: sent, mode});
    // Do not replace further edits typed while the HTTP request was in flight.
    if (JSON.stringify(settingsFromForm()) === JSON.stringify(sent)) fill(data.settings);
    render(data);
    notice(mode === 'once' ? '' : '设置已应用。');
  } catch (error) {
    $('direct-object').checked = !!status?.settings.direct_object;
    notice(error.message);
  }
  finally { applying = false; markDirty(dirty); }
}
function clearResult() {
  shown = null;
  $('result').hidden = true; $('result-badge').hidden = true; $('result-placeholder').hidden = false;
  $('save').disabled = true; $('load-details').disabled = true; $('download-mask').hidden = true;
  $('download-depth').hidden = true;
  $('instance-downloads').hidden = true;
  text('result-frame', '尚无结果'); text('inference-time', '—'); text('result-age', '—');
  text('result-description', '等待当前设置的识别结果。');
  text('result-details', '尚无结果');
}
window.frameViewer.onResult = result => {
  shown = result;
  $('result-placeholder').hidden = true; $('result-badge').hidden = false;
  text('result-frame', `输入帧 #${result.sequence}`);
  const direct = result.result_mode.endsWith('_direct');
  document.querySelector('.legend').hidden = direct;
  $('download-mask').href = result.mask_url; $('download-mask').hidden = false;
  text('download-mask', direct ? '下载合并掩膜' : '下载功能掩膜');
  $('instance-downloads').hidden = !direct;
  if (direct) {
    text('result-description', `${result.object} · ${result.instances.length} 个物体实例 · 按图像从上到下编号`);
    $('instance-downloads').replaceChildren(...result.instances.map(instance => {
      const link = document.createElement('a');
      link.className = 'button secondary'; link.href = instance.url; link.download = instance.file;
      link.textContent = `下载 #${instance.id} 掩膜`;
      return link;
    }));
  } else {
    text('legend-action', result.action);
    document.querySelector('.legend i').style.backgroundColor = `rgb(${(result.function_color_rgb || [255, 60, 40]).join(',')})`;
    text('result-description', `${result.object} / ${result.action} · ${result.mask_pixels.toLocaleString()} px · 选中 ${result.selected_parts}/${result.part_candidates} 个部件`);
  }
  $('download-depth').hidden = !result.depth_url;
  if (result.depth_url) $('download-depth').href = result.depth_url;
  $('save').disabled = false; $('load-details').disabled = false;
};
window.frameViewer.onPaint = (result, epoch) => {
  if (epoch === displayEpoch && displayActive && !document.hidden && !result.error && displayLastId !== result.id) {
    displayTimes.push(performance.now());
    displayCount++;
    displayLastId = result.id;
    renderDisplayStats();
  }
};
const triggerNames = {web: '网页手动', api: 'API', auto: '自动推理'};
function renderInferenceTiming(timing) {
  const latest = timing?.latest;
  const seconds = value => value == null ? '—' : value.toFixed(3) + ' s';
  text('average-inference-time', seconds(timing?.average_seconds));
  text('inference-samples', timing ? `本次服务 · ${timing.count} 次` : '服务连接中断');
  text('latest-inference-time', seconds(latest?.seconds));
  text('latest-inference-source', latest ? `${triggerNames[latest.trigger]} · #${latest.sequence}` :
    timing ? '等待首次推理' : '服务连接中断');
}
function render(data) {
  if (status && data.session !== status.session) status = null;
  if (!recordingPending) {
    $('record').checked = !!data.recording?.enabled;
    $('record').disabled = false;
  }
  const recording = data.recording;
  text('record-status', recording?.enabled ? `已另存 ${recording.saved} 次手动或 API 查询 · ${recording.directory}` :
    '网页手动和 API 查询会进入历史，自动推理仅实时显示。');
  if (status && data.revision < status.revision) return;
  if (data.history_key && status?.history_key !== data.history_key) window.refreshRecentQueries?.();
  const oldRevision = status?.revision;
  const direct = !!data.settings.direct_object;
  const foreground = data.model.foreground;
  if (oldRevision !== data.revision) {
    clearResult();
    if (direct !== status?.settings.direct_object) selectView('overlay_url');
    $('action-fields').hidden = direct;
    $('prompt-section').hidden = direct;
    text('result-title', direct ? `物体直出结果 · ${foreground}` : '功能区域结果');
    text('cloud-filter-label', direct ? '仅显示物体实例' : '仅显示可供性区域');
    text('model-description', direct ? foreground : `${foreground}、PartGLEE、Valen-4B`);
    text('pipeline-description', direct ? `${foreground} 按目标物体名称直接输出各个实例。`
      : `${foreground} 定位目标物体，PartGLEE 分割部件，Valen-4B 判断哪些部件执行指定操作。`);
    text('pipeline-inputs', direct ? '输入物体名称，查看每个检出实例的掩膜。'
      : '按原图尺寸合并选中的部件。未找到目标时输出空 mask。');
    document.querySelector('[data-view="foreground_url"]').hidden = direct;
    document.querySelector('[data-view="overlay_url"]').textContent = direct ? '物体实例叠加' : '功能叠加';
    document.querySelector('.legend').hidden = direct;
  }
  const active = data.running && !document.hidden;
  if (active !== displayActive || oldRevision !== data.revision ||
      data.auto_inference?.completed < status?.auto_inference?.completed) resetDisplayStats(active);
  status = data;
  renderDisplayStats();
  if (defaults && (!initialized || (!dirty && oldRevision !== data.revision))) fill(data.settings);
  const camera = data.camera, model = data.model, result = data.result;
  const robot = camera.source === 'realman-head-rgbd';
  text('source-title', robot ? 'RealMan 头部相机' : camera.source === 'image' ? '本地 RGB 图像' : 'RGB 相机');
  text('serial-label', robot ? '光学坐标系' : '序列号');
  state('camera-dot', camera.connected); state('model-dot', model.state === 'ready');
  const cameraState = {
    standby: '按需待命',
    waiting: camera.request === 'rgb' ? '正在取 RGB' : '正在取 RGB-D',
    timeout: camera.timeout === 'rgb' ? 'RGB 取帧超时' : 'RGB-D 配对超时',
    online: camera.has_depth ? '已收到 RGB-D' : '已收到 RGB 预览',
    error: '相机订阅异常'
  };
  text('camera-status', camera.on_demand ? cameraState[camera.state] :
    camera.connected ? (camera.source === 'image' ? '本地 RGB 检查模式' : '相机已连接') : '等待相机 / 连接中断');
  text('model-status', model.state === 'error' ? '模型加载失败' : model.message);
  text('fps', `${camera.fps.toFixed(1)} FPS`); text('bandwidth', `${camera.mbps.toFixed(2)} Mbps`);
  renderInferenceTiming(data.inference_timing);
  const auto = data.auto_inference;
  text('inference-fps', data.running && auto ? `${auto.fps.toFixed(2)} FPS` : '—');
  text('inference-count', !auto ? '重启服务以启用统计' : !data.running ? '自动推理未开启' :
    !auto.elapsed_seconds ? '等待开始推理' : `近 ${auto.window_seconds} 秒 · 本轮 ${auto.completed} 帧`);
  if (camera.device) {
    text('device-name', camera.device.name);
    text('serial', robot ? camera.device.color_info.frame_id : camera.device.serial);
    text('resolution', `${camera.device.width} × ${camera.device.height}`);
  }
  text('task-title', direct ? `${data.settings.object} · ${foreground} 直出` : `${data.settings.object} / ${data.settings.action}`);
  text('run', data.running ? '暂停自动推理' : '开始自动推理');
  $('run').disabled = model.state === 'error';
  $('once').disabled = model.state !== 'ready' || (!camera.connected && !camera.on_demand) ||
    applying || data.busy?.trigger === 'web' || data.pending_once;
  let task = data.running ? '自动推理 · 每次读取最新帧' : '自动推理已暂停 · 可切换实时预览';
  if (model.state === 'loading') task = model.message;
  else if (model.state === 'error') task = '请检查页面错误及运行日志';
  else if (data.pending_once) task = '网页手动查询 · 等待取帧或推理';
  else if (data.busy) {
    const source = triggerNames[data.busy.trigger];
    task = `${source} · 帧 #${data.busy.sequence} · ${data.busy.elapsed_seconds.toFixed(1)} s`;
  }
  else if (camera.on_demand && camera.state === 'standby') task = '相机按需取帧 · 点击单次推理或打开实时预览';
  else if (camera.on_demand && !camera.connected) task = cameraState[camera.state];
  else if (!camera.connected) task = '等待相机恢复后再读取新帧';
  else if (camera.source === 'image' && result) task = '本地图片检查完成；可修改设置或点击单次推理';
  text('task-status', task);
  if (!result && shown) clearResult();
  window.frameViewer.update(data, view, displayEpoch);
  const errors = [model.error, camera.error, result?.error, recording?.error, data.history_error].filter(Boolean);
  text('error', errors.join('\n')); $('error').hidden = !errors.length;
}
document.querySelectorAll('.apply-settings').forEach(b => { b.onclick = () => apply(); });
$('fridge-door-preset').onclick = event => {
  $('object').value = event.currentTarget.value;
  $('direct-object').checked = true;
  markDirty();
  void apply();
};
$('direct-object').onchange = () => {
  if (!$('direct-object').checked && !$('action').value.trim()) $('action').value = defaults.action;
  markDirty();
  void apply();
};
for (const id of ['object', 'action', ...promptFields]) {
  $(id).addEventListener('input', () => markDirty());
}
$('preset').onchange = () => {
  const key = $('preset').value;
  if (defaults.presets[key]) {
    $('action').value = key;
  }
  markDirty();
};
$('reset-prompts').onclick = () => {
  for (const key of promptFields) $(key).value = defaults.prompts[key];
  markDirty(); notice('已恢复默认模板，点击“应用设置”后生效。');
};
$('run').onclick = () => control({mode: status?.running ? 'pause' : 'run'});
$('once').onclick = () => apply('once');
$('record').onchange = async () => {
  const enabled = $('record').checked;
  recordingPending = true;
  $('record').disabled = true;
  try {
    const data = await post('/api/control', {recording: enabled});
    render(data);
    notice(enabled ? '将另存网页手动与 API 查询，自动推理不归档。' : '已停止另存文件，查询历史仍保留。');
  } catch (error) { notice(error.message); $('record').checked = !!status?.recording?.enabled; }
  finally { recordingPending = false; $('record').disabled = false; }
};
function selectView(next) {
  view = next;
  document.querySelectorAll('[data-view]').forEach(button => button.classList.toggle('active', button.dataset.view === view));
}
document.querySelectorAll('[data-view]').forEach(button => {
  button.onclick = () => {
    selectView(button.dataset.view);
    if (status) window.frameViewer.update(status, view, displayEpoch);
  };
});
$('save').onclick = async () => {
  if (!shown) return;
  const id = shown.id;
  $('save').disabled = true;
  try { const saved = await post('/api/save', {id}); notice(`已保存：${saved.path}`); }
  catch (error) { notice(error.message); }
  finally { $('save').disabled = !shown; }
};
$('load-details').onclick = async () => {
  if (!shown) return;
  const item = shown;
  try {
    const response = await fetch(item.details_url, {cache: 'no-store'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    if (shown?.revision !== item.revision) return;
    detailsId = item.id;
    text('result-details', JSON.stringify({
      result_id: detailsId, result_mode: data.result.result_mode, object: data.settings.object, action: data.result.action,
      definition: data.settings.definition, timing: data.timing, forward_calls: data.forward_calls,
      foreground_decisions: data.foreground_decisions, function_decisions: data.function_decisions,
      instances: data.instances,
      branch_selection: data.branch_selection,
      actual_requests: data.requests,
    }, null, 2));
  } catch (error) { notice(error.message); }
};
document.addEventListener('visibilitychange', () => {
  resetDisplayStats(!!status?.running && !document.hidden);
  renderDisplayStats();
});
let logLines = [], logTimer;
function filterLogs() {
  const term = $('log-search').value.trim().toLowerCase();
  const lines = logLines.filter(line => line.toLowerCase().includes(term));
  const output = $('log-output');
  const atEnd = output.scrollHeight - output.scrollTop <= output.clientHeight + 5;
  const content = lines.join('\n') || (term ? '没有匹配的日志' : '等待日志…');
  if (output.textContent !== content) {
    output.textContent = content;
    if (atEnd) output.scrollTop = output.scrollHeight;
  }
  text('log-count', `${lines.length} / ${logLines.length} 条`);
  $('copy-log').disabled = !lines.length;
}
$('log-search').oninput = filterLogs;
async function refreshLogs() {
  try {
    const response = await fetch('/api/logs', {cache: 'no-store'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    logLines = (await response.json()).lines;
    filterLogs();
  } catch (error) { text('log-notice', error.message); }
}
$('open-logs').onclick = () => {
  $('logs').showModal();
  text('log-notice', '');
  void refreshLogs();
  logTimer = setInterval(refreshLogs, 1500);
};
$('logs').onclose = () => clearInterval(logTimer);
$('copy-log').onclick = async () => {
  try {
    const content = $('log-output').textContent;
    const written = await navigator.clipboard?.writeText(content).then(() => true, () => false);
    if (!written) {
      const field = document.createElement('textarea');
      field.value = content;
      field.style.position = 'fixed';
      field.style.opacity = '0';
      document.body.appendChild(field);
      field.select();
      const copied = document.execCommand('copy');
      field.remove();
      if (!copied) throw new Error('请选中日志文本后复制');
    }
    text('log-notice', '已复制当前显示的日志');
  } catch (error) {
    text('log-notice', error.message);
  }
};
async function poll() {
  const started = performance.now();
  let connected = false;
  try {
    if (!defaults) {
      const response = await fetch('/api/defaults', {cache: 'no-store'});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      defaults = await response.json();
      for (const [value, preset] of Object.entries(defaults.presets)) {
        const option = document.createElement('option');
        option.value = value; option.textContent = preset.label; $('preset').appendChild(option);
      }
      $('reset-prompts').disabled = false;
    }
    const response = await fetch('/api/status', {cache: 'no-store'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json());
    connected = true;
  } catch (error) {
    text('model-status', '网页服务连接中断'); state('model-dot', false); state('camera-dot', false);
    renderInferenceTiming(null);
    text('inference-fps', '—'); text('inference-count', '服务连接中断');
    resetDisplayStats(false); renderDisplayStats(); text('display-count', '服务连接中断');
    text('error', error.message); $('error').hidden = false;
    $('run').disabled = true; $('once').disabled = true;
    $('record').disabled = true;
  }
  // A 500 ms status interval capped result delivery below 2 FPS.
  // Poll serially at up to 10 Hz while running; slow down when idle/offline.
  const interval = connected && !document.hidden && (status?.running || status?.busy || status?.pending_once) ? 100 : 500;
  setTimeout(poll, Math.max(0, interval - (performance.now() - started)));
}
poll();
