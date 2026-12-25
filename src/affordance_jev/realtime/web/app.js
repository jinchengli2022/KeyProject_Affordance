'use strict';
const $ = id => document.getElementById(id);
const promptFields = [...document.querySelectorAll('[data-prompt]')].map(el => el.id);
let status = null, defaults = null, initialized = false, dirty = false;
let shown = null, view = 'overlay_url';
let applying = false, detailsId = null;
let recordingPending = false, switchingCamera = false;
function text(id, value) { $(id).textContent = value; }
function state(id, online) { $(id).className = `dot ${online ? 'online' : 'offline'}`; }
function notice(value) { text('notice', value); $('notice').hidden = !value; }
function markDirty(value = true) {
  dirty = value;
  text('dirty-state', value ? '有未应用的修改' : '设置已应用');
  document.querySelectorAll('.apply-settings').forEach(b => { b.disabled = !initialized || applying; });
  $('direct-object').disabled = !initialized || applying || !defaults?.supports_direct_object;
  $('fridge-door-preset').disabled = $('direct-object').disabled;
  $('fridge-gap-preset').disabled = $('direct-object').disabled;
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
let taskClock = null;
function resetClock() {
  if (!taskClock) return;
  clearInterval(taskClock.interval);
  taskClock = null;
  text('task-elapsed', '');
}
function startClock(revision, elapsed = 0) {
  resetClock();
  const start = performance.now() - elapsed * 1000;
  const seconds = () => ((performance.now() - start) / 1000).toFixed(1);
  const tick = () => text('task-elapsed', ` · 已用 ${seconds()} s`);
  taskClock = {revision, seconds, interval: setInterval(tick, 100)};
  tick();
}
function renderTask({revision, model, busy, pending_once, input, result}) {
  // A poll from before the click can still carry the previous result.
  if (applying && taskClock?.revision > revision) return;
  if (taskClock && taskClock.revision !== revision) resetClock();
  const processing = busy?.trigger === 'web' && busy.sequence === input?.sequence && !result;
  const loading = !!result && !shown && !!taskClock;
  const active = model.state === 'ready' && (pending_once || processing || loading);
  if (active && !taskClock) startClock(revision, processing ? busy.elapsed_seconds : 0);
  if (!active && !shown) resetClock();
  let task = '点击单次推理获取新图像';
  if (model.state !== 'ready') task = model.message;
  else if (processing) task = `第 ${busy.sequence} 帧 · 正在推理`;
  else if (pending_once) task = input ? '输入已就绪，等待推理' : '正在获取输入图像…';
  else if (loading) task = `第 ${result.sequence} 帧 · 正在显示结果`;
  else if (busy?.trigger === 'api') task = `API 正在处理${status.camera.choices[busy.camera]}第 ${busy.sequence} 帧`;
  else if (result) task = `第 ${result.sequence} 帧 · 推理耗时 ${result.seconds.toFixed(3)} s`;
  $('task-elapsed').hidden = !active && busy?.trigger === 'api';
  if (!shown) text('result-placeholder', loading ? '正在显示结果…' : processing ? '正在推理…' :
    input && pending_once ? '等待推理…' : '等待识别结果');
  if ($('task-phase').textContent !== task) text('task-phase', task);
}
async function apply(mode) {
  if (applying) return;
  const sent = settingsFromForm();
  applying = true;
  if (mode === 'once') {
    $('once').disabled = true;
    text('task-phase', '正在获取输入图像…');
    $('task-elapsed').hidden = false;
    startClock(status.revision + 1);
  }
  markDirty(dirty);
  try {
    const data = await post('/api/control', {settings: sent, mode});
    // Do not replace further edits typed while the HTTP request was in flight.
    if (JSON.stringify(settingsFromForm()) === JSON.stringify(sent)) fill(data.settings);
    render(data);
    notice(mode === 'once' ? '' : '设置已应用。');
  } catch (error) {
    if (mode === 'once') resetClock();
    $('direct-object').checked = !!status?.settings.direct_object;
    notice(error.message);
  }
  finally { applying = false; markDirty(dirty); if (status) render(status); }
}
function clearResult() {
  shown = null;
  $('result').hidden = true; $('result-badge').hidden = true; $('result-placeholder').hidden = false;
  $('save').disabled = true; $('load-details').disabled = true; $('download-mask').hidden = true;
  $('download-depth').hidden = true;
  $('instance-downloads').hidden = true;
  text('result-frame', '尚无结果'); text('inference-time', '—');
  text('result-description', '等待当前设置的识别结果。');
  text('result-details', '尚无结果');
}
window.frameViewer.onResult = result => {
  shown = result;
  if (taskClock?.revision === result.revision && taskClock.interval) {
    clearInterval(taskClock.interval);
    taskClock.interval = null;
    text('task-elapsed', ` · 总用时 ${taskClock.seconds()} s`);
    renderTask(status);
  }
  $('result-placeholder').hidden = true; $('result-badge').hidden = false;
  text('result-frame', `结果帧 #${result.sequence}`);
  text('result-badge', `推理耗时 ${result.seconds.toFixed(3)} s`);
  const direct = result.result_mode.endsWith('_direct');
  document.querySelector('.legend').hidden = direct;
  $('download-mask').href = result.mask_url; $('download-mask').hidden = false;
  text('download-mask', result.gap_message ? '下载门缝掩膜' : direct ? '下载合并掩膜' : '下载功能掩膜');
  $('instance-downloads').hidden = !direct;
  if (direct) {
    text('result-description', result.gap_message ||
      `${result.object} · ${result.instances.length} 个物体实例 · 按图像从上到下编号`);
    $('instance-downloads').replaceChildren(...result.instances.map(instance => {
      const link = document.createElement('a');
      link.className = 'button secondary'; link.href = instance.url; link.download = instance.file;
      link.textContent = `下载 #${instance.id} 掩膜`;
      return link;
    }));
  } else {
    text('legend-action', result.action);
    document.querySelector('.legend i').style.backgroundColor = `rgb(${(result.function_color_rgb || [255, 60, 40]).join(',')})`;
    const detail = result.bottle_message || `选中 ${result.selected_parts}/${result.part_candidates} 个部件`;
    text('result-description', `${result.object} / ${result.action} · ${result.mask_pixels.toLocaleString()} px · ${detail}`);
  }
  $('download-depth').hidden = !result.depth_url;
  if (result.depth_url) $('download-depth').href = result.depth_url;
  $('save').disabled = false; $('load-details').disabled = false;
};
const triggerNames = {web: '网页手动', api: 'API'};
function renderInferenceTiming(timing) {
  const latest = timing?.latest;
  const seconds = value => value == null ? '—' : value.toFixed(3) + ' s';
  text('average-inference-time', seconds(timing?.average_seconds));
  text('inference-samples', timing ? `本次服务 · ${timing.count} 次` : '服务连接中断');
  text('latest-inference-time', seconds(latest?.seconds));
  text('latest-inference-source', latest ? `${triggerNames[latest.trigger]} · #${latest.sequence}` :
    timing ? '等待首次推理' : '服务连接中断');
}
async function switchCamera(camera) {
  if (camera === status.camera.id || switchingCamera) return;
  switchingCamera = true;
  render(status);
  try {
    render(await post('/api/control', {camera}));
    notice('');
  } catch (error) {
    notice(error.message);
  } finally {
    switchingCamera = false;
    render(status);
  }
}
function renderCamera(camera) {
  const group = $('camera-switch');
  group.hidden = $('camera-note').hidden = !camera.id;
  if (!camera.id) return;
  if (!group.childElementCount) {
    for (const [id, label] of Object.entries(camera.choices)) {
      const button = document.createElement('button');
      button.textContent = label;
      button.dataset.camera = id;
      button.onclick = () => switchCamera(id);
      group.appendChild(button);
    }
  }
  for (const button of group.children) {
    button.setAttribute('aria-pressed', button.dataset.camera === camera.id);
    button.disabled = switchingCamera || applying || camera.in_use;
  }
  text('camera-note', switchingCamera ? '正在切换相机…' : '仅用于网页手动推理，API 按物体选腕部相机');
}
function render(data) {
  if (status && data.session !== status.session) {
    resetClock();
    status = null;
  }
  if (!recordingPending) {
    $('record').checked = !!data.recording?.enabled;
    $('record').disabled = false;
  }
  const recording = data.recording;
  text('record-status', recording?.enabled ? `已另存 ${recording.saved} 次手动或 API 查询 · ${recording.directory}` :
    '网页手动和 API 查询均可在历史中查看。');
  if (status && (data.revision < status.revision || (data.revision === status.revision &&
      ((status.input && !data.input) || (status.result && !data.result))))) return;
  if (data.history_key && status?.history_key !== data.history_key) window.refreshRecentQueries?.();
  const oldRevision = status?.revision;
  const direct = !!data.settings.direct_object;
  const bottle = data.model.bottle_body;
  const gap = data.model.fridge_gap;
  const foreground = data.model.foreground;
  if (oldRevision !== data.revision) {
    clearResult();
    $('fridge-gap-preset').hidden = data.camera.id !== 'left_wrist' || defaults.foreground_selector.method !== 'sam3';
    if (direct !== status?.settings.direct_object) selectView('overlay_url');
    $('action-fields').hidden = direct;
    $('prompt-section').hidden = direct || bottle;
    text('result-title', direct ? `物体直出结果 · ${foreground}` : '功能区域结果');
    text('cloud-filter-label', direct ? '仅显示物体实例' : '仅显示可供性区域');
    text('model-description', direct || bottle ? foreground : `${foreground}、PartGLEE、Valen-4B`);
    text('pipeline-description', gap ? 'SAM 3 只保留左腕夹爪上方得分最高的一条门缝。'
      : bottle ? 'SAM 3 在同一帧中分割整瓶和瓶盖，从目标瓶中扣除匹配的瓶盖。'
      : direct ? `${foreground} 按目标物体名称直接输出各个实例。`
      : `${foreground} 定位目标物体，PartGLEE 分割部件，Valen-4B 判断哪些部件执行指定操作。`);
    text('pipeline-inputs', gap ? '请将白色冰箱门缝对准夹爪上方。未匹配时返回空掩膜和空点云。'
      : bottle ? '前景显示整瓶，功能区域显示瓶身。未匹配到瓶盖时返回空掩膜。'
      : direct ? '输入物体名称，查看每个检出实例的掩膜。'
      : '按原图尺寸合并选中的部件。未找到目标时输出空 mask。');
    document.querySelector('[data-view="foreground_url"]').hidden = direct;
    document.querySelector('[data-view="overlay_url"]').textContent = direct ? '物体实例叠加' : '功能叠加';
    document.querySelector('.legend').hidden = direct;
  }
  status = data;
  if (defaults && (!initialized || (!dirty && oldRevision !== data.revision))) fill(data.settings);
  const camera = data.camera, model = data.model, result = data.result;
  const robot = camera.source === 'realman-head-rgbd';
  renderCamera(camera);
  text('source-title', robot ? `RealMan ${camera.choices?.[camera.id] || '头部'}相机` : camera.source === 'image' ? '本地 RGB 图像' : 'RGB 相机');
  text('serial-label', robot ? '光学坐标系' : '序列号');
  if (camera.state === 'standby' || camera.state === 'waiting') $('camera-dot').className = 'dot';
  else state('camera-dot', camera.connected);
  state('model-dot', model.state === 'ready');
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
  renderInferenceTiming(data.inference_timing);
  if (camera.device) {
    text('device-name', camera.device.name);
    text('serial', robot ? camera.device.color_info.frame_id : camera.device.serial);
    text('resolution', `${camera.device.width} × ${camera.device.height}`);
  } else {
    for (const id of ['device-name', 'serial', 'resolution']) text(id, '—');
  }
  text('task-title', direct ? `${data.settings.object} · ${foreground} 直出` : `${data.settings.object} / ${data.settings.action}`);
  $('once').disabled = model.state !== 'ready' || (!camera.connected && !camera.on_demand) ||
    applying || switchingCamera || data.busy?.trigger === 'web' || data.pending_once;
  renderTask(data);
  if (!result && shown) clearResult();
  window.frameViewer.update(data, view);
  const errors = [model.error, camera.error, result?.error, recording?.error, data.history_error].filter(Boolean);
  text('error', errors.join('\n')); $('error').hidden = !errors.length;
}
document.querySelectorAll('.apply-settings').forEach(b => { b.onclick = () => apply(); });
$('fridge-door-preset').onclick = $('fridge-gap-preset').onclick = event => {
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
$('once').onclick = () => apply('once');
$('record').onchange = async () => {
  const enabled = $('record').checked;
  recordingPending = true;
  $('record').disabled = true;
  try {
    const data = await post('/api/control', {recording: enabled});
    render(data);
    notice(enabled ? '将另存网页手动和 API 查询。' : '已停止另存文件，查询历史仍保留。');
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
    if (status) window.frameViewer.update(status, view);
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
    if (shown?.id !== item.id || shown.revision !== item.revision) return;
    detailsId = item.id;
    text('result-details', JSON.stringify({
      result_id: detailsId, result_mode: data.result.result_mode, object: data.settings.object, action: data.result.action,
      definition: data.settings.definition, timing: data.timing, forward_calls: data.forward_calls,
      foreground_decisions: data.foreground_decisions, function_decisions: data.function_decisions,
      instances: data.instances,
      branch_selection: data.branch_selection, bottle_body: data.bottle_body,
      actual_requests: data.requests,
    }, null, 2));
  } catch (error) { notice(error.message); }
};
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
      $('fridge-gap-preset').value = defaults.fridge_gap_prompt;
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
    resetClock();
    text('task-phase', '网页服务连接中断');
    renderInferenceTiming(null);
    $('once').disabled = true;
    $('record').disabled = true;
    for (const button of $('camera-switch').children) button.disabled = true;
  }
  const active = applying || status?.busy || status?.pending_once;
  const interval = connected && !document.hidden && active ? 100 : 500;
  setTimeout(poll, Math.max(0, interval - (performance.now() - started)));
}
poll();
