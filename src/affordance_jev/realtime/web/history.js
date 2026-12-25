'use strict';

// History has its own selection and image. Live polling never changes the frame under review.
(() => {
  const dialog = $('history');
  const views = [...dialog.querySelectorAll('[data-history-view]')];
  const labels = {web: '网页手动', api: 'API', once: '旧版单次', auto: '旧版自动', hit: '有结果', empty: '空掩膜', error: '失败'};
  let entries = [], selected = null, page = 0, limit = 0, skipped = 0;
  let listRequest, detailRequest;

  function describe(entry) {
    const direct = entry.mode.endsWith('_direct');
    const date = new Date(entry.time);
    const time = date.toLocaleDateString('sv-SE') + ' ' + date.toLocaleTimeString('zh-CN', {hour12: false});
    const target = entry.requested_object && (direct ? '冰箱门缝' : {bottle: '牛奶瓶', cup: '水杯'}[entry.object]);
    const task = [target, entry.object, direct ? '物体直出' : entry.action, entry.bottle_message, entry.gap_message].filter(Boolean).join(' · ');
    const outcome = entry.error ? 'error' : entry.mask_pixels ? 'hit' : 'empty';
    const model = entry.model === 'sam3' ? 'SAM 3' : entry.model.toUpperCase();
    const source = labels[entry.trigger] || $('history-source').selectedOptions[0].textContent;
    const cameraName = status?.camera.choices?.[entry.camera];
    const meta = [time, source, cameraName, '#' + entry.sequence, model, entry.profile, entry.seconds.toFixed(3) + ' s',
      entry.mask_pixels.toLocaleString() + ' px'].filter(Boolean).join(' · ');
    return {...entry, task, outcome, time, meta, cameraName};
  }

  function renderList() {
    const term = $('history-search').value.trim().toLowerCase();
    const filter = $('history-filter').value;
    const visible = entries.filter(item => (!filter || [item.trigger, item.outcome].includes(filter)) &&
      [item.task, item.meta, item.key, item.requested_object].join(' ').toLowerCase().includes(term));
    const count = visible.length + ' / ' + entries.length + ' 条';
    const scope = limit ? '网页手动与 API 各保留最近 ' + limit + ' 条'
      : $('history-source').value === 'legacy' ? '旧版单次记录未区分来源' : '仅筛选已加载的记录';
    text('history-count', count + ' · ' + scope + (skipped ? ' · 已跳过 ' + skipped + ' 条损坏记录' : ''));
    $('history-list').replaceChildren(...visible.map(item => {
      const row = document.createElement('button');
      row.className = 'history-row';
      row.dataset.key = item.key;
      row.setAttribute('aria-pressed', item.key === selected);
      const name = document.createElement('strong');
      name.textContent = item.task;
      const badge = document.createElement('span');
      badge.className = 'outcome ' + item.outcome;
      badge.textContent = labels[item.outcome];
      const info = document.createElement('small');
      info.textContent = [labels[item.trigger], item.cameraName, '#' + item.sequence, item.time, item.seconds.toFixed(3) + ' s'].filter(Boolean).join(' · ');
      row.append(name, badge, info);
      row.onclick = () => select(item);
      return row;
    }));
    if (!visible.length) {
      resetPreview(entries.length ? '没有匹配的记录，请调整筛选条件。' : '暂无记录');
    } else if (!visible.some(item => item.key === selected)) {
      void select(visible[0]);
    }
  }

  function resetPreview(message) {
    detailRequest?.abort();
    selected = null;
    $('history-preview').hidden = true;
    text('history-message', message);
  }

  function showImage(info, key) {
    for (const button of views) {
      const active = button.dataset.historyView === key;
      button.hidden = !info[button.dataset.historyView];
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', active);
      button.onclick = () => showImage(info, button.dataset.historyView);
    }
    const image = $('history-image');
    const placeholder = $('history-placeholder');
    placeholder.hidden = false;
    placeholder.textContent = '正在读取图像…';
    image.onload = () => { placeholder.hidden = true; };
    image.onerror = () => { placeholder.textContent = '图像不可用，请刷新历史列表。'; };
    image.src = info[key];
  }

  async function select(item) {
    resetPreview('正在读取结果…');
    selected = item.key;
    for (const row of $('history-list').children) row.setAttribute('aria-pressed', row.dataset.key === selected);
    detailRequest = new AbortController();
    const {signal} = detailRequest;
    try {
      const response = await fetch('/api/history/' + item.key + '/result.json', {signal});
      const data = await response.json();
      if (signal.aborted) return;
      if (!response.ok) throw new Error(data.error || '读取失败');
      const info = data.result;
      text('history-message', '');
      text('history-task', item.task);
      text('history-meta', item.meta);
      text('history-outcome', labels[item.outcome]);
      $('history-outcome').className = 'outcome ' + item.outcome;
      $('history-error').hidden = !item.error;
      text('history-error', item.error || '');
      showImage(info, 'overlay_url');
      const downloads = [['下载掩膜', info.mask_url], ['下载 RGB', info.rgb_url], ['深度 PNG', info.depth_url],
        ['结果 JSON', info.details_url], ...(info.instances || []).map(i => ['实例 #' + i.id, i.url])];
      if (item.requested_object && !item.error) {
        downloads.unshift(['下载 API 结果（含点云）', '/api/history/' + item.key + '/affordance.json']);
      }
      $('history-files').replaceChildren(...downloads.filter(([, url]) => url).map(([label, url]) => {
        const link = document.createElement('a');
        link.className = 'button secondary';
        link.href = url;
        link.download = item.key + '-' + url.split('/').pop();
        link.textContent = label;
        return link;
      }));
      text('history-json', JSON.stringify({history_key: item.key, requested_object: item.requested_object,
        camera: item.camera, settings: data.settings, timing: data.timing, forward_calls: data.forward_calls,
        instances: data.instances, fridge_gap: data.fridge_gap, foreground_decisions: data.foreground_decisions,
        function_decisions: data.function_decisions, bottle_body: data.bottle_body, requests: data.requests}, null, 2));
      $('history-details').open = false;
      $('history-preview').hidden = false;
    } catch (error) {
      if (!signal.aborted) text('history-message', error.message);
    }
  }

  async function load(append = false, keepSelection = false) {
    listRequest?.abort();
    listRequest = new AbortController();
    const {signal} = listRequest;
    const source = $('history-source').value;
    const next = append ? page + 1 : 0;
    if (!append && !keepSelection) {
      resetPreview('正在读取历史…');
      entries = [];
      skipped = 0;
      $('history-list').replaceChildren();
      $('history-list').scrollTop = 0;
    }
    $('history-more').hidden = true;
    text('history-count', '正在读取…');
    try {
      const response = await fetch('/api/history?source=' + source + '&page=' + next, {signal});
      const data = await response.json();
      if (signal.aborted) return;
      if (!response.ok || data.error) throw new Error(data.error || '读取失败');
      page = next;
      limit = data.limit;
      skipped += data.skipped || 0;
      if (keepSelection) entries = [];
      const keys = new Set(entries.map(item => item.key));
      entries.push(...data.items.filter(item => !keys.has(item.key)).map(describe));
      $('history-more').hidden = !data.more;
      renderList();
    } catch (error) {
      if (!signal.aborted) {
        text('history-count', error.message);
        if (!append) text('history-message', '');
      }
    }
  }

  window.refreshRecentQueries = () => {
    if (dialog.open && $('history-source').value === 'recent') void load(false, true);
  };
  $('history-filter').onchange = renderList;
  $('history-search').oninput = renderList;
  $('history-refresh').onclick = () => load();
  $('history-more').onclick = () => load(true);
  $('history-source').onchange = () => {
    $('history-filter').value = '';
    for (const key of ['web', 'api']) {
      $('history-filter').querySelector(`[value="${key}"]`).hidden = $('history-source').value === 'legacy';
    }
    void load();
  };
  $('open-history').onclick = () => {
    dialog.showModal();
    void load();
  };
  dialog.onclose = () => {
    listRequest?.abort();
    detailRequest?.abort();
  };
})();
