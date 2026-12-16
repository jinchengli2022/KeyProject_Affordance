'use strict';

// Projection and interaction stay in the browser. All XYZ values use the camera
// optical frame (right, down, forward) in metres, including the exported PLY.
window.pointCloud = (() => {
  const el = id => document.getElementById(id);
  const panel = el('cloud-panel'), canvas = el('cloud'), color = el('cloud-color');
  const regionOnly = el('cloud-region-only');
  const dense = el('cloud-dense');
  const message = el('cloud-message'), download = el('cloud-ply');
  const rgb = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
  let camera, shown, source = 'result', request, current, renderer;
  let yaw, pitch, zoom, panX, panY, sceneDepth;
  const pointers = new Map();

  // Keep separate depth distributions for separate SAM instances.
  function cleanRegion(labels, depth, {width, fx}) {
    const groups = new Map();
    let pixels = 0, valid = 0;
    for (let i = 0; i < labels.length; i++) {
      const id = labels[i];
      if (!id) continue;
      pixels++;
      if (!depth[i]) continue;
      valid++;
      if (!groups.has(id)) groups.set(id, []);
      groups.get(id).push(i);
    }

    const kept = new Uint8Array(labels.length);
    for (const indices of groups.values()) {
      const middle = Math.floor(indices.length / 2);
      const median = Uint16Array.from(indices, i => depth[i]).sort()[middle];
      const mad = Uint16Array.from(indices, i => Math.abs(depth[i] - median)).sort()[middle];
      // Three robust standard deviations, with a pixel footprint floor for flat surfaces.
      const limit = 3 * Math.max(1.4826 * mad, median / fx);
      for (const i of indices) {
        if (Math.abs(depth[i] - median) > limit) continue;
        if (valid === 1 || hasNeighbor(i, labels, depth, width, limit)) kept[i] = labels[i];
      }
    }
    return {kept, pixels, valid};
  }

  function hasNeighbor(i, labels, depth, width, limit) {
    const x = i % width;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if ((!dx && !dy) || x + dx < 0 || x + dx >= width) continue;
        const j = i + dy * width + dx;
        if (labels[j] === labels[i] && depth[j] && Math.abs(depth[i] - depth[j]) <= limit) return true;
      }
    }
    return false;
  }

  async function decode(buffer) {
    const offset = 4 + new DataView(buffer).getUint32(0, true);
    const info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, offset - 4)));
    const {width, height, palette, fx, fy, cx, cy, scale} = info;
    const n = width * height;
    const depth = new Uint16Array(buffer, offset, n);
    const labels = palette.length ? new Uint8Array(buffer, offset + 2*n, n) : null;
    const region = labels && cleanRegion(labels, depth, info);
    const jpeg = new Uint8Array(buffer, offset + 2*n + (labels ? n : 0));
    const bitmap = await createImageBitmap(new Blob([jpeg], {type: 'image/jpeg'}));
    if (bitmap.width !== width || bitmap.height !== height) {
      bitmap.close();
      throw new Error('RGB 与深度图分辨率不一致');
    }
    rgb.canvas.width = width;
    rgb.canvas.height = height;
    rgb.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pixels = rgb.getImageData(0, 0, width, height).data;
    const xyz = new Float32Array(n*3), colors = new Uint8Array(n*3), ids = new Uint8Array(n);
    let count = 0, selected = 0;
    const distances = [];
    for (let i = 0; i < n; i++) {
      if (!depth[i]) continue;
      const z = depth[i] * scale;
      const p = 3*count;
      xyz[p] = (i % width - cx) * z / fx;
      xyz[p+1] = (Math.floor(i / width) - cy) * z / fy;
      xyz[p+2] = z;
      colors[p] = pixels[4*i];
      colors[p+1] = pixels[4*i+1];
      colors[p+2] = pixels[4*i+2];
      if (region && region.kept[i]) { ids[count] = region.kept[i]; selected++; }
      if (count % 64 === 0) distances.push(z);
      count++;
    }
    distances.sort((a, b) => a-b);
    return {info, count, selected, ids, xyz, colors, center: distances[Math.floor(distances.length/2)],
      region: region && {...region, depth, labels, rgba: pixels}};
  }

  // Grow from measured samples only. Mask components without a seed stay empty.
  function fillDepth({depth, labels, kept, pixels}, width) {
    const surface = new Float32Array(depth.length);
    const queue = new Uint32Array(pixels);
    let count = 0;
    for (let i = 0; i < kept.length; i++) {
      if (!kept[i]) continue;
      surface[i] = depth[i];
      queue[count++] = i;
    }
    const measured = count;
    const offsets = [-width, -1, 1, width];
    for (let k = 0; k < count; k++) {
      const i = queue[k];
      for (const offset of offsets) {
        const j = i + offset;
        if (surface[j] || labels[j] !== labels[i]) continue;
        if (Math.abs(i % width - j % width) > 1) continue;
        surface[j] = surface[i];
        queue[count++] = j;
      }
    }
    // Relax the newly filled pixels while holding all sensor depths fixed.
    for (let pass = 0; pass < 8; pass++) {
      for (let k = measured; k < count; k++) {
        const i = queue[k];
        let sum = 0, neighbors = 0;
        for (const offset of offsets) {
          const j = i + offset;
          if (labels[j] !== labels[i] || Math.abs(i % width - j % width) > 1) continue;
          sum += surface[j];
          neighbors++;
        }
        surface[i] = sum / neighbors;
      }
    }
    return {surface, indices: queue.subarray(0, count)};
  }

  // Interpolate only within the same instance. At mask edges the remaining
  // bilinear weights must be normalized to avoid sampling the background.
  function sampleSurface(surface, region, width, id, u, v) {
    const {rgba, labels} = region;
    const left = Math.floor(u), top = Math.floor(v);
    let depth = 0, red = 0, green = 0, blue = 0, weight = 0;
    for (let y = top; y <= top + 1; y++) {
      for (let x = left; x <= left + 1; x++) {
        const i = y * width + x;
        if (x < 0 || x >= width || !surface[i] || labels[i] !== id) continue;
        const w = (1 - Math.abs(x - u)) * (1 - Math.abs(y - v));
        weight += w;
        depth += surface[i] * w;
        red += rgba[4*i] * w;
        green += rgba[4*i+1] * w;
        blue += rgba[4*i+2] * w;
      }
    }
    return {depth: depth / weight, red: red / weight, green: green / weight, blue: blue / weight};
  }

  function densePreview({region, info, measured}) {
    const {width, fx, fy, cx, cy, scale} = info;
    const {surface, indices} = fillDepth(region, width);
    // Aim for 12k samples per view while preserving denser native grids.
    const step = Math.min(1, Math.sqrt(indices.length / 12000));
    if (step === 1 && indices.length === measured.count) return measured;
    const capacity = indices.length * Math.ceil(1 / step) ** 2;
    const xyz = new Float32Array(3 * capacity);
    const colors = new Uint8Array(3 * capacity);
    const gridStart = pixel => Math.ceil(pixel / step - 0.5);
    let count = 0;
    for (const i of indices) {
      const x = i % width, y = Math.floor(i / width);
      for (let row = gridStart(y); row < gridStart(y + 1); row++) {
        const v = (row + 0.5) * step - 0.5;
        for (let col = gridStart(x); col < gridStart(x + 1); col++) {
          const u = (col + 0.5) * step - 0.5;
          const sample = sampleSurface(surface, region, width, region.labels[i], u, v);
          const z = sample.depth * scale;
          const p = 3 * count;
          xyz[p] = (u - cx) * z / fx;
          xyz[p+1] = (v - cy) * z / fy;
          xyz[p+2] = z;
          colors[p] = sample.red;
          colors[p+1] = sample.green;
          colors[p+2] = sample.blue;
          count++;
        }
      }
    }
    return {info, count, step, xyz: xyz.subarray(0, 3*count), colors: colors.subarray(0, 3*count)};
  }

  function regionBounds({xyz, colors, count, info, step = 1}) {
    const low = xyz.slice(0, 3), high = xyz.slice(0, 3);
    let brightness = 0;
    for (let i = 0; i < xyz.length; i += 3) {
      brightness += 0.299*colors[i] + 0.587*colors[i+1] + 0.114*colors[i+2];
      for (let axis = 0; axis < 3; axis++) {
        low[axis] = Math.min(low[axis], xyz[i+axis]);
        high[axis] = Math.max(high[axis], xyz[i+axis]);
      }
    }
    const center = low.map((v, i) => (v + high[i]) / 2);
    const pixel = step * center[2] / info.fx;
    const span = high.map((v, i) => v - low[i] + pixel);
    return {center, span, pixel, radius: Math.hypot(...span) / 2, dark: brightness / count < 128};
  }

  function createRenderer() {
    const gl = canvas.getContext('webgl', {antialias: false, alpha: false});
    if (!gl) return null;
    const program = gl.createProgram();
    function shader(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    shader(gl.VERTEX_SHADER, `
      attribute vec3 xyz, rgb;
      varying vec3 tint;
      uniform vec4 rotation;
      uniform vec2 pan, focal;
      uniform vec3 pivot;
      uniform float radius;
      uniform mediump float size;
      void main() {
        vec3 v = xyz - pivot;
        vec2 a = mat2(rotation.x, -rotation.y, rotation.y, rotation.x) * v.xz;
        vec2 b = mat2(rotation.z, rotation.w, -rotation.w, rotation.z) * vec2(v.y, a.y);
        vec2 screen = vec2(a.x, -b.x) * focal;
        if (radius > 0.) {
          gl_Position = vec4(screen, b.y / radius, 1.);
        } else {
          float z = b.y + pivot.z;
          gl_Position = vec4(screen, z - 0.02, z);
        }
        gl_Position.xy += pan * gl_Position.w;
        gl_PointSize = size;
        tint = rgb;
      }`);
    shader(gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec3 tint;
      uniform float size;
      void main() {
        if (size > 4. && distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;
        gl_FragColor = vec4(tint, 1.);
      }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    function attribute(name, type) {
      const buffer = gl.createBuffer(), loc = gl.getAttribLocation(program, name);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, type, type === gl.UNSIGNED_BYTE, 0, 0);
      return data => {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      };
    }
    const positions = attribute('xyz', gl.FLOAT), colors = attribute('rgb', gl.UNSIGNED_BYTE);
    const uniform = name => gl.getUniformLocation(program, name);
    const rot = uniform('rotation'), move = uniform('pan'), focus = uniform('focal');
    const target = uniform('pivot'), point = uniform('size'), radius = uniform('radius');
    return {
      upload(points) {
        positions(points.xyz);
        colors(points.colors);
        if (points.bounds?.dark) gl.clearColor(0.88, 0.92, 0.91, 1);
        else gl.clearColor(0.063, 0.118, 0.129, 1);
      },
      draw({count, info, bounds}) {
        const w = canvas.width, h = canvas.height;
        const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
        gl.viewport(0, 0, w, h);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform4f(rot, cy, sy, cp, sp);
        gl.uniform2f(move, panX, panY);
        gl.uniform1f(radius, bounds?.radius ?? 0);
        if (bounds) {
          // Fit the rotated box in both canvas dimensions without changing the metric XYZ.
          const [x, y, z] = bounds.span;
          const boxWidth = Math.abs(cy)*x + Math.abs(sy)*z;
          const boxHeight = Math.abs(cp)*y + Math.abs(sp)*(Math.abs(sy)*x + Math.abs(cy)*z);
          const scale = 0.82 * zoom * Math.min(w/boxWidth, h/boxHeight);
          gl.uniform3fv(target, bounds.center);
          gl.uniform2f(focus, 2*scale/w, 2*scale/h);
          gl.uniform1f(point, Math.min(14*devicePixelRatio, Math.max(2, bounds.pixel*scale*1.2)));
        } else {
          const ratio = Math.min(w/info.width, h/info.height) * zoom * 0.9;
          gl.uniform3f(target, 0, 0, sceneDepth);
          gl.uniform2f(focus, 2*info.fx*ratio/w, 2*info.fy*ratio/h);
          gl.uniform1f(point, Math.max(1.3, ratio*1.6));
        }
        gl.drawArrays(gl.POINTS, 0, count);
      }
    };
  }

  function draw() {
    if (renderer && current?.visible?.count && panel.open && canvas.width && canvas.height) {
      renderer.draw(current.visible);
    }
  }
  function fitView() {
    zoom = 1;
    panX = panY = 0;
    sceneDepth = current?.center;
  }
  function reset() {
    yaw = -0.18;
    pitch = 0.08;
    fitView();
    draw();
  }
  reset();

  function display() {
    const {info, count, selected, xyz, colors, ids, region} = current;
    const filtered = info.palette.length && regionOnly.checked;
    let visible = {info, count, xyz: xyz.subarray(0, 3*count), colors: colors.subarray(0, 3*count)};
    if (filtered) {
      visible = {info, count: selected, xyz: new Float32Array(3*selected), colors: new Uint8Array(3*selected)};
      let p = 0;
      for (let i = 0; i < count; i++) {
        if (!ids[i]) continue;
        for (let j = 0; j < 3; j++, p++) {
          visible.xyz[p] = xyz[3*i+j];
          visible.colors[p] = colors[3*i+j];
        }
      }
    } else if (info.palette.length && color.value === 'overlay') {
      visible.colors = visible.colors.slice();
      for (let i = 0; i < count; i++) {
        if (!ids[i]) continue;
        const tint = info.palette[(ids[i]-1) % info.palette.length];
        for (let j = 0; j < 3; j++) {
          visible.colors[3*i+j] = colors[3*i+j]*0.4 + tint[j]*0.6;
        }
      }
    }
    // Downloads always use original sample coordinates, even with the preview enabled.
    current.measured = visible;
    if (filtered && dense.checked && selected > 1) {
      current.preview ??= densePreview(current);
      visible = current.preview;
    }
    if (filtered && visible.count) visible.bounds ??= regionBounds(visible);
    current.visible = visible;
    el('cloud-frame').textContent = (info.palette.length ? '推理帧 #' : '实时帧 #') + info.sequence;
    const stats = ['实测 ' + current.measured.count.toLocaleString() + ' 点'];
    if (filtered) {
      const {valid, pixels} = region;
      if (visible.step) stats.push(`预览 ${visible.count.toLocaleString()} 点（含估算）`);
      stats.push(`有效深度 ${valid.toLocaleString()} / ${pixels.toLocaleString()}`);
      if (valid > selected) stats.push(`已剔除 ${(valid - selected).toLocaleString()} 个离群点`);
    } else if (info.palette.length) {
      stats.push('识别区域 ' + selected.toLocaleString() + ' 点');
    }
    stats.push('相机坐标系 · 米');
    el('cloud-stats').textContent = stats.join(' · ');
    download.disabled = !visible.count;
    message.hidden = !!visible.count;
    if (!visible.count) {
      if (!count) message.textContent = '该帧没有有效深度';
      else message.textContent = region.valid ? '剔除离群点后没有可显示的点' : '当前识别区域没有有效深度点';
      return;
    }
    sceneDepth ??= current.center;
    renderer ??= createRenderer();
    if (!renderer) {
      message.hidden = false;
      message.textContent = '当前浏览器未启用 WebGL，仍可下载 PLY';
      return;
    }
    renderer.upload(visible);
    draw();
  }

  function clear(reason) {
    request?.abort();
    request = current = null;
    message.hidden = false;
    message.textContent = reason;
    download.disabled = true;
    el('cloud-stats').textContent = el('cloud-frame').textContent = '';
  }

  async function refresh() {
    if (panel.hidden || !panel.open || document.hidden || request) return;
    const live = source === 'live';
    if (live && !camera?.connected) return clear('等待相机连接…');
    if (!live && !shown?.cloud_url) return clear('等待推理结果，或切换到实时点云');
    const key = live ? 'live-' + camera.sequence : shown.cloud_url;
    if (current?.key === key) return;
    const controller = new AbortController();
    request = controller;
    try {
      const response = await fetch(live ? '/api/live/cloud.bin' : shown.cloud_url, {signal: controller.signal});
      if (!response.ok) throw new Error((await response.json()).error);
      const cloud = await decode(await response.arrayBuffer());
      if (request !== controller) return;
      current = {...cloud, key: live ? 'live-' + cloud.info.sequence : key};
      display();
    } catch (error) {
      if (request !== controller) return;
      clear(error.message);
    } finally {
      if (request === controller) request = null;
    }
  }

  download.onclick = () => {
    const {info, count, xyz, colors} = current.measured;
    const header = ['ply', 'format binary_little_endian 1.0', 'comment camera optical frame, metres',
      'element vertex ' + count, 'property float x', 'property float y', 'property float z',
      'property uchar red', 'property uchar green', 'property uchar blue', 'end_header', ''].join('\n');
    const data = new DataView(new ArrayBuffer(count*15));
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < 3; j++) {
        data.setFloat32(15*i+4*j, xyz[3*i+j], true);
        data.setUint8(15*i+12+j, colors[3*i+j]);
      }
    }
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([header, data], {type: 'application/octet-stream'}));
    link.download = 'realman_' + source + '_' + info.sequence + '.ply';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  function scale(factor) { zoom = Math.max(0.1, Math.min(30, zoom*factor)); draw(); }
  canvas.onwheel = e => { e.preventDefault(); scale(Math.exp(-e.deltaY*0.001)); };
  canvas.oncontextmenu = e => e.preventDefault();
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, e);
  };
  canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
  canvas.onpointermove = e => {
    const old = pointers.get(e.pointerId);
    if (!old || !current?.count) return;
    pointers.set(e.pointerId, e);
    const dx = e.clientX - old.clientX, dy = e.clientY - old.clientY;
    if (pointers.size === 2) {
      const other = [...pointers.values()].find(p => p.pointerId !== e.pointerId);
      const distance = p => Math.hypot(p.clientX - other.clientX, p.clientY - other.clientY);
      if (distance(old)) scale(distance(e)/distance(old));
    } else if (e.buttons === 2 || e.shiftKey) {
      panX += 2*dx/canvas.clientWidth;
      panY -= 2*dy/canvas.clientHeight;
    } else {
      yaw += dx*0.008; pitch += dy*0.008;
    }
    draw();
  };
  new ResizeObserver(() => {
    canvas.width = Math.round(canvas.clientWidth*devicePixelRatio);
    canvas.height = Math.round(canvas.clientHeight*devicePixelRatio);
    draw();
  }).observe(canvas);
  el('cloud-reset').onclick = reset;
  function updateControls() {
    const live = source === 'live';
    el('cloud-filter').hidden = live;
    el('cloud-preview').hidden = live || !regionOnly.checked;
    color.hidden = live || regionOnly.checked;
  }
  regionOnly.onchange = dense.onchange = () => {
    updateControls();
    fitView();
    if (current) display();
  };
  color.onchange = () => { if (current) display(); };
  const choices = document.querySelectorAll('[data-cloud]');
  for (const button of choices) button.onclick = () => {
    source = button.dataset.cloud;
    for (const b of choices) {
      b.classList.toggle('active', button === b);
      b.setAttribute('aria-pressed', String(button === b));
    }
    updateControls();
    clear('读取点云…');
    fitView();
    void refresh();
  };
  panel.ontoggle = () => {
    if (panel.open) { draw(); void refresh(); }
    else clear('读取点云…');
  };
  return {
    update(device, result) {
      camera = device;
      panel.hidden = camera.source !== 'realman-head-rgbd';
      if (panel.hidden) return;
      if (source === 'result' && shown && shown.revision !== result?.revision) {
        clear('等待新结果…');
        reset();
      }
      shown = result;
      void refresh();
    }
  };
})();
