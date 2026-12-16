'use strict';

// Projection and interaction stay in the browser. All XYZ values use the camera
// optical frame (right, down, forward) in metres, including the exported PLY.
window.pointCloud = (() => {
  const el = id => document.getElementById(id);
  const panel = el('cloud-panel'), canvas = el('cloud'), color = el('cloud-color');
  const message = el('cloud-message'), download = el('cloud-ply');
  const rgb = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
  let camera, shown, source = 'result', request, current, renderer;
  let yaw, pitch, zoom, panX, panY, pivot;
  const pointers = new Map();

  async function decode(buffer) {
    const offset = 4 + new DataView(buffer).getUint32(0, true);
    const info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, offset - 4)));
    const {width, height, palette, fx, fy, cx, cy, scale} = info;
    const n = width * height;
    const depth = new Uint16Array(buffer, offset, n);
    const labels = palette.length ? new Uint8Array(buffer, offset + 2*n, n) : null;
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
      if (labels && labels[i]) { ids[count] = labels[i]; selected++; }
      if (count % 64 === 0) distances.push(z);
      count++;
    }
    distances.sort((a, b) => a-b);
    return {info, count, selected, ids, xyz, colors, center: distances[Math.floor(distances.length/2)]};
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
      uniform float pivot, size;
      void main() {
        vec3 v = xyz - vec3(0., 0., pivot);
        vec2 a = mat2(rotation.x, -rotation.y, rotation.y, rotation.x) * v.xz;
        vec2 b = mat2(rotation.z, rotation.w, -rotation.w, rotation.z) * vec2(v.y, a.y);
        float z = b.y + pivot;
        gl_Position = vec4((vec2(a.x, -b.x) + pan) * focal, z - 0.02, z);
        gl_PointSize = size;
        tint = rgb;
      }`);
    shader(gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec3 tint;
      void main() { gl_FragColor = vec4(tint, 1.); }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.063, 0.118, 0.129, 1);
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
    const target = uniform('pivot'), point = uniform('size');
    return {
      upload(points) { positions(points.xyz); colors(points.colors); },
      draw({count, info}) {
        const w = canvas.width, h = canvas.height;
        const ratio = Math.min(w/info.width, h/info.height) * zoom;
        gl.viewport(0, 0, w, h);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform4f(rot, Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch));
        gl.uniform2f(move, panX, panY);
        gl.uniform1f(target, pivot);
        gl.uniform2f(focus, 2*info.fx*ratio/w, 2*info.fy*ratio/h);
        gl.uniform1f(point, Math.max(1.3, ratio*1.6));
        gl.drawArrays(gl.POINTS, 0, count);
      }
    };
  }

  function draw() {
    if (renderer && current?.visible?.count && panel.open && canvas.width && canvas.height) {
      renderer.draw(current.visible);
    }
  }
  function reset() {
    yaw = -0.18; pitch = 0.08; zoom = 0.9; panX = panY = 0;
    pivot = current?.center;
    draw();
  }
  reset();

  function display() {
    const {info, count, selected, xyz, colors, ids} = current;
    const mode = info.palette.length ? Number(color.value) : 0;
    let visible = {info, count, xyz: xyz.subarray(0, 3*count), colors: colors.subarray(0, 3*count)};
    if (mode === 1) {
      visible.colors = visible.colors.slice();
      for (let i = 0; i < count; i++) {
        if (!ids[i]) continue;
        const tint = info.palette[(ids[i]-1) % info.palette.length];
        for (let j = 0; j < 3; j++) {
          visible.colors[3*i+j] = colors[3*i+j]*0.4 + tint[j]*0.6;
        }
      }
    } else if (mode === 2) {
      visible = {info, count: selected, xyz: new Float32Array(3*selected), colors: new Uint8Array(3*selected)};
      let p = 0;
      for (let i = 0; i < count; i++) {
        if (!ids[i]) continue;
        for (let j = 0; j < 3; j++, p++) {
          visible.xyz[p] = xyz[3*i+j];
          visible.colors[p] = colors[3*i+j];
        }
      }
    }
    current.visible = visible;
    el('cloud-frame').textContent = (info.palette.length ? '推理帧 #' : '实时帧 #') + info.sequence;
    el('cloud-stats').textContent = visible.count.toLocaleString() + ' 点 · 相机坐标系 · 米' +
      (info.palette.length ? ' · 识别区域 ' + selected.toLocaleString() + ' 点' : '');
    download.disabled = !visible.count;
    message.hidden = !!visible.count;
    if (!visible.count) {
      message.textContent = count ? '当前识别区域没有有效深度点' : '该帧没有有效深度';
      return;
    }
    pivot ??= current.center;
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
    const {info, count, xyz, colors} = current.visible;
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
      const {width, height, fx, fy} = current.info;
      const unit = pivot / (Math.min(canvas.clientWidth/width, canvas.clientHeight/height)*zoom);
      panX += dx*unit/fx; panY -= dy*unit/fy;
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
  color.onchange = () => { if (current) display(); };
  const choices = document.querySelectorAll('[data-cloud]');
  for (const button of choices) button.onclick = () => {
    source = button.dataset.cloud;
    for (const b of choices) {
      b.classList.toggle('active', button === b);
      b.setAttribute('aria-pressed', String(button === b));
    }
    color.hidden = source === 'live';
    clear('读取点云…');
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
      if (source === 'result' && shown && shown.revision !== result?.revision) clear('等待新结果…');
      shown = result;
      void refresh();
    }
  };
})();
