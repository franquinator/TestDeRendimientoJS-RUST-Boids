(function () {
  'use strict';

  const WG_MAX_BOIDS = 64000;
  const WG_W = 960;
  const WG_H = 600;
  const WG_CELL = 28;
  const WG_GW = Math.ceil(WG_W / WG_CELL);
  const WG_GH = Math.ceil(WG_H / WG_CELL);
  const WG_CELLS = WG_GW * WG_GH;

  const mulberry32 = (a) => () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  function generateInitial(n) {
    const rnd = mulberry32(0x5eed1234);
    const pos = new Float32Array(n * 2);
    const vel = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      pos[i * 2] = rnd() * WG_W;
      pos[i * 2 + 1] = rnd() * WG_H;
      const angle = rnd() * Math.PI * 2;
      const speed = 2.6 * (0.4 + rnd() * 0.3);
      vel[i * 2] = Math.cos(angle) * speed;
      vel[i * 2 + 1] = Math.sin(angle) * speed;
    }
    return { pos, vel };
  }

  const wgState = {
    device: null,
    context: null,
    format: null,
    canvas: null,
    running: false,
    rafId: null,
    count: 4000,
    mouseFlee: false,
    mouse: { x: 0, y: 0, active: false },
    currentPos: null,
    currentVel: null,
    nextPos: null,
    nextVel: null,
    sortedPos: null,
    sortedVel: null,
    sortedId: null,
    gridCount: null,
    gridOffset: null,
    gridCursor: null,
    paramsBuffer: null,
    staging: null,
    clearPipeline: null,
    countPipeline: null,
    scatterPipeline: null,
    updatePipeline: null,
    renderPipeline: null,
    computeBindGroupLayout: null,
    renderBindGroupLayout: null,
    frames: 0,
    lastFpsTime: 0,
    lastFrameTime: 0
  };

  const paramsSize = 96;

  function makeParamsBuffer(device) {
    return device.createBuffer({ size: paramsSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  function makeStorageBuffer(device, size, extraUsage = 0) {
    return device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage });
  }

  const clearGridShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(8) var<storage, read_write> gridCount: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> gridCursor: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.cells) { return; }
  atomicStore(&gridCount[i], 0u);
  atomicStore(&gridCursor[i], 0u);
}
`;

  const countGridShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> gridCount: array<atomic<u32>>;

fn cellIndex(pos: vec2<f32>) -> u32 {
  var cx = i32(pos.x / params.cellSize);
  var cy = i32(pos.y / params.cellSize);
  if (cx < 0) { cx = 0; } else if (cx >= i32(params.gridWidth)) { cx = i32(params.gridWidth) - 1; }
  if (cy < 0) { cy = 0; } else if (cy >= i32(params.gridHeight)) { cy = i32(params.gridHeight) - 1; }
  return u32(cy) * params.gridWidth + u32(cx);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let c = cellIndex(posIn[i]);
  atomicAdd(&gridCount[c], 1u);
}
`;

  const prefixShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gridCount: array<u32>;
@group(0) @binding(2) var<storage, read_write> gridOffset: array<u32>;
@group(0) @binding(3) var<storage, read_write> gridCursor: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x != 0u) { return; }
  var sum = 0u;
  for (var i = 0u; i < params.cells; i = i + 1u) {
    gridOffset[i] = sum;
    sum = sum + gridCount[i];
  }
  gridOffset[params.cells] = sum;
  for (var i = 0u; i < params.cells; i = i + 1u) {
    gridCursor[i] = gridOffset[i];
  }
}
`;

  const scatterShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> velIn: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> sortedPos: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> sortedVel: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> sortedId: array<u32>;
@group(0) @binding(10) var<storage, read_write> gridCursor: array<atomic<u32>>;

fn cellIndex(pos: vec2<f32>) -> u32 {
  var cx = i32(pos.x / params.cellSize);
  var cy = i32(pos.y / params.cellSize);
  if (cx < 0) { cx = 0; } else if (cx >= i32(params.gridWidth)) { cx = i32(params.gridWidth) - 1; }
  if (cy < 0) { cy = 0; } else if (cy >= i32(params.gridHeight)) { cy = i32(params.gridHeight) - 1; }
  return u32(cy) * params.gridWidth + u32(cx);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let c = cellIndex(posIn[i]);
  let slot = atomicAdd(&gridCursor[c], 1u);
  sortedPos[slot] = posIn[i];
  sortedVel[slot] = velIn[i];
  sortedId[slot] = i;
}
`;

  const updateShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> posIn: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> velIn: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> posOut: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> velOut: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> sortedPos: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> sortedVel: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> sortedId: array<u32>;
@group(0) @binding(9) var<storage, read> gridOffset: array<u32>;

struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  mouseX: f32,
  mouseY: f32,
  mouseRadius: f32,
  mouseStrength: f32,
  mouseActive: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
};

fn steerInto(dx: f32, dy: f32, vx: f32, vy: f32, maxSpeed: f32, maxForce: f32) -> vec2<f32> {
  let len = sqrt(dx * dx + dy * dy);
  if (len <= 1e-9) { return vec2<f32>(0.0, 0.0); }
  let k = maxSpeed / len;
  var fx = dx * k - vx;
  var fy = dy * k - vy;
  let fl = sqrt(fx * fx + fy * fy);
  if (fl > maxForce) {
    let s = maxForce / fl;
    fx = fx * s;
    fy = fy * s;
  }
  return vec2<f32>(fx, fy);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }

  let pos = posIn[i];
  let vel = velIn[i];

  var cx = i32(pos.x / params.cellSize);
  var cy = i32(pos.y / params.cellSize);
  if (cx < 0) { cx = 0; } else if (cx >= i32(params.gridWidth)) { cx = i32(params.gridWidth) - 1; }
  if (cy < 0) { cy = 0; } else if (cy >= i32(params.gridHeight)) { cy = i32(params.gridHeight) - 1; }

  var sx = 0.0;
  var sy = 0.0;
  var ax = 0.0;
  var ay = 0.0;
  var cohx = 0.0;
  var cohy = 0.0;
  var count = 0u;
  var scount = 0u;

  let p2 = params.perception * params.perception;
  let sep2 = params.separationRadius * params.separationRadius;
  let hw = params.width * 0.5;
  let hh = params.height * 0.5;

  for (var gy = -1; gy <= 1; gy = gy + 1) {
    var wy = cy + gy;
    if (wy < 0) { wy = wy + i32(params.gridHeight); }
    else if (wy >= i32(params.gridHeight)) { wy = wy - i32(params.gridHeight); }
    for (var gx = -1; gx <= 1; gx = gx + 1) {
      var wx = cx + gx;
      if (wx < 0) { wx = wx + i32(params.gridWidth); }
      else if (wx >= i32(params.gridWidth)) { wx = wx - i32(params.gridWidth); }
      let c = u32(wy) * params.gridWidth + u32(wx);
      var begin = gridOffset[c];
      if (begin > params.count) { begin = params.count; }
      var to = gridOffset[c + 1];
      if (to > params.count) { to = params.count; }
      if (to < begin) { to = begin; }
      for (var k = begin; k < to; k = k + 1) {
        let j = sortedId[k];
        if (j == i) { continue; }
        let otherPos = sortedPos[k];
        let otherVel = sortedVel[k];
        var dx = otherPos.x - pos.x;
        var dy = otherPos.y - pos.y;
        if (dx > hw) { dx = dx - params.width; }
        else if (dx < -hw) { dx = dx + params.width; }
        if (dy > hh) { dy = dy - params.height; }
        else if (dy < -hh) { dy = dy + params.height; }
        let d2 = dx * dx + dy * dy;
        if (d2 > 0.0 && d2 < p2) {
          count = count + 1u;
          ax = ax + otherVel.x;
          ay = ay + otherVel.y;
          cohx = cohx + dx;
          cohy = cohy + dy;
          if (d2 < sep2) {
            let inv = 1.0 / d2;
            sx = sx - dx * inv;
            sy = sy - dy * inv;
            scount = scount + 1u;
          }
        }
      }
    }
  }

  var fx = 0.0;
  var fy = 0.0;
  if (scount > 0u) {
    let invS = 1.0 / f32(scount);
    let s = steerInto(sx * invS, sy * invS, vel.x, vel.y, params.maxSpeed, params.maxForce);
    fx = fx + s.x * params.wSep;
    fy = fy + s.y * params.wSep;
  }
  if (count > 0u) {
    let invC = 1.0 / f32(count);
    let a = steerInto(ax * invC, ay * invC, vel.x, vel.y, params.maxSpeed, params.maxForce);
    fx = fx + a.x * params.wAlign;
    fy = fy + a.y * params.wAlign;
    let coh = steerInto(cohx * invC, cohy * invC, vel.x, vel.y, params.maxSpeed, params.maxForce);
    fx = fx + coh.x * params.wCoh;
    fy = fy + coh.y * params.wCoh;
  }

  let fl = sqrt(fx * fx + fy * fy);
  if (fl > params.maxForce) {
    let s = params.maxForce / fl;
    fx = fx * s;
    fy = fy * s;
  }

  var nvx = vel.x + fx;
  var nvy = vel.y + fy;
  let speed = sqrt(nvx * nvx + nvy * nvy);
  if (speed > params.maxSpeed) {
    let s = params.maxSpeed / speed;
    nvx = nvx * s;
    nvy = nvy * s;
  }

  if (params.mouseActive > 0.5) {
    let mdx = pos.x - params.mouseX;
    let mdy = pos.y - params.mouseY;
    let md2 = mdx * mdx + mdy * mdy;
    let mr2 = params.mouseRadius * params.mouseRadius;
    if (md2 > 0.0 && md2 < mr2) {
      let md = sqrt(md2);
      let t = (params.mouseRadius - md) / params.mouseRadius;
      let rep = t * params.mouseStrength;
      nvx = nvx + (mdx / md) * rep;
      nvy = nvy + (mdy / md) * rep;
      let sp = sqrt(nvx * nvx + nvy * nvy);
      if (sp > params.maxSpeed) {
        let s = params.maxSpeed / sp;
        nvx = nvx * s;
        nvy = nvy * s;
      }
    }
  }

  var px = pos.x + nvx;
  var py = pos.y + nvy;
  if (params.width > 0.0) {
    px = px - floor(px / params.width) * params.width;
    if (px < 0.0) { px = px + params.width; }
  }
  if (params.height > 0.0) {
    py = py - floor(py / params.height) * params.height;
    if (py < 0.0) { py = py + params.height; }
  }

  posOut[i] = vec2<f32>(px, py);
  velOut[i] = vec2<f32>(nvx, nvy);
}
`;

  const renderShader = `
struct Params {
  count: u32,
  gridWidth: u32,
  gridHeight: u32,
  cells: u32,
  width: f32,
  height: f32,
  cellSize: f32,
  perception: f32,
  separationRadius: f32,
  maxSpeed: f32,
  maxForce: f32,
  wSep: f32,
  wAlign: f32,
  wCoh: f32,
  dt: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> velocities: array<vec2<f32>>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  let p = positions[ii];
  let v = velocities[ii];
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0)
  );
  let c = corners[vi];
  let angle = atan2(v.y, v.x);
  let ca = cos(angle);
  let sa = sin(angle);
  let rotated = vec2<f32>(c.x * ca - c.y * sa, c.x * sa + c.y * ca) * 4.0;
  let world = p + rotated;
  let clipX = world.x / params.width * 2.0 - 1.0;
  let clipY = 1.0 - world.y / params.height * 2.0;
  var out: VSOut;
  out.pos = vec4<f32>(clipX, clipY, 0.0, 1.0);
  let speed = length(v);
  out.color = vec3<f32>(0.4 + speed / params.maxSpeed * 0.6, 0.9, 1.0);
  return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  return vec4<f32>(in.color, 0.95);
}
`;

  function el(id) { return document.getElementById(id); }

  function writeParams(device, buffer, count) {
    const params = new ArrayBuffer(paramsSize);
    const u = new Uint32Array(params);
    const f = new Float32Array(params);
    u[0] = count;
    u[1] = WG_GW;
    u[2] = WG_GH;
    u[3] = WG_CELLS;
    f[4] = WG_W;
    f[5] = WG_H;
    f[6] = WG_CELL;
    f[7] = 28;
    f[8] = 14;
    f[9] = 2.6;
    f[10] = 0.06;
    f[11] = 1.7;
    f[12] = 1.0;
    f[13] = 0.9;
    f[14] = 1 / 60;
    const mouseActive = wgState.mouseFlee && wgState.mouse.active ? 1 : 0;
    f[15] = mouseActive ? wgState.mouse.x : 0;
    f[16] = mouseActive ? wgState.mouse.y : 0;
    f[17] = 120;
    f[18] = 1.2;
    f[19] = mouseActive;
    f[20] = 0;
    f[21] = 0;
    f[22] = 0;
    f[23] = 0;
    device.queue.writeBuffer(buffer, 0, params);
  }

  async function initWebGPU() {
    if (wgState.device) return;
    const canvas = el('webgpu-canvas');
    if (!canvas) throw new Error('No existe #webgpu-canvas');
    if (!navigator.gpu) throw new Error('WebGPU no disponible');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No se pudo obtener adapter WebGPU');
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage)
      }
    });
    const format = navigator.gpu.getPreferredCanvasFormat();
    const context = canvas.getContext('webgpu');
    context.configure({ device, format, alphaMode: 'opaque' });

    wgState.device = device;
    wgState.context = context;
    wgState.format = format;
    wgState.canvas = canvas;

    const maxBytes = WG_MAX_BOIDS * 8;
    const maxIds = WG_MAX_BOIDS * 4;
    const gridBytes = WG_CELLS * 4;
    const gridOffsetBytes = (WG_CELLS + 1) * 4;

    wgState.currentPos = makeStorageBuffer(device, maxBytes);
    wgState.currentVel = makeStorageBuffer(device, maxBytes);
    wgState.nextPos = makeStorageBuffer(device, maxBytes);
    wgState.nextVel = makeStorageBuffer(device, maxBytes);
    wgState.sortedPos = makeStorageBuffer(device, maxBytes);
    wgState.sortedVel = makeStorageBuffer(device, maxBytes);
    wgState.sortedId = makeStorageBuffer(device, maxIds);
    wgState.gridCount = makeStorageBuffer(device, gridBytes);
    wgState.gridOffset = makeStorageBuffer(device, gridOffsetBytes);
    wgState.gridCursor = makeStorageBuffer(device, gridBytes);
    wgState.paramsBuffer = makeParamsBuffer(device);
    wgState.staging = device.createBuffer({ size: (WG_CELLS + 1) * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    wgState.debugStaging = device.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    const computeBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
      ]
    });

    const renderBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }
      ]
    });

    wgState.computeBindGroupLayout = computeBindGroupLayout;
    wgState.renderBindGroupLayout = renderBindGroupLayout;

    function makeComputePipeline(code, entry = 'main') {
      const module = device.createShaderModule({ code });
      return device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [computeBindGroupLayout] }),
        compute: { module, entryPoint: entry }
      });
    }

    wgState.clearPipeline = makeComputePipeline(clearGridShader);
    wgState.countPipeline = makeComputePipeline(countGridShader);

    const prefixBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
      ]
    });
    const prefixModule = device.createShaderModule({ code: prefixShader });
    wgState.prefixPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [prefixBindGroupLayout] }),
      compute: { module: prefixModule, entryPoint: 'main' }
    });
    wgState.prefixBindGroupLayout = prefixBindGroupLayout;
    wgState.prefixBindGroup = device.createBindGroup({
      layout: prefixBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: wgState.paramsBuffer } },
        { binding: 1, resource: { buffer: wgState.gridCount } },
        { binding: 2, resource: { buffer: wgState.gridOffset } },
        { binding: 3, resource: { buffer: wgState.gridCursor } }
      ]
    });
    wgState.scatterPipeline = makeComputePipeline(scatterShader);
    wgState.updatePipeline = makeComputePipeline(updateShader);



    const renderModule = device.createShaderModule({ code: renderShader });
    wgState.renderPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderBindGroupLayout] }),
      vertex: { module: renderModule, entryPoint: 'vs_main' },
      fragment: { module: renderModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' }
    });

    wgState.running = false;
    resetWebGPU();
  }

  function makeComputeBindGroup(device, currentPos, currentVel, nextPos, nextVel) {
    return device.createBindGroup({
      layout: wgState.computeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: wgState.paramsBuffer } },
        { binding: 1, resource: { buffer: currentPos } },
        { binding: 2, resource: { buffer: currentVel } },
        { binding: 3, resource: { buffer: nextPos } },
        { binding: 4, resource: { buffer: nextVel } },
        { binding: 5, resource: { buffer: wgState.sortedPos } },
        { binding: 6, resource: { buffer: wgState.sortedVel } },
        { binding: 7, resource: { buffer: wgState.sortedId } },
        { binding: 8, resource: { buffer: wgState.gridCount } },
        { binding: 9, resource: { buffer: wgState.gridOffset } },
        { binding: 10, resource: { buffer: wgState.gridCursor } }
      ]
    });
  }

  function makeRenderBindGroup(device, currentPos, currentVel) {
    return device.createBindGroup({
      layout: wgState.renderBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: wgState.paramsBuffer } },
        { binding: 1, resource: { buffer: currentPos } },
        { binding: 2, resource: { buffer: currentVel } }
      ]
    });
  }

  function resetWebGPU() {
    const n = wgState.count;
    const { pos, vel } = generateInitial(n);
    wgState.device.queue.writeBuffer(wgState.currentPos, 0, pos);
    wgState.device.queue.writeBuffer(wgState.currentVel, 0, vel);
    wgState.device.queue.writeBuffer(wgState.nextPos, 0, pos);
    wgState.device.queue.writeBuffer(wgState.nextVel, 0, vel);
  }

  async function stepWebGPU() {
    const device = wgState.device;
    const count = wgState.count;
    writeParams(device, wgState.paramsBuffer, count);

    // Clear grid
    let encoder = device.createCommandEncoder();
    let pass = encoder.beginComputePass();
    pass.setPipeline(wgState.clearPipeline);
    pass.setBindGroup(0, makeComputeBindGroup(device, wgState.currentPos, wgState.currentVel, wgState.nextPos, wgState.nextVel));
    pass.dispatchWorkgroups(Math.ceil(WG_CELLS / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Count
    encoder = device.createCommandEncoder();
    pass = encoder.beginComputePass();
    pass.setPipeline(wgState.countPipeline);
    pass.setBindGroup(0, makeComputeBindGroup(device, wgState.currentPos, wgState.currentVel, wgState.nextPos, wgState.nextVel));
    pass.dispatchWorkgroups(Math.ceil(count / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Prefix sum on GPU (no CPU readback)
    encoder = device.createCommandEncoder();
    pass = encoder.beginComputePass();
    pass.setPipeline(wgState.prefixPipeline);
    pass.setBindGroup(0, wgState.prefixBindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Scatter
    encoder = device.createCommandEncoder();
    pass = encoder.beginComputePass();
    pass.setPipeline(wgState.scatterPipeline);
    pass.setBindGroup(0, makeComputeBindGroup(device, wgState.currentPos, wgState.currentVel, wgState.nextPos, wgState.nextVel));
    pass.dispatchWorkgroups(Math.ceil(count / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Update
    encoder = device.createCommandEncoder();
    pass = encoder.beginComputePass();
    pass.setPipeline(wgState.updatePipeline);
    pass.setBindGroup(0, makeComputeBindGroup(device, wgState.currentPos, wgState.currentVel, wgState.nextPos, wgState.nextVel));
    pass.dispatchWorkgroups(Math.ceil(count / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Swap
    const oldPos = wgState.currentPos;
    const oldVel = wgState.currentVel;
    wgState.currentPos = wgState.nextPos;
    wgState.currentVel = wgState.nextVel;
    wgState.nextPos = oldPos;
    wgState.nextVel = oldVel;
  }

  async function renderWebGPU() {
    const device = wgState.device;
    const context = wgState.context;
    const textureView = context.getCurrentTexture().createView();
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: textureView,
        clearValue: { r: 0.05, g: 0.08, b: 0.14, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store'
      }]
    });
    pass.setPipeline(wgState.renderPipeline);
    pass.setBindGroup(0, makeRenderBindGroup(device, wgState.currentPos, wgState.currentVel));
    pass.draw(6, wgState.count);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  async function frame() {
    if (!wgState.running) return;
    const now = performance.now();
    try {
      await stepWebGPU();
      await renderWebGPU();
    } catch (e) {
      console.error('frame error', e && e.message ? e.message : e);
    }

    wgState.frames++;
    if (now - wgState.lastFpsTime >= 1000) {
      const fps = wgState.frames * 1000 / (now - wgState.lastFpsTime);
      const fpsEl = document.getElementById('webgpu-fps');
      if (fpsEl) fpsEl.textContent = fps.toFixed(1);
      wgState.frames = 0;
      wgState.lastFpsTime = now;
    }
    wgState.rafId = requestAnimationFrame(frame);
  }

  async function startWebGPU() {
    const status = document.getElementById('webgpu-status');
    try {
      if (!wgState.device) await initWebGPU();
      wgState.count = parseInt(document.getElementById('webgpu-count').value, 10);
      resetWebGPU();
      if (!wgState.running) {
        wgState.running = true;
        wgState.frames = 0;
        wgState.lastFpsTime = performance.now();
        wgState.rafId = requestAnimationFrame(frame);
      }
      if (status) status.textContent = 'WebGPU activo con ' + wgState.count.toLocaleString() + ' boids.';
    } catch (err) {
      if (status) status.textContent = 'Error WebGPU: ' + err.message;
      console.error(err);
    }
  }

  function stopWebGPU() {
    wgState.running = false;
    if (wgState.rafId) cancelAnimationFrame(wgState.rafId);
    wgState.rafId = null;
    const status = document.getElementById('webgpu-status');
    if (status) status.textContent = 'WebGPU pausado.';
  }

  function resetWebGPUAndCount() {
    if (!wgState.device) return;
    wgState.count = parseInt(document.getElementById('webgpu-count').value, 10);
    resetWebGPU();
    const status = document.getElementById('webgpu-status');
    if (status) status.textContent = 'Reiniciado con ' + wgState.count.toLocaleString() + ' boids.';
  }

  window.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('webgpu-canvas');
    if (canvas) {
      canvas.addEventListener('mousemove', (ev) => {
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        wgState.mouse.x = (ev.clientX - rect.left) * scaleX;
        wgState.mouse.y = (ev.clientY - rect.top) * scaleY;
        wgState.mouse.active = true;
      });
      canvas.addEventListener('mouseenter', () => { wgState.mouse.active = true; });
      canvas.addEventListener('mouseleave', () => { wgState.mouse.active = false; });
    }
    const mouseFleeBox = document.getElementById('webgpu-mouse-flee');
    if (mouseFleeBox) {
      mouseFleeBox.addEventListener('change', (ev) => {
        wgState.mouseFlee = !!ev.target.checked;
      });
    }

    const startBtn = document.getElementById('webgpu-start');
    const stopBtn = document.getElementById('webgpu-stop');
    const resetBtn = document.getElementById('webgpu-reset');
    const countInput = document.getElementById('webgpu-count');
    const countLabel = document.getElementById('webgpu-count-label');
    if (countInput && countLabel) {
      countInput.addEventListener('input', (ev) => {
        countLabel.textContent = parseInt(ev.target.value, 10).toLocaleString();
      });
    }
    if (startBtn) startBtn.addEventListener('click', startWebGPU);
    if (stopBtn) stopBtn.addEventListener('click', stopWebGPU);
    if (resetBtn) resetBtn.addEventListener('click', resetWebGPUAndCount);
  });
})();
