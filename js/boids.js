/**
 * Motor Boids en JavaScript. Es la traducción línea a línea de `src/lib.rs`:
 * mismos parámetros, misma rejilla espacial, mismo orden de operaciones.
 *
 * Se usa Float32Array para el estado (como Rust usa f32). Las operaciones
 * intermedias en JS son f64; está documentado en el README.
 */
(function (global) {
  'use strict';

  function steerInto(dx, dy, vx, vy, maxSpeed, maxForce, out) {
    var len = Math.sqrt(dx * dx + dy * dy);
    if (len <= 1e-9) {
      out[0] = 0;
      out[1] = 0;
      return;
    }
    var k = maxSpeed / len;
    var fx = dx * k - vx;
    var fy = dy * k - vy;
    var fl = Math.sqrt(fx * fx + fy * fy);
    if (fl > maxForce) {
      var s = maxForce / fl;
      fx *= s;
      fy *= s;
    }
    out[0] = fx;
    out[1] = fy;
  }

  function BoidsJS(cap, cfg) {
    this.cap = cap;
    this.w = cfg.width;
    this.h = cfg.height;
    this.halfW = this.w * 0.5;
    this.halfH = this.h * 0.5;
    this.cell = cfg.perception;
    this.gw = Math.max(3, Math.floor(this.w / this.cell));
    this.gh = Math.max(3, Math.floor(this.h / this.cell));
    this.p2 = cfg.perception * cfg.perception;
    this.sep2 = cfg.separationRadius * cfg.separationRadius;
    this.maxSpeed = cfg.maxSpeed;
    this.maxForce = cfg.maxForce;
    this.ws = cfg.weightSeparation;
    this.wa = cfg.weightAlignment;
    this.wc = cfg.weightCohesion;

    this.x = new Float32Array(cap);
    this.y = new Float32Array(cap);
    this.vx = new Float32Array(cap);
    this.vy = new Float32Array(cap);
    this.nx = new Float32Array(cap);
    this.ny = new Float32Array(cap);
    this.nvx = new Float32Array(cap);
    this.nvy = new Float32Array(cap);
    this.cellOf = new Int32Array(cap);
    this.counts = new Int32Array(this.gw * this.gh);
    this.start = new Int32Array(this.gw * this.gh + 1);
    this.cursor = new Int32Array(this.gw * this.gh);
    this.order = new Int32Array(cap);
    this.scratch = new Float32Array(2);
  }

  // startIndex/endIndex permiten que un worker calcule solo su porción
  // manteniendo la rejilla construida sobre los n boids completos.
  BoidsJS.prototype.step = function (n, startIndex, endIndex) {
    if (n > this.cap) n = this.cap;
    if (startIndex === undefined) startIndex = 0;
    if (endIndex === undefined) endIndex = n;

    var x = this.x, y = this.y, vx = this.vx, vy = this.vy;
    var nx = this.nx, ny = this.ny, nvx = this.nvx, nvy = this.nvy;
    var cellOf = this.cellOf, counts = this.counts, start = this.start;
    var cursor = this.cursor, order = this.order, scratch = this.scratch;
    var w = this.w, h = this.h, hw = this.halfW, hh = this.halfH;
    var cell = this.cell, gw = this.gw, gh = this.gh;
    var p2 = this.p2, sep2 = this.sep2;
    var maxSpeed = this.maxSpeed, maxForce = this.maxForce;
    var ws = this.ws, wa = this.wa, wc = this.wc;
    var i, j, k;

    // 1. Rejilla CSR: counting sort por celda; el vecindario se lee después
    //    de forma contigua en `order` en vez de seguir punteros dispersos.
    counts.fill(0);
    for (i = 0; i < n; i++) {
      var cx0 = (x[i] / cell) | 0;
      if (cx0 < 0) cx0 = 0; else if (cx0 >= gw) cx0 = gw - 1;
      var cy0 = (y[i] / cell) | 0;
      if (cy0 < 0) cy0 = 0; else if (cy0 >= gh) cy0 = gh - 1;
      var c0 = cy0 * gw + cx0;
      cellOf[i] = c0;
      counts[c0]++;
    }
    start[0] = 0;
    var cells = gw * gh;
    for (var c = 0; c < cells; c++) {
      start[c + 1] = start[c] + counts[c];
      cursor[c] = start[c];
    }
    for (i = 0; i < n; i++) {
      var ci = cellOf[i];
      var ki = cursor[ci];
      order[ki] = i;
      cursor[ci] = ki + 1;
    }

    // 2. Fuerzas sobre el estado sin modificar (solo el rango asignado).
    for (i = startIndex; i < endIndex; i++) {
      var xi = x[i], yi = y[i], vxi = vx[i], vyi = vy[i];
      var cx = (xi / cell) | 0;
      if (cx < 0) cx = 0; else if (cx >= gw) cx = gw - 1;
      var cy = (yi / cell) | 0;
      if (cy < 0) cy = 0; else if (cy >= gh) cy = gh - 1;

      var sx = 0, sy = 0, ax = 0, ay = 0, cohx = 0, cohy = 0;
      var count = 0, scount = 0;

      for (var gy = -1; gy <= 1; gy++) {
        // cx/cy están en [0, gw/gh) y gy solo vale -1, 0 o 1: con un solo
        // ajuste basta. Evitamos la división entera que implica `%`.
        var wy = cy + gy;
        if (wy < 0) wy += gh; else if (wy >= gh) wy -= gh;
        for (var gx = -1; gx <= 1; gx++) {
          var wx = cx + gx;
          if (wx < 0) wx += gw; else if (wx >= gw) wx -= gw;
          var c = wy * gw + wx;
          var from = start[c], to = start[c + 1];
          for (k = from; k < to; k++) {
            j = order[k];
            if (j !== i) {
              var dx = x[j] - xi;
              if (dx > hw) dx -= w; else if (dx < -hw) dx += w;
              var dy = y[j] - yi;
              if (dy > hh) dy -= h; else if (dy < -hh) dy += h;
              var d2 = dx * dx + dy * dy;
              if (d2 > 0 && d2 < p2) {
                count++;
                ax += vx[j];
                ay += vy[j];
                cohx += dx;
                cohy += dy;
                if (d2 < sep2) {
                  var inv = 1 / d2;
                  sx -= dx * inv;
                  sy -= dy * inv;
                  scount++;
                }
              }
            }
          }
        }
      }

      var fx = 0, fy = 0;
      if (scount > 0) {
        var invS = 1 / scount;
        steerInto(sx * invS, sy * invS, vxi, vyi, maxSpeed, maxForce, scratch);
        fx += scratch[0] * ws;
        fy += scratch[1] * ws;
      }
      if (count > 0) {
        var invC = 1 / count;
        steerInto(ax * invC, ay * invC, vxi, vyi, maxSpeed, maxForce, scratch);
        fx += scratch[0] * wa;
        fy += scratch[1] * wa;
        steerInto(cohx * invC, cohy * invC, vxi, vyi, maxSpeed, maxForce, scratch);
        fx += scratch[0] * wc;
        fy += scratch[1] * wc;
      }

      var fl = Math.sqrt(fx * fx + fy * fy);
      if (fl > maxForce) {
        var fs = maxForce / fl;
        fx *= fs;
        fy *= fs;
      }

      var nvxi = vxi + fx;
      var nvyi = vyi + fy;
      var speed = Math.sqrt(nvxi * nvxi + nvyi * nvyi);
      if (speed > maxSpeed) {
        var ss = maxSpeed / speed;
        nvxi *= ss;
        nvyi *= ss;
      }

      var px = xi + nvxi;
      var py = yi + nvyi;
      if (px < 0) px += w; else if (px >= w) px -= w;
      if (py < 0) py += h; else if (py >= h) py -= h;

      nvx[i] = nvxi;
      nvy[i] = nvyi;
      nx[i] = px;
      ny[i] = py;
    }

    // 3. Publicar resultados (solo el rango asignado).
    for (i = startIndex; i < endIndex; i++) {
      x[i] = nx[i];
      y[i] = ny[i];
      vx[i] = nvx[i];
      vy[i] = nvy[i];
    }
  };

  global.BoidsJS = BoidsJS;

  // El worker se crea desde un Blob (file:// bloquea new Worker('archivo.js')),
  // así que necesita el código fuente del motor como texto.
  global.BoidsJSSource = function () {
    return steerInto.toString() + '\n' +
      BoidsJS.toString() + '\n' +
      'BoidsJS.prototype.step = ' + BoidsJS.prototype.step.toString() + ';';
  };
})(window);
