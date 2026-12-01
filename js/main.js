(function () {
  'use strict';

  // Parámetros compartidos por ambos motores (idénticos a src/lib.rs).
  var CFG = {
    width: 960,
    height: 600,
    perception: 28,
    separationRadius: 14,
    maxSpeed: 2.6,
    maxForce: 0.06,
    weightSeparation: 1.7,
    weightAlignment: 1.0,
    weightCohesion: 0.9,
    maxBoids: 96000
  };

  var BENCH_REPS = 3;
  var CHUNK = 25;
  var WORKER_COUNT = Math.min(Math.max(navigator.hardwareConcurrency || 2, 2), 8);

  var state = {
    count: 2000,
    benchSteps: 300,
    fpsSteps: 120,
    engine: 'js',
    multithread: false,
    paused: false,
    benchmarking: false,
    fpsProbing: false,
    mouseFlee: false,
    steps: 0
  };

  var engines = {};
  var workers = [];
  var workerBuffers = [];
  var workerReady = null;
  var waiters = new Map();
  var messageId = 0;
  var initial = {};
  var app, container, texture;
  var particles = [];
  var samples = [];
  var lastUiUpdate = 0;
  var lastFpsTime = 0;
  var lastFpsSteps = 0;
  var fpsProbe = null;
  var mouse = { x: 0, y: 0, active: false };

  var PALETTE = [0x67e8f9, 0x7dd3fc, 0xa5b4fc, 0x93c5fd, 0x5eead4];

  function el(id) {
    return document.getElementById(id);
  }

  function mulberry32(a) {
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeArrowTexture() {
    try {
      var c = document.createElement('canvas');
      c.width = 16;
      c.height = 16;
      var g = c.getContext('2d');
      g.fillStyle = '#ffffff';
      g.beginPath();
      g.moveTo(15, 8);
      g.lineTo(2, 2);
      g.lineTo(5, 8);
      g.lineTo(2, 14);
      g.closePath();
      g.fill();
      return PIXI.Texture.from(c);
    } catch (e) {
      return PIXI.Texture.WHITE;
    }
  }

  function createRustEngine() {
    var ex = window.BoidsWasm.exports;
    var ptr = ex.boids_create(
      CFG.maxBoids,
      CFG.width,
      CFG.height,
      CFG.perception,
      CFG.separationRadius,
      CFG.maxSpeed,
      CFG.maxForce,
      CFG.weightSeparation,
      CFG.weightAlignment,
      CFG.weightCohesion
    );
    var buffer = ex.memory.buffer;
    return {
      x: new Float32Array(buffer, ex.boids_x(ptr), CFG.maxBoids),
      y: new Float32Array(buffer, ex.boids_y(ptr), CFG.maxBoids),
      vx: new Float32Array(buffer, ex.boids_vx(ptr), CFG.maxBoids),
      vy: new Float32Array(buffer, ex.boids_vy(ptr), CFG.maxBoids),
      step: function (n, start, end) {
        ex.boids_step_range(
          ptr,
          n,
          start === undefined ? 0 : start,
          end === undefined ? n : end
        );
      }
    };
  }

  // Este código se convierte a texto y se ejecuta dentro de cada worker.
  // Recibe CFG, BOIDS_WASM_BASE64 y BoidsJSSource inyectados antes.
  function workerMain() {
    var engines = null;

    function init() {
      var bin = atob(BOIDS_WASM_BASE64);
      var bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      var ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
      var ptr = ex.boids_create(
        CFG.maxBoids, CFG.width, CFG.height, CFG.perception, CFG.separationRadius,
        CFG.maxSpeed, CFG.maxForce, CFG.weightSeparation, CFG.weightAlignment, CFG.weightCohesion
      );
      var buffer = ex.memory.buffer;
      var rust = {
        x: new Float32Array(buffer, ex.boids_x(ptr), CFG.maxBoids),
        y: new Float32Array(buffer, ex.boids_y(ptr), CFG.maxBoids),
        vx: new Float32Array(buffer, ex.boids_vx(ptr), CFG.maxBoids),
        vy: new Float32Array(buffer, ex.boids_vy(ptr), CFG.maxBoids),
        step: function (n, s, e) { ex.boids_step_range(ptr, n, s, e); }
      };
      engines = { js: new BoidsJS(CFG.maxBoids, CFG), rust: rust };
      self.postMessage({ type: 'ready' });
    }

    self.onmessage = function (ev) {
      var d = ev.data;
      if (d.type === 'init') {
        init();
        return;
      }
      if (d.type !== 'step') return;

      var e = engines[d.engine];
      var n = d.n;
      e.x.set(new Float32Array(d.xb, 0, n));
      e.y.set(new Float32Array(d.yb, 0, n));
      e.vx.set(new Float32Array(d.vxB, 0, n));
      e.vy.set(new Float32Array(d.vyB, 0, n));
      e.step(n, d.start, d.end);

      var xb = new Float32Array(d.xb, 0, n);
      var yb = new Float32Array(d.yb, 0, n);
      var vxB = new Float32Array(d.vxB, 0, n);
      var vyB = new Float32Array(d.vyB, 0, n);
      for (var i = d.start; i < d.end; i++) {
        xb[i] = e.x[i];
        yb[i] = e.y[i];
        vxB[i] = e.vx[i];
        vyB[i] = e.vy[i];
      }
      self.postMessage(
        { type: 'done', token: d.token, xb: d.xb, yb: d.yb, vxB: d.vxB, vyB: d.vyB },
        [d.xb, d.yb, d.vxB, d.vyB]
      );
    };
  }

  function ensureWorkers() {
    if (workerReady) return workerReady;
    if (workers.length === WORKER_COUNT) return Promise.resolve();

    var source = [
      'var CFG = ' + JSON.stringify(CFG) + ';',
      'var BOIDS_WASM_BASE64 = ' + JSON.stringify(window.BOIDS_WASM_BASE64) + ';',
      window.BoidsJSSource(),
      '(' + workerMain.toString() + ')();'
    ].join('\n');
    var url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));

    workerReady = new Promise(function (resolve, reject) {
      var ready = 0;
      for (var i = 0; i < WORKER_COUNT; i++) {
        var w = new Worker(url);
        w.onmessage = function (ev) {
          var d = ev.data;
          if (d.type === 'ready') {
            ready++;
            if (ready === WORKER_COUNT) resolve();
          } else if (d.type === 'done') {
            var waiter = waiters.get(d.token);
            if (waiter) {
              waiters.delete(d.token);
              waiter(d);
            }
          }
        };
        w.onerror = function (ev) {
          workerReady = null;
          reject(new Error(ev.message || 'Error en worker'));
        };
        w.postMessage({ type: 'init' });
        workers.push(w);
      }
    });
    return workerReady;
  }

  // Un paso paralelo: todos los workers reciben el estado completo, calculan
  // su rango y devuelven ese rango. El coste de copia se incluye en la medición.
  function parallelStep(engineName, count) {
    return ensureWorkers().then(function () {
      var e = engines[engineName];
      var slice = Math.ceil(count / WORKER_COUNT);
      var token = ++messageId;
      var promises = [];

      for (var i = 0; i < WORKER_COUNT; i++) {
        var start = i * slice;
        if (start >= count) break;
        var end = Math.min(count, start + slice);
        var b = workerBuffers[i];
        if (!b || b.n !== count) {
          b = workerBuffers[i] = {
            n: count,
            xb: new ArrayBuffer(count * 4),
            yb: new ArrayBuffer(count * 4),
            vxB: new ArrayBuffer(count * 4),
            vyB: new ArrayBuffer(count * 4)
          };
        }
        new Float32Array(b.xb, 0, count).set(e.x.subarray(0, count));
        new Float32Array(b.yb, 0, count).set(e.y.subarray(0, count));
        new Float32Array(b.vxB, 0, count).set(e.vx.subarray(0, count));
        new Float32Array(b.vyB, 0, count).set(e.vy.subarray(0, count));

        let id = token + ':' + i;
        promises.push(new Promise(function (resolve) { waiters.set(id, resolve); }));
        workers[i].postMessage({
          type: 'step', engine: engineName, n: count, start: start, end: end, token: id,
          xb: b.xb, yb: b.yb, vxB: b.vxB, vyB: b.vyB
        }, [b.xb, b.yb, b.vxB, b.vyB]);
        workerBuffers[i] = null;
      }

      return Promise.all(promises).then(function (replies) {
        for (var i = 0; i < replies.length; i++) {
          var d = replies[i];
          var start = i * slice;
          var end = Math.min(count, start + slice);
          // El offset del constructor Float32Array es en BYTES; usa vistas
          // completas y subarray (en elementos) para evitar el error.
          e.x.set(new Float32Array(d.xb).subarray(start, end), start);
          e.y.set(new Float32Array(d.yb).subarray(start, end), start);
          e.vx.set(new Float32Array(d.vxB).subarray(start, end), start);
          e.vy.set(new Float32Array(d.vyB).subarray(start, end), start);
          workerBuffers[i] = { n: count, xb: d.xb, yb: d.yb, vxB: d.vxB, vyB: d.vyB };
        }
      });
    });
  }

  function buildParticles(n) {
    var list = container.particleChildren;
    list.length = 0;
    var batch = [];
    for (var i = 0; i < n; i++) {
      batch.push(
        new PIXI.Particle({
          texture: texture,
          x: 0,
          y: 0,
          anchorX: 0.5,
          anchorY: 0.5,
          scaleX: 0.8,
          scaleY: 0.8,
          tint: PALETTE[i % PALETTE.length],
          alpha: 0.95
        })
      );
    }
    for (var j = 0; j < batch.length; j++) list.push(batch[j]);
    container.update();
    particles = list;
  }

  function generateInitialState() {
    var rnd = mulberry32(0x5eed1234);
    var n = state.count;
    initial.x = new Float32Array(n);
    initial.y = new Float32Array(n);
    initial.vx = new Float32Array(n);
    initial.vy = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      initial.x[i] = rnd() * CFG.width;
      initial.y[i] = rnd() * CFG.height;
      var angle = rnd() * Math.PI * 2;
      var speed = CFG.maxSpeed * (0.4 + rnd() * 0.3);
      initial.vx[i] = Math.cos(angle) * speed;
      initial.vy[i] = Math.sin(angle) * speed;
    }
  }

  function seedEngine(engine) {
    engine.x.set(initial.x);
    engine.y.set(initial.y);
    engine.vx.set(initial.vx);
    engine.vy.set(initial.vy);
  }

  function resetSimulation() {
    generateInitialState();
    seedEngine(engines.js);
    seedEngine(engines.rust);
    buildParticles(state.count);
    state.steps = 0;
    samples.length = 0;
    resetFps();
    syncParticles();
    el('stat-steps').textContent = '0';
  }

  function resetFps() {
    lastFpsTime = 0;
    lastFpsSteps = 0;
    lastUiUpdate = 0;
    el('stat-fps').textContent = '—';
  }

  function syncParticles() {
    var e = engines[state.engine];
    var n = state.count;
    for (var i = 0; i < n; i++) {
      var p = particles[i];
      p.x = e.x[i];
      p.y = e.y[i];
      p.rotation = Math.atan2(e.vy[i], e.vx[i]);
    }
  }

  function setEngine(name) {
    state.engine = name;
    el('engine-js').classList.toggle('active', name === 'js');
    el('engine-rust').classList.toggle('active', name === 'rust');
    el('stat-engine').textContent = name === 'js' ? 'JavaScript' : 'Rust → WASM';
    samples.length = 0;
    resetFps();
    syncParticles();
  }

  function updateThreadButton() {
    var b = el('btn-thread');
    b.innerHTML = state.multithread
      ? 'Multihilo: ON (' + WORKER_COUNT + ') <kbd>3</kbd>'
      : 'Multihilo: OFF <kbd>3</kbd>';
    b.classList.toggle('active', state.multithread);
  }

  function toggleMultithread() {
    if (state.benchmarking) return;
    if (state.multithread) {
      state.multithread = false;
      updateThreadButton();
      setStatus('Multihilo desactivado.', false);
      return;
    }
    setStatus('Iniciando ' + WORKER_COUNT + ' workers…', true);
    ensureWorkers().then(function () {
      state.multithread = true;
      updateThreadButton();
      setStatus(
        'Multihilo activo con ' + WORKER_COUNT +
        ' workers. La medición incluye la copia de datos.',
        false
      );
    }).catch(function (err) {
      updateThreadButton();
      setStatus('No se pudo activar el multihilo: ' + err.message, false);
      el('error').textContent = String(err.stack || err);
      el('error').hidden = false;
    });
  }

  // Cede el hilo entre bloques para que la UI siga respondiendo. Usamos
  // setTimeout en vez de requestAnimationFrame para no depender de que la
  // pestaña esté visible (y para que funcione bien en navegador headless).
  function nextFrame() {
    return new Promise(function (resolve) {
      setTimeout(resolve, 0);
    });
  }

  function setStatus(text, busy) {
    el('bench-status').textContent = text;
    el('btn-bench').disabled = !!busy;
    el('btn-thread').disabled = !!busy;
    el('btn-pause').disabled = !!busy;
    el('btn-reset').disabled = !!busy;
    el('btn-fps').disabled = !!busy;
    el('fps-steps').disabled = !!busy;
    el('bench-threads').disabled = !!busy;
    // Evita cambiar la carga de trabajo o el motor a mitad de la medición.
    el('engine-js').disabled = !!busy;
    el('engine-rust').disabled = !!busy;
    el('count').disabled = !!busy;
    el('steps').disabled = !!busy;
  }

  function renderResults(times, bothModes) {
    var modes = bothModes ? ['single', 'multi'] : [state.multithread ? 'multi' : 'single'];
    var data = {};
    var rows = '';

    function stats(key) {
      var arr = times[key];
      var best = Math.min.apply(null, arr);
      var avg = arr.reduce(function (a, b) { return a + b; }, 0) / arr.length;
      return { best: best, avg: avg, per: best / state.benchSteps };
    }
    function row(label, mode, s) {
      return '<tr><td>' + label + '</td><td>' + mode + '</td><td>' + s.best.toFixed(2) +
        ' ms</td><td>' + s.avg.toFixed(2) + ' ms</td><td>' + s.per.toFixed(4) + ' ms</td></tr>';
    }

    modes.forEach(function (mode) {
      var modeLabel = mode === 'multi' ? 'Multihilo (' + WORKER_COUNT + ')' : 'Secuencial';
      var js = stats('js|' + mode);
      var rs = stats('rust|' + mode);
      data['js|' + mode] = js;
      data['rust|' + mode] = rs;
      rows += row('JavaScript', modeLabel, js) + row('Rust → WASM', modeLabel, rs);
    });
    el('bench-body').innerHTML = rows;

    function bestOf(name) {
      var best = Infinity;
      modes.forEach(function (mode) { best = Math.min(best, data[name + '|' + mode].best); });
      return best;
    }
    var bestJs = bestOf('js');
    var bestRs = bestOf('rust');
    var factor = bestRs > 0 && bestJs > 0 ? bestJs / bestRs : 0;
    var verdict;
    if (factor === 0) {
      verdict = 'No se pudieron medir tiempos (0 ms).';
    } else if (factor >= 1) {
      verdict = 'Rust es ' + factor.toFixed(2) + '× más rápido que JS';
    } else {
      verdict = 'JS es ' + (1 / factor).toFixed(2) + '× más rápido que Rust';
    }
    var lines = [verdict + (bothModes ? ' (mejor modo de cada motor)' : '') +
      ' · mejor de ' + BENCH_REPS + ' repeticiones · ' +
      state.benchSteps + ' pasos × ' + state.count + ' boids'];
    if (bothModes) {
      function speedup(name) {
        var single = data[name + '|single'].best;
        var multi = data[name + '|multi'].best;
        return single > 0 && multi > 0 ? single / multi : 0;
      }
      lines.push('Multihilo vs secuencial: JS ' + speedup('js').toFixed(2) +
        '×, Rust ' + speedup('rust').toFixed(2) + '× (mayor = más rápido)');
    }
    el('bench-verdict').innerHTML = lines.join('<br>');
  }

  function runSteps(name, count, steps, multithread) {
    if (!multithread) {
      for (var i = 0; i < steps; i++) engines[name].step(count);
      return Promise.resolve();
    }
    var chain = Promise.resolve();
    for (var j = 0; j < steps; j++) {
      chain = chain.then(parallelStep.bind(null, name, count));
    }
    return chain;
  }

  function runBenchmark() {
    if (state.benchmarking) return;
    state.benchmarking = true;
    setStatus('Preparando benchmark…', true);
    var bothModes = el('bench-threads').checked;
    var modes = bothModes ? ['single', 'multi'] : [state.multithread ? 'multi' : 'single'];
    var pairs = [];
    modes.forEach(function (mode) {
      pairs.push({ name: 'js', mode: mode });
      pairs.push({ name: 'rust', mode: mode });
    });
    var times = {};
    pairs.forEach(function (p) { times[p.name + '|' + p.mode] = []; });

    (async function () {
      await nextFrame();
      for (var rep = 0; rep < BENCH_REPS; rep++) {
        var sequence = rep % 2 === 0 ? pairs : pairs.slice().reverse();
        for (var k = 0; k < sequence.length; k++) {
          var p = sequence[k];
          var name = p.name;
          var multi = p.mode === 'multi';
          var modeLabel = multi ? 'Multihilo' : 'Secuencial';
          seedEngine(engines[name]);

          // Calentamiento (no medido).
          await runSteps(name, state.count, 20, multi);
          await nextFrame();

          var total = 0;
          var done = 0;
          while (done < state.benchSteps) {
            var m = Math.min(CHUNK, state.benchSteps - done);
            var t0 = performance.now();
            await runSteps(name, state.count, m, multi);
            total += performance.now() - t0;
            done += m;
            setStatus(
              'Repetición ' + (rep + 1) + '/' + BENCH_REPS + ' · ' +
              (name === 'js' ? 'JavaScript' : 'Rust') + ' · ' + modeLabel +
              ' · ' + done + '/' + state.benchSteps + ' pasos',
              true
            );
            await nextFrame();
          }
          times[name + '|' + p.mode].push(total);
        }
      }
      renderResults(times, bothModes);
      setStatus('Listo. La simulación continúa.', false);
      // Dejar ambos motores en el mismo estado limpio al volver a la vista.
      seedEngine(engines.js);
      seedEngine(engines.rust);
      syncParticles();
      state.benchmarking = false;
    })().catch(function (err) {
      state.benchmarking = false;
      setStatus('Error: ' + err.message, false);
      el('error').textContent = String(err.stack || err);
      el('error').hidden = false;
    });
  }

  // Barrido de boids midiendo FPS reales. Los pasos se cuentan en el MISMO
  // onTick del ticker de Pixi que usa la simulación normal: así el número que
  // sale aquí es el mismo que se ve arriba en «FPS simulación».
  var FPS_TARGET = 60;
  var FPS_WARMUP = 60;

  function fpsRow(n, fps, msPerFrame) {
    return '<tr><td>' + n.toLocaleString() + '</td><td>' + fps.toFixed(1) +
      '</td><td>' + msPerFrame.toFixed(2) + ' ms</td><td>' +
      (fps >= FPS_TARGET ? 'Sí' : 'No') + '</td></tr>';
  }

  // Cada prueba empieza desde cero: se regenera el estado inicial con la misma
  // semilla y se reinician ambos motores y las partículas antes de contar pasos.
  // No hay un bucle requestAnimationFrame propio; onTick avisa cuando lleva
  // `steps` pasos completados desde el reinicio.
  function measureFpsAt(count, engineName, multi, steps) {
    state.count = count;
    el('count').value = count;
    el('count-label').textContent = count.toLocaleString();
    el('fps-status').textContent = 'Reiniciando simulación con ' + count.toLocaleString() + ' boids…';
    resetSimulation();

    return new Promise(function (resolve, reject) {
      fpsProbe = {
        steps: steps,
        warmup: Math.min(FPS_WARMUP, steps),
        completed: 0,
        start: 0,
        resolve: resolve,
        reject: reject
      };
    });
  }

  async function runFpsSweep() {
    if (state.benchmarking) return;
    setStatus('Midiendo techo de 60 FPS…', true);
    state.benchmarking = true;
    state.fpsProbing = true;
    var originalCount = state.count;
    var engineName = state.engine;
    var multi = state.multithread;
    var wasPaused = state.paused;
    state.engine = engineName;
    state.multithread = multi;
    if (wasPaused) {
      state.paused = false;
      el('btn-pause').textContent = 'Pausar';
    }
    var modeText = (engineName === 'js' ? 'JavaScript' : 'Rust → WASM') +
      (multi ? ' + multihilo' : ' + secuencial');
    el('fps-body').innerHTML = '';
    el('fps-verdict').textContent = '';
    el('fps-status').textContent = 'Probando ' + modeText + '…';
    var steps = parseInt(el('fps-steps').value, 10);
    var best = 0;
    var bestFps = 0;

    try {
      while (stepping) await nextFrame();
      var probes = [500, 1000, 2000, 4000, 8000, 16000, 32000, 64000];
      var firstFail = null;
      var i, r;

      for (i = 0; i < probes.length; i++) {
        r = await measureFpsAt(probes[i], engineName, multi, steps);
        el('fps-body').insertAdjacentHTML('beforeend', fpsRow(probes[i], r.fps, r.ms));
        el('fps-status').textContent = probes[i].toLocaleString() + ' boids → ' + r.fps.toFixed(1) + ' FPS';
        if (r.fps >= FPS_TARGET) {
          best = probes[i];
          bestFps = r.fps;
        } else {
          firstFail = probes[i];
          break;
        }
      }

      // Ajuste fino entre el último valor que pasa y el primero que falla.
      if (firstFail !== null && best > 0) {
        var lo = best;
        var hi = firstFail;
        while (hi - lo > 100) {
          var mid = Math.round((lo + hi) / 200) * 100;
          r = await measureFpsAt(mid, engineName, multi, steps);
          el('fps-body').insertAdjacentHTML('beforeend', fpsRow(mid, r.fps, r.ms));
          el('fps-status').textContent = mid.toLocaleString() + ' boids → ' + r.fps.toFixed(1) + ' FPS';
          if (r.fps >= FPS_TARGET) {
            lo = mid;
            best = mid;
            bestFps = r.fps;
          } else {
            hi = mid;
          }
        }
      }

      el('fps-verdict').textContent = best > 0
        ? 'Techo: ' + best.toLocaleString() + ' boids a ' + bestFps.toFixed(1) + ' FPS (' + modeText + ').'
        : 'Ni siquiera 500 boids llegan a 60 FPS (' + modeText + ').';
      el('fps-status').textContent = 'Listo. La simulación continúa.';
    } catch (err) {
      el('fps-status').textContent = 'Error: ' + err.message;
      el('error').textContent = String(err.stack || err);
      el('error').hidden = false;
    } finally {
      fpsProbe = null;
      state.fpsProbing = false;
      state.benchmarking = false;
      state.count = originalCount;
      el('count').value = originalCount;
      el('count-label').textContent = originalCount.toLocaleString();
      if (wasPaused) {
        state.paused = true;
        el('btn-pause').textContent = 'Reanudar';
      }
      resetSimulation();
      syncParticles();
      setStatus('Listo. La simulación continúa.', false);
    }
  }

  var stepping = false;

  function applyMouseFlee() {
    if (!state.mouseFlee || !mouse.active || state.benchmarking) return;
    var e = engines[state.engine];
    var n = state.count;
    var mx = mouse.x;
    var my = mouse.y;
    var radius = 200;
    var strength = 3.0;
    var maxSpeed = CFG.maxSpeed;
    var w = CFG.width;
    var h = CFG.height;
    var affected = 0;
    for (var i = 0; i < n; i++) {
      var dx = e.x[i] - mx;
      var dy = e.y[i] - my;
      var d2 = dx * dx + dy * dy;
      if (d2 > 0 && d2 < radius * radius) {
        var dist = Math.sqrt(d2);
        var t = (radius - dist) / radius;
        var vx = e.vx[i] + (dx / dist) * t * strength;
        var vy = e.vy[i] + (dy / dist) * t * strength;
        var speed = Math.sqrt(vx * vx + vy * vy);
        if (speed > maxSpeed) {
          var s = maxSpeed / speed;
          vx *= s;
          vy *= s;
        }
        e.vx[i] = vx;
        e.vy[i] = vy;
        // Desplazamiento inmediato para que la reacción se note.
        var px = e.x[i] + vx * 1.0;
        var py = e.y[i] + vy * 1.0;
        if (px < 0) px += w; else if (px >= w) px -= w;
        if (py < 0) py += h; else if (py >= h) py -= h;
        e.x[i] = px;
        e.y[i] = py;
        affected++;
      }
    }
  }

  function onTick(ticker) {
    if (state.paused || stepping) return;
    // during the FPS sweep the ticker must keep running: the probe counts
    // steps right here, in the same path used by the visible simulation.
    if (state.benchmarking && !state.fpsProbing) return;
    stepping = true;
    var t0 = performance.now();

    var measuredSync = !state.multithread;
    var syncMs = 0;
    var work;

    if (state.multithread) {
      work = parallelStep(state.engine, state.count);
    } else {
      // Mide el step() antes de que el microtask se ejecute: si se midiera en
      // .then(), el render de Pixi ya habría entrado en el tiempo de "lógica".
      engines[state.engine].step(state.count);
      syncMs = performance.now() - t0;
      work = Promise.resolve();
    }

    work.then(function () {
      var elapsed = measuredSync ? syncMs : performance.now() - t0;
      samples.push(elapsed);
      if (samples.length > 60) samples.shift();
      state.steps++;
      applyMouseFlee();
      syncParticles();

      if (fpsProbe) {
        fpsProbe.completed++;
        if (fpsProbe.completed <= fpsProbe.warmup) {
          // Sin cronometrar: deja que el enjambre se forme tras el reinicio.
          if (fpsProbe.completed % 20 === 0) {
            el('fps-status').textContent = state.count.toLocaleString() +
              ' boids · calentando ' + fpsProbe.completed + '/' + fpsProbe.warmup;
          }
        } else {
          var measured = fpsProbe.completed - fpsProbe.warmup;
          if (measured === 1) fpsProbe.start = t0;
          if (measured % 20 === 0) {
            el('fps-status').textContent = state.count.toLocaleString() + ' boids · paso ' +
              measured + '/' + fpsProbe.steps;
          }
          if (measured >= fpsProbe.steps) {
            var total = performance.now() - fpsProbe.start;
            var result = { fps: fpsProbe.steps * 1000 / total, ms: total / fpsProbe.steps };
            var done = fpsProbe.resolve;
            fpsProbe = null;
            done(result);
          }
        }
      }

      var now = performance.now();
      // Ventana de 1 s: coincide con la escala del barrido y evita que un solo
      // GC o frame largo haga saltar el FPS de arriba mientras la tabla da otro valor.
      if (now - lastUiUpdate > 1000) {
        lastUiUpdate = now;
        var sum = 0;
        for (var i = 0; i < samples.length; i++) sum += samples[i];
        // El ticker de Pixi sigue dibujando mientras esperamos a los workers,
        // así que su FPS no representa los pasos que avanza la simulación.
        var simFps = 0;
        if (lastFpsTime) {
          simFps = (state.steps - lastFpsSteps) * 1000 / Math.max(1, now - lastFpsTime);
        }
        lastFpsTime = now;
        lastFpsSteps = state.steps;
        el('stat-step').textContent = (sum / samples.length).toFixed(3) + ' ms';
        el('stat-fps').textContent = simFps ? simFps.toFixed(1) : '—';
        el('stat-steps').textContent = String(state.steps);
      }
      stepping = false;
    }).catch(function (err) {
      stepping = false;
      if (fpsProbe) {
        var fail = fpsProbe.reject;
        fpsProbe = null;
        fail(err);
      }
      state.multithread = false;
      updateThreadButton();
      el('error').textContent = String(err.stack || err);
      el('error').hidden = false;
    });
  }

  async function main() {
    window.addEventListener('error', function (ev) {
      el('error').textContent = String(ev.error && ev.error.stack || ev.message);
      el('error').hidden = false;
    });

    await window.BoidsWasm.init();

    app = new PIXI.Application();
    await app.init({
      width: CFG.width,
      height: CFG.height,
      background: 0x080d18,
      antialias: true,
      resolution: 1,
      preference: 'webgl'
    });
    el('stage').appendChild(app.canvas);

    app.canvas.addEventListener('mousemove', function (ev) {
      var rect = app.canvas.getBoundingClientRect();
      var scaleX = app.canvas.width / rect.width;
      var scaleY = app.canvas.height / rect.height;
      mouse.x = (ev.clientX - rect.left) * scaleX;
      mouse.y = (ev.clientY - rect.top) * scaleY;
      mouse.active = true;
    });
    app.canvas.addEventListener('mouseenter', function () { mouse.active = true; });
    app.canvas.addEventListener('mouseleave', function () { mouse.active = false; });

    texture = makeArrowTexture();
    container = new PIXI.ParticleContainer({
      dynamicProperties: {
        position: true,
        rotation: true,
        vertex: false,
        uvs: false,
        color: false
      },
      texture: texture,
      roundPixels: false
    });
    container.boundsArea = new PIXI.Rectangle(0, 0, CFG.width, CFG.height);
    app.stage.addChild(container);

    engines.js = new BoidsJS(CFG.maxBoids, CFG);
    engines.rust = createRustEngine();

    el('count-label').textContent = state.count.toLocaleString();
    el('count').value = state.count;
    el('count').addEventListener('input', function (ev) {
      state.count = parseInt(ev.target.value, 10);
      el('count-label').textContent = state.count.toLocaleString();
      resetSimulation();
    });

    el('steps-label').textContent = state.benchSteps.toLocaleString();
    el('steps').value = state.benchSteps;
    el('steps').addEventListener('input', function (ev) {
      state.benchSteps = parseInt(ev.target.value, 10);
      el('steps-label').textContent = state.benchSteps.toLocaleString();
      el('btn-bench').textContent = 'Medir ' + state.benchSteps.toLocaleString() + ' pasos';
    });

    el('engine-js').addEventListener('click', function () { setEngine('js'); });
    el('engine-rust').addEventListener('click', function () { setEngine('rust'); });
    el('btn-reset').addEventListener('click', resetSimulation);
    el('btn-thread').addEventListener('click', toggleMultithread);
    el('btn-bench').addEventListener('click', runBenchmark);

    el('fps-steps').value = state.fpsSteps;
    el('fps-steps').addEventListener('input', function (ev) {
      state.fpsSteps = parseInt(ev.target.value, 10);
      el('fps-steps-label').textContent = state.fpsSteps.toLocaleString();
    });

    el('btn-fps').addEventListener('click', runFpsSweep);

    el('mouse-flee').addEventListener('change', function (ev) {
      state.mouseFlee = !!ev.target.checked;
    });
    el('btn-pause').addEventListener('click', function () {
      state.paused = !state.paused;
      el('btn-pause').textContent = state.paused ? 'Reanudar' : 'Pausar';
      resetFps();
    });

    window.addEventListener('keydown', function (ev) {
      if (state.benchmarking) return;
      if (ev.key === '1') setEngine('js');
      if (ev.key === '2') setEngine('rust');
      if (ev.key === '3') toggleMultithread();
      if (ev.code === 'Space') {
        ev.preventDefault();
        el('btn-pause').click();
      }
    });

    resetSimulation();
    setEngine('js');
    updateThreadButton();
    app.ticker.add(onTick);
    el('loading').hidden = true;
  }

  main().catch(function (err) {
    el('loading').textContent = 'No se pudo iniciar: ' + err.message;
    el('error').textContent = String(err.stack || err);
    el('error').hidden = false;
  });
})();
