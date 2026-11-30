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
    maxBoids: 24000
  };

  var BENCH_REPS = 3;
  var CHUNK = 25;

  var state = {
    count: 2000,
    benchSteps: 300,
    engine: 'js',
    paused: false,
    benchmarking: false,
    steps: 0
  };

  var engines = {};
  var initial = {};
  var app, container, texture;
  var particles = [];
  var samples = [];
  var lastUiUpdate = 0;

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
      step: function (n) {
        ex.boids_step(ptr, n);
      }
    };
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
    syncParticles();
    el('stat-steps').textContent = '0';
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
    syncParticles();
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
    // Evita cambiar la carga de trabajo a mitad de la medición.
    el('count').disabled = !!busy;
    el('steps').disabled = !!busy;
  }

  function renderResults(times) {
    var bestJs = Math.min.apply(null, times.js);
    var bestRs = Math.min.apply(null, times.rust);
    var avgJs = times.js.reduce(function (a, b) { return a + b; }, 0) / times.js.length;
    var avgRs = times.rust.reduce(function (a, b) { return a + b; }, 0) / times.rust.length;
    var perJs = bestJs / state.benchSteps;
    var perRs = bestRs / state.benchSteps;
    var factor = bestRs > 0 && bestJs > 0 ? bestJs / bestRs : 0;

    function row(label, best, avg, per) {
      return '<tr><td>' + label + '</td><td>' + best.toFixed(2) +
        ' ms</td><td>' + avg.toFixed(2) + ' ms</td><td>' + per.toFixed(4) + ' ms</td></tr>';
    }

    el('bench-body').innerHTML =
      row('JavaScript', bestJs, avgJs, perJs) +
      row('Rust → WASM', bestRs, avgRs, perRs);

    var verdict;
    if (factor === 0) {
      verdict = 'No se pudieron medir tiempos (0 ms).';
    } else if (factor >= 1) {
      verdict = 'Rust es ' + factor.toFixed(2) + '× más rápido que JS';
    } else {
      verdict = 'JS es ' + (1 / factor).toFixed(2) + '× más rápido que Rust';
    }
    el('bench-verdict').textContent = verdict + ' · mejor de ' + BENCH_REPS + ' repeticiones · ' +
      state.benchSteps + ' pasos × ' + state.count + ' boids';
  }

  function runBenchmark() {
    if (state.benchmarking) return;
    state.benchmarking = true;
    setStatus('Preparando benchmark…', true);
    var times = { js: [], rust: [] };
    var order = ['js', 'rust'];

    (async function () {
      await nextFrame();
      for (var rep = 0; rep < BENCH_REPS; rep++) {
        var sequence = rep % 2 === 0 ? order : order.slice().reverse();
        for (var k = 0; k < sequence.length; k++) {
          var name = sequence[k];
          var engine = engines[name];
          seedEngine(engine);

          // Calentamiento (no medido).
          for (var w = 0; w < 20; w++) engine.step(state.count);
          await nextFrame();

          var total = 0;
          var done = 0;
          while (done < state.benchSteps) {
            var m = Math.min(CHUNK, state.benchSteps - done);
            var t0 = performance.now();
            for (var s = 0; s < m; s++) engine.step(state.count);
            total += performance.now() - t0;
            done += m;
            setStatus(
              'Repetición ' + (rep + 1) + '/' + BENCH_REPS + ' · ' +
              (name === 'js' ? 'JavaScript' : 'Rust') + ' · ' + done + '/' + state.benchSteps + ' pasos',
              true
            );
            await nextFrame();
          }
          times[name].push(total);
        }
      }
      renderResults(times);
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

  function onTick(ticker) {
    if (state.benchmarking || state.paused) return;

    var t0 = performance.now();
    engines[state.engine].step(state.count);
    var elapsed = performance.now() - t0;

    samples.push(elapsed);
    if (samples.length > 60) samples.shift();
    state.steps++;
    syncParticles();

    var now = performance.now();
    if (now - lastUiUpdate > 200) {
      lastUiUpdate = now;
      var sum = 0;
      for (var i = 0; i < samples.length; i++) sum += samples[i];
      el('stat-step').textContent = (sum / samples.length).toFixed(3) + ' ms';
      el('stat-fps').textContent = ticker.FPS.toFixed(0);
      el('stat-steps').textContent = String(state.steps);
    }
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
    el('btn-bench').addEventListener('click', runBenchmark);
    el('btn-pause').addEventListener('click', function () {
      state.paused = !state.paused;
      el('btn-pause').textContent = state.paused ? 'Reanudar' : 'Pausar';
    });

    window.addEventListener('keydown', function (ev) {
      if (ev.key === '1') setEngine('js');
      if (ev.key === '2') setEngine('rust');
      if (ev.code === 'Space') {
        ev.preventDefault();
        el('btn-pause').click();
      }
    });

    resetSimulation();
    setEngine('js');
    app.ticker.add(onTick);
    el('loading').hidden = true;
  }

  main().catch(function (err) {
    el('loading').textContent = 'No se pudo iniciar: ' + err.message;
    el('error').textContent = String(err.stack || err);
    el('error').hidden = false;
  });
})();
