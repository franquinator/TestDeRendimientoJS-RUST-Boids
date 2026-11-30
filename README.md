# Boids: JavaScript vs Rust (WebAssembly)

Comparación de rendimiento de la **lógica** de una simulación Boids, con renderizado común en
PixiJS (`ParticleContainer`). No hay servidor, ni Node.js, ni build en tiempo de ejecución:
abres `index.html` y funciona.

**[Probar en vivo en GitHub Pages](https://franquinator.github.io/TestDeRendimientoJS-RUST-Boids/)**

## Estructura

| Archivo | Contenido |
| --- | --- |
| `index.html` | Punto de entrada. Carga scripts clásicos (funciona con `file://`). |
| `js/boids.js` | Motor JS. `Float32Array` + rejilla espacial. |
| `src/lib.rs` | Motor Rust idéntico, exportado a WASM. |
| `js/wasm_loader.js` | Instancia el módulo WASM desde base64. |
| `wasm/boids.b64.js` | WASM generado, incrustado en base64 (no editar). |
| `js/main.js` | App PixiJS, controles y benchmark. |
| `js/webgpu.js` | Modo WebGPU: simulación y render en GPU. |
| `build.ps1` | Compila Rust → wasm32 y regenera `wasm/boids.b64.js`. |
| `vendor/pixi.min.js` | PixiJS 8.23.0 local. |

## Uso

1. Abre `index.html` con doble clic (o arrástralo al navegador).
2. Cambia entre **JavaScript** y **Rust → WASM** con los botones o las teclas `1` / `2`.
3. Ajusta el número de boids (100–64000) y los pasos de la medición (50–2000). `Espacio` pausa.
4. Pulsa **Multihilo: OFF / ON** (o la tecla `3`) para activar el modo paralelo.
5. Marca **Comparar con y sin multihilo** si quieres los cuatro casos en una sola medición.
6. Pulsa **Medir N pasos** para comparar.
7. Elige los **pasos por prueba** del techo de 60 FPS y pulsa **Medir techo de 60 FPS**.

Para recompilar el WASM tras tocar `src/lib.rs`:

```powershell
.\build.ps1
```

Requiere Rust con el target `wasm32-unknown-unknown`:

```powershell
rustup target add wasm32-unknown-unknown
```

## Qué se mide (y qué no)

- **Se mide:** el tiempo de `step(n)` de cada motor, con `performance.now()`.
- **No se mide:** renderizado PixiJS, sincronización de partículas ni creación de la escena.
  Esos costes son comunes a ambos motores y ensuciarían la comparación.
- Ambos motores parten del **mismo estado inicial** (PRNG con semilla fija) y usan los mismos
  parámetros: radio de percepción 28, separación 14, velocidad máxima 2.6, fuerza máxima 0.06,
  pesos 1.7 / 1.0 / 0.9, mundo toroidal 960×600.
- El benchmark hace 20 pasos de calentamiento y 3 repeticiones de N pasos por caso (N configurable),
  alternando el orden para reducir sesgos. Se muestra el mejor tiempo de cada caso.
- Sin la casilla marcada se mide solo el modo indicado por el botón **Multihilo**; con la casilla
  marcada se miden JS y Rust tanto en secuencial como en multihilo (4 filas) y el veredicto
  compara el mejor modo de cada motor.
- «Lógica / paso» es una media móvil de 60 pasos del motor activo. «FPS simulación» cuenta
  los pasos completados por segundo; en multihilo, el ticker de PixiJS sigue renderizando
  mientras espera a los workers, así que su FPS no refleja lo rápido que avanza la simulación.
- Con multihilo activo, la medición **incluye la copia de los buffers** hacia y desde los workers.

## Techo de 60 FPS

El panel **Techo de 60 FPS** usa el motor y el modo seleccionados arriba. El slider **Pasos por
prueba** (20–400, por defecto 120) define cuántos pasos se cronometran en cada cantidad. Antes
de cada prueba se **reinicia la simulación desde cero**: se regenera el estado inicial con la
misma semilla, se siembran ambos motores y se reconstruyen las partículas, de modo que todas las
cantidades parten del mismo estado y no arrastran la prueba anterior. Después se ejecutan 60 pasos
de **calentamiento sin cronometrar** (o todos los pasos si has elegido menos de 60) para que el
enjambre se forme igual que en la simulación que estás viendo; solo se cuentan los pasos
configurados en el slider.

Prueba 500, 1000, 2000, 4000, 8000, 16000, 32000 y 64000 boids, contando los pasos en el
**mismo ticker de PixiJS que usa la simulación normal** (`onTick`), con renderizado y
sincronización de partículas incluidos. No hay un bucle `requestAnimationFrame` paralelo: por eso
el FPS de la tabla coincide con lo que muestra «FPS simulación» arriba para esa misma cantidad.
Cuando encuentra el primer valor que baja de 60 FPS, hace una búsqueda binaria en incrementos de
100 boids para afinar el techo. Muestra una fila por prueba y el mayor número de boids que se
mantiene a 60 FPS o más.

A diferencia del benchmark de lógica, aquí **sí se cuenta el renderizado**, porque es lo que
determina la fluidez que ves. El resultado depende del navegador, la pantalla y otras cargas; en
un navegador headless los frames pueden ir muy por encima de 60 Hz, pero en pantalla el límite lo
marca la frecuencia del monitor.

## Modo WebGPU

El panel **Modo WebGPU** ejecuta la simulación y el render en la GPU mediante compute shaders:
spatial hashing, prefix sum por celda y render instanciado. No forma parte del benchmark
de lógica JS/Rust; es un modo independiente para exprimir la GPU.

Requiere un navegador con soporte WebGPU. En nuestras pruebas funciona también con `file://`
en Chrome. Con 64.000 boids alcanza alrededor de 180 FPS en Chrome headless.

## Multihilo

El botón **Multihilo: OFF / ON** (tecla `3`) reparte cada paso entre
`min(max(hardwareConcurrency, 2), 8)` workers. Cada worker construye la rejilla completa sobre
los `n` boids, pero solo calcula y publica su rango (`boids_step_range` en Rust / `step(n, start, end)`
en JS). El botón muestra el número de workers activos, por ejemplo `Multihilo: ON (4)`.

No se usa `SharedArrayBuffer`: en `file://` no está disponible. En su lugar se envían copias
transferibles de `x/y/vx/vy` a cada worker y se devuelven las posiciones calculadas. Esa copia
forma parte del tiempo medido, así que el modo paralelo puede ser más lento que el secuencial
con pocos boids; con cargas grandes compensa.

Chrome bloquea `new Worker('archivo.js')` desde `file://` (origen `null`), pero sí permite
workers creados desde un **Blob URL**. Por eso `js/main.js` inyecta el código de los motores y
el WASM en base64 como texto dentro del worker, sin archivos externos ni servidor.

## Detalles de igualdad entre implementaciones

- Misma rejilla espacial **CSR**: counting sort por celda (`counts` → `start` → `order`) para
  dejar los índices vecinos contiguos, celdas de tamaño igual al radio de percepción y búsqueda
  en las 9 celdas vecinas con envoltura toroidal sin divisiones enteras.
- Mismo orden de acumulación y mismas reglas: separación ∝ 1/d², alineación y cohesión,
  `steer = deseo_normalizado - velocidad`, limitaciónIndividual y limitación de la fuerza total.
- Se calculan todas las posiciones nuevas en buffers temporales y se publican al final,
  para que el resultado no dependa del orden de actualización.
- Matemáticas: Rust usa `f32` e `f32` en todo; JS guarda el estado en `Float32Array` pero
  calcula en `f64`. Es una diferencia real entre implementaciones idiomáticas. Si quieres
  equivalencia bit a bit, cambia `f32` por `f64` en `src/lib.rs` y usa `Float64Array` en
  `js/boids.js` (y ajusta los `new Float32Array(buffer, ...)` de `js/main.js`).

## Nota sobre el WASM incrustado

`fetch('archivo.wasm')` falla en `file://` por CORS. Por eso `build.ps1` convierte el `.wasm`
en base64 y lo escribe como `window.BOIDS_WASM_BASE64 = '...'`; el cargador lo decodifica con
`atob()` y usa `new WebAssembly.Module(bytes)`. El binario ocupa ~21 KB (~28 KB en base64).

## Resultados orientativos

Los tiempos dependen del navegador, CPU, número de boids y de si el JIT ya está caliente.
Compara siempre en el mismo navegador, con la pestaña en primer plano y sin otras cargas.
Para obtener números estables, sube el número de boids y repite la medición varias veces.
