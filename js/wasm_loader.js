/**
 * Carga el módulo WASM generado por Rust.
 * El binario va incrustado en base64 en `wasm/boids.b64.js` (generado por
 * build.ps1) para que el index.html funcione con doble clic (file://), donde
 * fetch() de un .wasm sería bloqueado por CORS.
 */
(function (global) {
  'use strict';

  global.BoidsWasm = {
    exports: null,

    init: function () {
      if (this.exports) return Promise.resolve(this.exports);

      var b64 = global.BOIDS_WASM_BASE64;
      if (!b64) {
        return Promise.reject(
          new Error('Falta wasm/boids.b64.js. Ejecuta build.ps1 primero.')
        );
      }

      var bin = atob(b64);
      var bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);

      var module = new WebAssembly.Module(bytes);
      var instance = new WebAssembly.Instance(module, {});
      this.exports = instance.exports;

      if (!instance.exports.memory) {
        return Promise.reject(new Error('El módulo WASM no exporta memoria.'));
      }
      return Promise.resolve(instance.exports);
    },
  };
})(window);
