$ErrorActionPreference = 'Stop'

# Compila Rust -> wasm32 y deja el binario incrustado en base64 dentro de un
# script clásico, para que index.html funcione sin servidor ni Node.
$cargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
& $cargo build --release --target wasm32-unknown-unknown
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$wasm = Join-Path $PSScriptRoot 'target\wasm32-unknown-unknown\release\boids_rs.wasm'
$out = Join-Path $PSScriptRoot 'wasm\boids.b64.js'
New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null

$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($wasm))
$content = "/* Generado por build.ps1. No editar a mano. */`nwindow.BOIDS_WASM_BASE64 = '$b64';`n"
[IO.File]::WriteAllText($out, $content, [Text.Encoding]::ASCII)

Write-Host "OK: $out ($([math]::Round($b64.Length / 1KB, 1)) KB en base64)"
