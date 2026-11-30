//! Núcleo de simulación Boids idéntico al de `js/boids.js`.
//! Se compila a wasm32-unknown-unknown y se consume desde el HTML sin Node.

#[repr(C)]
pub struct Boids {
    // Estado (f32, igual que los Float32Array de JS)
    x: Vec<f32>,
    y: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    // Buffers de salida: se calcula todo antes de escribir para que el orden
    // de actualización no dependa del índice.
    nx: Vec<f32>,
    ny: Vec<f32>,
    nvx: Vec<f32>,
    nvy: Vec<f32>,
    // Rejilla espacial CSR: los índices de cada celda quedan contiguos en
    // `order`, entre start[c] y start[c + 1].
    cell_of: Vec<i32>,
    counts: Vec<i32>,
    start: Vec<i32>,
    cursor: Vec<i32>,
    order: Vec<i32>,

    cap: usize,
    w: f32,
    h: f32,
    half_w: f32,
    half_h: f32,
    cell: f32,
    gw: usize,
    gh: usize,
    perception2: f32,
    sep2: f32,
    max_speed: f32,
    max_force: f32,
    w_sep: f32,
    w_ali: f32,
    w_coh: f32,
}

#[inline]
fn steer(
    dx: f32,
    dy: f32,
    vx: f32,
    vy: f32,
    max_speed: f32,
    max_force: f32,
) -> (f32, f32) {
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-9 {
        return (0.0, 0.0);
    }
    let k = max_speed / len;
    let mut fx = dx * k - vx;
    let mut fy = dy * k - vy;
    let fl = (fx * fx + fy * fy).sqrt();
    if fl > max_force {
        let s = max_force / fl;
        fx *= s;
        fy *= s;
    }
    (fx, fy)
}

#[no_mangle]
pub extern "C" fn boids_create(
    cap: u32,
    w: f32,
    h: f32,
    perception: f32,
    sep_radius: f32,
    max_speed: f32,
    max_force: f32,
    w_sep: f32,
    w_ali: f32,
    w_coh: f32,
) -> u32 {
    let cap = cap as usize;
    let cell = perception;
    let gw = ((w / cell) as usize).max(3);
    let gh = ((h / cell) as usize).max(3);

    let b = Boids {
        x: vec![0.0; cap],
        y: vec![0.0; cap],
        vx: vec![0.0; cap],
        vy: vec![0.0; cap],
        nx: vec![0.0; cap],
        ny: vec![0.0; cap],
        nvx: vec![0.0; cap],
        nvy: vec![0.0; cap],
        cell_of: vec![0; cap],
        counts: vec![0; gw * gh],
        start: vec![0; gw * gh + 1],
        cursor: vec![0; gw * gh],
        order: vec![0; cap],
        cap,
        w,
        h,
        half_w: w * 0.5,
        half_h: h * 0.5,
        cell,
        gw,
        gh,
        perception2: perception * perception,
        sep2: sep_radius * sep_radius,
        max_speed,
        max_force,
        w_sep,
        w_ali,
        w_coh,
    };
    Box::into_raw(Box::new(b)) as u32
}

/// Punteros a los arrays internos, para que JS cree vistas Float32Array sobre
/// la memoria lineal del módulo (cero copias).
#[no_mangle]
pub extern "C" fn boids_x(ptr: u32) -> u32 {
    unsafe { (*(ptr as *mut Boids)).x.as_ptr() as u32 }
}
#[no_mangle]
pub extern "C" fn boids_y(ptr: u32) -> u32 {
    unsafe { (*(ptr as *mut Boids)).y.as_ptr() as u32 }
}
#[no_mangle]
pub extern "C" fn boids_vx(ptr: u32) -> u32 {
    unsafe { (*(ptr as *mut Boids)).vx.as_ptr() as u32 }
}
#[no_mangle]
pub extern "C" fn boids_vy(ptr: u32) -> u32 {
    unsafe { (*(ptr as *mut Boids)).vy.as_ptr() as u32 }
}

#[inline]
fn cell_coord(value: f32, cell: f32, max: usize) -> i32 {
    let c = (value / cell) as i32;
    if c < 0 {
        0
    } else if c >= max as i32 {
        max as i32 - 1
    } else {
        c
    }
}

#[no_mangle]
pub extern "C" fn boids_step(ptr: u32, n: u32) {
    boids_step_range(ptr, n, 0, n);
}

/// Igual que `boids_step`, pero solo calcula y publica el rango [start, end).
/// La rejilla se sigue construyendo sobre los n boids completos.
#[no_mangle]
pub extern "C" fn boids_step_range(ptr: u32, n: u32, start: u32, end: u32) {
    let b = unsafe { &mut *(ptr as *mut Boids) };
    let n = (n as usize).min(b.cap);
    let start = (start as usize).min(n);
    let end = (end as usize).min(n);
    let gw = b.gw as i32;
    let gh = b.gh as i32;
    let w = b.w;
    let h = b.h;
    let hw = b.half_w;
    let hh = b.half_h;
    let cell = b.cell;
    let p2 = b.perception2;
    let sep2 = b.sep2;
    let max_speed = b.max_speed;
    let max_force = b.max_force;
    let (ws, wa, wc) = (b.w_sep, b.w_ali, b.w_coh);

    // 1. Rejilla CSR: counting sort por celda. Dos pasadas baratas y el
    //    vecindario se lee después de forma contigua en `order`.
    b.counts.fill(0);
    for i in 0..n {
        let cx = cell_coord(b.x[i], cell, b.gw);
        let cy = cell_coord(b.y[i], cell, b.gh);
        let c = (cy as usize) * b.gw + cx as usize;
        b.cell_of[i] = c as i32;
        b.counts[c] += 1;
    }
    b.start[0] = 0;
    for c in 0..b.gw * b.gh {
        b.start[c + 1] = b.start[c] + b.counts[c];
        b.cursor[c] = b.start[c];
    }
    for i in 0..n {
        let c = b.cell_of[i] as usize;
        let k = b.cursor[c] as usize;
        b.order[k] = i as i32;
        b.cursor[c] += 1;
    }

    // 2. Calcular fuerzas vecinas solo del rango asignado.
    for i in start..end {
        let xi = b.x[i];
        let yi = b.y[i];
        let vxi = b.vx[i];
        let vyi = b.vy[i];
        let cx = cell_coord(xi, cell, b.gw);
        let cy = cell_coord(yi, cell, b.gh);

        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut ax = 0.0f32;
        let mut ay = 0.0f32;
        let mut cohx = 0.0f32;
        let mut cohy = 0.0f32;
        let mut count = 0u32;
        let mut scount = 0u32;

        for gy in -1..=1 {
            // cx/cy están en [0, gw/gh) y gy solo vale -1, 0 o 1: con un
            // único ajuste basta, sin división entera (rem_euclid).
            let mut wy = cy + gy;
            if wy < 0 {
                wy += gh;
            } else if wy >= gh {
                wy -= gh;
            }
            for gx in -1..=1 {
                let mut wx = cx + gx;
                if wx < 0 {
                    wx += gw;
                } else if wx >= gw {
                    wx -= gw;
                }
                let c = wy as usize * b.gw + wx as usize;
                let from = b.start[c] as usize;
                let to = b.start[c + 1] as usize;
                for k in from..to {
                    let jj = b.order[k] as usize;
                    if jj != i {
                        let mut dx = b.x[jj] - xi;
                        if dx > hw {
                            dx -= w;
                        } else if dx < -hw {
                            dx += w;
                        }
                        let mut dy = b.y[jj] - yi;
                        if dy > hh {
                            dy -= h;
                        } else if dy < -hh {
                            dy += h;
                        }
                        let d2 = dx * dx + dy * dy;
                        if d2 > 0.0 && d2 < p2 {
                            count += 1;
                            ax += b.vx[jj];
                            ay += b.vy[jj];
                            cohx += dx;
                            cohy += dy;
                            if d2 < sep2 {
                                let inv = 1.0 / d2;
                                sx -= dx * inv;
                                sy -= dy * inv;
                                scount += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        if scount > 0 {
            let inv = 1.0 / scount as f32;
            let (a, c) = steer(sx * inv, sy * inv, vxi, vyi, max_speed, max_force);
            fx += a * ws;
            fy += c * ws;
        }
        if count > 0 {
            let inv = 1.0 / count as f32;
            let (a, c) = steer(ax * inv, ay * inv, vxi, vyi, max_speed, max_force);
            fx += a * wa;
            fy += c * wa;
            let (a, c) = steer(cohx * inv, cohy * inv, vxi, vyi, max_speed, max_force);
            fx += a * wc;
            fy += c * wc;
        }

        let fl = (fx * fx + fy * fy).sqrt();
        if fl > max_force {
            let s = max_force / fl;
            fx *= s;
            fy *= s;
        }

        let mut nvx = vxi + fx;
        let mut nvy = vyi + fy;
        let speed = (nvx * nvx + nvy * nvy).sqrt();
        if speed > max_speed {
            let s = max_speed / speed;
            nvx *= s;
            nvy *= s;
        }

        let mut px = xi + nvx;
        let mut py = yi + nvy;
        if px < 0.0 {
            px += w;
        } else if px >= w {
            px -= w;
        }
        if py < 0.0 {
            py += h;
        } else if py >= h {
            py -= h;
        }

        b.nvx[i] = nvx;
        b.nvy[i] = nvy;
        b.nx[i] = px;
        b.ny[i] = py;
    }

    // 3. Publicar resultados del rango asignado.
    b.x[start..end].copy_from_slice(&b.nx[start..end]);
    b.y[start..end].copy_from_slice(&b.ny[start..end]);
    b.vx[start..end].copy_from_slice(&b.nvx[start..end]);
    b.vy[start..end].copy_from_slice(&b.nvy[start..end]);
}
