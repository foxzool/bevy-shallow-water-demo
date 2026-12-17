// 2D 浅水方程（交错网格 Pipe-Flow）双缓冲 Ping-Pong Compute Shader
// 纹理通道约定（Rgba32Float）：
//   r = h (水柱高度，静水基线 1.0)
//   g = u (当前格右侧管道的 x 方向速度)
//   b = v (当前格上侧管道的 y 方向速度)
//   a = 保留

struct SimParams {
    dt: f32,
    gravity: f32,
    damping: f32,
    dx: f32,
    // 滴水扰动参数（UV 归一化坐标 [0, 1]）
    drop_x: f32,
    drop_y: f32,
    drop_radius: f32,
    drop_strength: f32,
    // 状态标志：1.0 表示重置为静水
    reset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: SimParams;

fn load_cell(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    let clamped = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(src_tex, clamped, 0);
}

// Pass 1 (A -> B): 由相邻水柱高度差（静水压力梯度）更新管道速度 (u, v)
@compute @workgroup_size(8, 8, 1)
fn step_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims_u = textureDimensions(src_tex);
    if gid.x >= dims_u.x || gid.y >= dims_u.y {
        return;
    }

    let dims = vec2<i32>(dims_u);
    let pos = vec2<i32>(gid.xy);

    if params.reset > 0.5 {
        textureStore(dst_tex, pos, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }

    let c = load_cell(pos, dims);
    let r = load_cell(pos + vec2<i32>(1, 0), dims);
    let t = load_cell(pos + vec2<i32>(0, 1), dims);

    let factor = params.gravity * params.dt / params.dx;

    // 封闭反射边界：最右列右侧管道 u = 0，最顶行上侧管道 v = 0
    var u_new = 0.0;
    if pos.x < dims.x - 1 {
        u_new = (c.g - factor * (r.r - c.r)) * params.damping;
    }

    var v_new = 0.0;
    if pos.y < dims.y - 1 {
        v_new = (c.b - factor * (t.r - c.r)) * params.damping;
    }

    // 限幅避免发散时产生 NaN/Inf 导致整屏黑掉，便于观察 CFL 失稳形态
    u_new = clamp(u_new, -12.0, 12.0);
    v_new = clamp(v_new, -12.0, 12.0);

    textureStore(dst_tex, pos, vec4<f32>(c.r, u_new, v_new, c.a));
}

// Pass 2 (B -> A): 由四向管道守恒通量更新水柱高度 h，并注入外部滴水扰动
@compute @workgroup_size(8, 8, 1)
fn step_height(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims_u = textureDimensions(src_tex);
    if gid.x >= dims_u.x || gid.y >= dims_u.y {
        return;
    }

    let dims = vec2<i32>(dims_u);
    let pos = vec2<i32>(gid.xy);

    if params.reset > 0.5 {
        textureStore(dst_tex, pos, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }

    let c = load_cell(pos, dims);
    let l = load_cell(pos + vec2<i32>(-1, 0), dims);
    let r = load_cell(pos + vec2<i32>(1, 0), dims);
    let b = load_cell(pos + vec2<i32>(0, -1), dims);
    let t = load_cell(pos + vec2<i32>(0, 1), dims);

    // 交错网格守恒通量：相邻两格共享同一条管道的通量，总水量严格守恒
    let flux_r = select(0.0, 0.5 * (c.r + r.r) * c.g, pos.x < dims.x - 1);
    let flux_l = select(0.0, 0.5 * (l.r + c.r) * l.g, pos.x > 0);
    let flux_t = select(0.0, 0.5 * (c.r + t.r) * c.b, pos.y < dims.y - 1);
    let flux_b = select(0.0, 0.5 * (b.r + c.r) * b.b, pos.y > 0);

    let div = (flux_r - flux_l) + (flux_t - flux_b);
    var h_new = c.r - (params.dt / params.dx) * div;

    // 注入外部滴水 / 拖拽冲量
    if abs(params.drop_strength) > 0.0001 {
        let uv = (vec2<f32>(pos) + vec2<f32>(0.5, 0.5)) / vec2<f32>(dims);
        let d = uv - vec2<f32>(params.drop_x, params.drop_y);
        let dist2 = dot(d, d);
        let r2 = params.drop_radius * params.drop_radius;
        h_new += params.drop_strength * exp(-dist2 / max(r2, 1e-6));
    }

    h_new = clamp(h_new, 0.05, 4.5);

    textureStore(dst_tex, pos, vec4<f32>(h_new, c.g, c.b, c.a));
}
