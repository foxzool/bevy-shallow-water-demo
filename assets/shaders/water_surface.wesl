import bevy_sprite_render::mesh2d::vertex_output::VertexOutput;

@group(2) @binding(0) var water_tex: texture_2d<f32>;

// Rgba32Float 在默认 wgpu 配置下不依赖 float32-filterable，用 textureLoad 做双线性插值
fn sample_water_bilinear(uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(water_tex));
    let max_coord = vec2<i32>(textureDimensions(water_tex)) - vec2<i32>(1, 1);

    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * dims - vec2<f32>(0.5, 0.5);
    let p0 = clamp(vec2<i32>(floor(fcoord)), vec2<i32>(0, 0), max_coord);
    let p1 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0, 0), max_coord);
    let f = clamp(fcoord - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));

    let c00 = textureLoad(water_tex, p0, 0);
    let c10 = textureLoad(water_tex, vec2<i32>(p1.x, p0.y), 0);
    let c01 = textureLoad(water_tex, vec2<i32>(p0.x, p1.y), 0);
    let c11 = textureLoad(water_tex, p1, 0);

    let top = mix(c00, c10, f.x);
    let bot = mix(c01, c11, f.x);
    return mix(top, bot, f.y);
}

// 池底柔和砖格纹理，用于直观呈现水波折射扭曲
fn pool_floor(uv: vec2<f32>) -> vec3<f32> {
    let tiles = uv * 12.0;
    let cell = floor(tiles);
    let local = fract(tiles);

    let checker = ((i32(cell.x) + i32(cell.y)) & 1);
    let base_a = vec3<f32>(0.11, 0.30, 0.38);
    let base_b = vec3<f32>(0.14, 0.36, 0.45);
    var col = select(base_a, base_b, checker == 1);

    // 砖缝
    let edge = min(min(local.x, 1.0 - local.x), min(local.y, 1.0 - local.y));
    let grout = smoothstep(0.0, 0.045, edge);
    col = mix(vec3<f32>(0.07, 0.20, 0.26), col, grout);

    // 池边轻微暗角
    let center_dist = length(uv - vec2<f32>(0.5, 0.5));
    col *= 1.0 - smoothstep(0.35, 0.78, center_dist) * 0.25;
    return col;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(water_tex));
    let texel = 1.0 / dims;

    let h_c = sample_water_bilinear(in.uv).r;
    let h_l = sample_water_bilinear(in.uv - vec2<f32>(texel.x, 0.0)).r;
    let h_r = sample_water_bilinear(in.uv + vec2<f32>(texel.x, 0.0)).r;
    let h_d = sample_water_bilinear(in.uv - vec2<f32>(0.0, texel.y)).r;
    let h_u = sample_water_bilinear(in.uv + vec2<f32>(0.0, texel.y)).r;

    let dh_dx = (h_r - h_l) * 5.0;
    let dh_dy = (h_u - h_d) * 5.0;
    let normal = normalize(vec3<f32>(-dh_dx, -dh_dy, 1.0));

    // 水面折射偏移池底采样
    let refracted_uv = clamp(in.uv + normal.xy * 0.042, vec2<f32>(0.002), vec2<f32>(0.998));
    let floor_col = pool_floor(refracted_uv);

    // 深度着色 + 波峰焦散近似（二阶拉普拉斯曲率）
    let laplacian = (h_l + h_r + h_d + h_u) - 4.0 * h_c;
    let caustic = clamp(-laplacian * 1.9, 0.0, 0.55);

    let depth_tint = mix(vec3<f32>(0.08, 0.28, 0.38), vec3<f32>(0.24, 0.62, 0.72), clamp((h_c - 0.85) * 2.2, 0.0, 1.0));
    var color = mix(floor_col, depth_tint, 0.36);
    color += vec3<f32>(0.42, 0.76, 0.86) * caustic;

    // 定向光高光 + 菲涅尔反射
    let light_dir = normalize(vec3<f32>(0.45, 0.55, 0.70));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);
    let spec = pow(max(dot(normal, half_vec), 0.0), 72.0);
    let fresnel = pow(1.0 - max(dot(normal, view_dir), 0.0), 3.0);

    let sky_reflect = vec3<f32>(0.68, 0.89, 0.96);
    color = mix(color, sky_reflect, fresnel * 0.55);
    color += vec3<f32>(0.95, 0.98, 1.0) * spec * 0.92;

    // 失稳剧烈波幅高亮警示边（仅当 |h - 1.0| 异常偏高时显现）
    let extreme = smoothstep(0.65, 1.6, abs(h_c - 1.0));
    color = mix(color, vec3<f32>(0.96, 0.42, 0.28), extreme * 0.45);

    return vec4<f32>(color, 1.0);
}
