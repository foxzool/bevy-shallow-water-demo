use std::path::PathBuf;

use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::RenderAssets,
        render_resource::{
            AsBindGroup, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor,
            BindGroupLayoutEntries, CachedComputePipelineId, ComputePassDescriptor,
            ComputePipelineDescriptor, Extent3d, PipelineCache, ShaderStages, ShaderType,
            StorageTextureAccess, TextureDimension, TextureFormat, TextureUsages, UniformBuffer,
            binding_types::{texture_2d, texture_storage_2d, uniform_buffer},
        },
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
        texture::GpuImage,
        view::window::screenshot::{Screenshot, save_to_disk},
    },
    shader::ShaderRef,
    sprite_render::{Material2d, Material2dPlugin, MeshMaterial2d},
};

const GRID_SIZE: u32 = 256;
const WORKGROUP_SIZE: u32 = 8;
const POOL_WORLD_SIZE: f32 = 640.0;
const GRAVITY: f32 = 9.8;
const DX: f32 = 1.0;
const STABLE_DT: f32 = 0.14; // CFL = sqrt(9.8) * 0.14 ≈ 0.438 < 0.707
const UNSTABLE_DT: f32 = 0.25; // CFL = sqrt(9.8) * 0.25 ≈ 0.783 > 0.707

/// 双缓冲纹理句柄（在主世界创建，每帧提取到渲染世界）
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
struct WaterImages {
    tex_a: Handle<Image>,
    tex_b: Handle<Image>,
}

/// CPU → GPU 浅水模拟参数（对齐 16 字节 Uniform 布局）
#[derive(Resource, Clone, Copy, ShaderType, ExtractResource)]
#[extract_app(RenderApp)]
struct SimParams {
    dt: f32,
    gravity: f32,
    damping: f32,
    dx: f32,
    drop_x: f32,
    drop_y: f32,
    drop_radius: f32,
    drop_strength: f32,
    reset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            dt: STABLE_DT,
            gravity: GRAVITY,
            damping: 0.996,
            dx: DX,
            drop_x: 0.5,
            drop_y: 0.5,
            drop_radius: 0.032,
            drop_strength: 0.0,
            reset: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

/// 渲染水面用的 2D 自定义材质（只读 tex_a，不依赖 float32-filterable）
#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct WaterSurfaceMaterial {
    #[texture(0, sample_type = "float", filterable = false)]
    water_tex: Handle<Image>,
}

impl Material2d for WaterSurfaceMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/water_surface.wesl".into()
    }
}

/// 渲染世界中的 Compute 管线资源
#[derive(Resource)]
struct ShallowWaterPipeline {
    layout: BindGroupLayoutDescriptor,
    velocity_pipeline: CachedComputePipelineId,
    height_pipeline: CachedComputePipelineId,
}

/// 渲染世界中准备好的两套 Ping-Pong BindGroup（A->B 与 B->A）
#[derive(Resource)]
struct ShallowWaterBindGroups {
    a_to_b: BindGroup,
    b_to_a: BindGroup,
}

#[derive(Resource, Default)]
struct SimUniformBuffer(UniformBuffer<SimParams>);

#[derive(Resource)]
struct CaptureConfig {
    out_dir: Option<PathBuf>,
    frame: u32,
}

#[derive(Component)]
struct HudText;

fn main() {
    if let Some(csv_path) = parse_flag_value("--export-csv") {
        export_cfl_csv(&csv_path);
        return;
    }

    let capture_dir = parse_flag_value("--capture");

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Bevy 0.20.1 GPU Shallow Water (Ping-Pong Double Buffer)".into(),
            resolution: (800, 800).into(),
            resizable: false,
            ..default()
        }),
        ..default()
    }))
    .add_plugins(Material2dPlugin::<WaterSurfaceMaterial>::default())
    .add_plugins(ExtractResourcePlugin::<WaterImages>::default())
    .add_plugins(ExtractResourcePlugin::<SimParams>::default())
    .insert_resource(ClearColor(Color::srgb(0.05, 0.09, 0.13)))
    .insert_resource(SimParams::default())
    .insert_resource(CaptureConfig {
        out_dir: capture_dir,
        frame: 0,
    })
    .add_systems(Startup, setup_scene)
    .add_systems(Update, (drive_capture_or_input, update_hud).chain());

    // 在 RenderApp 注册 Compute 管线初始化、BindGroup 准备与 RenderGraph 计算节点
    let render_app = app.sub_app_mut(RenderApp);
    render_app
        .init_resource::<SimUniformBuffer>()
        .add_systems(RenderStartup, init_shallow_water_pipeline)
        .add_systems(
            Render,
            prepare_shallow_water_bind_groups.in_set(RenderSystems::PrepareBindGroups),
        )
        .add_systems(
            RenderGraph,
            run_shallow_water_compute.in_set(RenderGraphSystems::Begin),
        );

    app.run();
}

fn parse_flag_value(flag: &str) -> Option<PathBuf> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == flag {
            return args.next().map(PathBuf::from);
        }
    }
    None
}

/// CPU 同构 256×256 Pipe-Flow 浅水模拟，导出稳定态 (CFL=0.44) 与失稳态 (CFL=0.78) 对比数据
fn export_cfl_csv(path: &PathBuf) {
    fn run_sim(dt: f32, steps: usize) -> Vec<(f32, f32)> {
        let n = GRID_SIZE as usize;
        let mut h = vec![1.0f32; n * n];
        let mut u = vec![0.0f32; n * n];
        let mut v = vec![0.0f32; n * n];
        let damping = 0.996f32;

        // 初始中心滴水冲量（与 GPU 阶段 1 一致）
        let r2 = 0.032f32 * 0.032f32;
        for y in 0..n {
            for x in 0..n {
                let ux = (x as f32 + 0.5) / n as f32 - 0.5;
                let uy = (y as f32 + 0.5) / n as f32 - 0.5;
                h[y * n + x] += 0.55 * (-(ux * ux + uy * uy) / r2).exp();
            }
        }
        let initial_mass: f64 = h.iter().map(|&val| val as f64).sum();

        let mut stats = Vec::with_capacity(steps);
        let factor = GRAVITY * dt / DX;
        for _ in 0..steps {
            // Pass 1: step_velocity
            for y in 0..n {
                for x in 0..n {
                    let idx = y * n + x;
                    u[idx] = if x + 1 < n {
                        ((u[idx] - factor * (h[idx + 1] - h[idx])) * damping).clamp(-12.0, 12.0)
                    } else {
                        0.0
                    };
                    v[idx] = if y + 1 < n {
                        ((v[idx] - factor * (h[idx + n] - h[idx])) * damping).clamp(-12.0, 12.0)
                    } else {
                        0.0
                    };
                }
            }
            // Pass 2: step_height
            let mut next_h = vec![0.0f32; n * n];
            let mut max_dev = 0.0f32;
            let mut total_mass = 0.0f64;
            for y in 0..n {
                for x in 0..n {
                    let idx = y * n + x;
                    let hc = h[idx];
                    let flux_r = if x + 1 < n {
                        0.5 * (hc + h[idx + 1]) * u[idx]
                    } else {
                        0.0
                    };
                    let flux_l = if x > 0 {
                        0.5 * (h[idx - 1] + hc) * u[idx - 1]
                    } else {
                        0.0
                    };
                    let flux_t = if y + 1 < n {
                        0.5 * (hc + h[idx + n]) * v[idx]
                    } else {
                        0.0
                    };
                    let flux_b = if y > 0 {
                        0.5 * (h[idx - n] + hc) * v[idx - n]
                    } else {
                        0.0
                    };
                    let hn = (hc - (dt / DX) * ((flux_r - flux_l) + (flux_t - flux_b)))
                        .clamp(0.05, 4.5);
                    next_h[idx] = hn;
                    max_dev = max_dev.max((hn - 1.0).abs());
                    total_mass += hn as f64;
                }
            }
            h = next_h;
            let mass_err = ((total_mass - initial_mass).abs() / initial_mass) as f32;
            stats.push((max_dev, mass_err));
        }
        stats
    }

    let steps = 100;
    let stable = run_sim(STABLE_DT, steps);
    let unstable = run_sim(UNSTABLE_DT, steps);

    let mut out = String::from("step,stable_max_dev,stable_mass_err,unstable_max_dev,unstable_mass_err\n");
    for i in 0..steps {
        out.push_str(&format!(
            "{},{:.6},{:.8},{:.6},{:.8}\n",
            i + 1,
            stable[i].0,
            stable[i].1,
            unstable[i].0,
            unstable[i].1
        ));
    }
    std::fs::write(path, out).expect("write csv");
}

fn create_water_image() -> Image {
    // 初始静水：每个像素 vec4(h=1.0, u=0.0, v=0.0, a=0.0)
    let pixel_count = (GRID_SIZE * GRID_SIZE) as usize;
    let mut bytes = Vec::with_capacity(pixel_count * 16);
    for _ in 0..pixel_count {
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
    }

    let mut image = Image::new(
        Extent3d {
            width: GRID_SIZE,
            height: GRID_SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage =
        TextureUsages::COPY_DST | TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    image
}

fn setup_scene(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<WaterSurfaceMaterial>>,
) {
    let tex_a = images.add(create_water_image());
    let tex_b = images.add(create_water_image());

    commands.insert_resource(WaterImages {
        tex_a: tex_a.clone(),
        tex_b,
    });

    commands.spawn(Camera2d);

    commands.spawn((
        Mesh2d(meshes.add(Rectangle::new(POOL_WORLD_SIZE, POOL_WORLD_SIZE))),
        MeshMaterial2d(materials.add(WaterSurfaceMaterial { water_tex: tex_a })),
    ));

    // 顶部极简英文/数字 HUD，避免默认字体缺失中文字形
    commands.spawn((
        Text::new("CFL = 0.44 (Stable) | Click: Ripple | Space: Dual | C: Toggle CFL | R: Reset"),
        TextFont {
            font_size: FontSize::Px(16.0),
            ..default()
        },
        TextColor(Color::srgba(0.88, 0.94, 0.97, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(18.0),
            left: Val::Px(24.0),
            ..default()
        },
        HudText,
    ));
}

fn drive_capture_or_input(
    mut commands: Commands,
    mut params: ResMut<SimParams>,
    mut capture: ResMut<CaptureConfig>,
    mut exit: MessageWriter<AppExit>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window>,
) {
    // 默认每帧清零一次性触发标志
    params.drop_strength = 0.0;
    params.reset = 0.0;

    if let Some(out_dir) = capture.out_dir.clone() {
        capture.frame += 1;
        let f = capture.frame;

        // 阶段 1：单点滴水涟漪扩散（CFL = 0.44 稳定）
        if f == 10 {
            params.dt = STABLE_DT;
            params.drop_x = 0.50;
            params.drop_y = 0.50;
            params.drop_radius = 0.032;
            params.drop_strength = 0.55;
        }
        if f == 78 {
            let path = out_dir.join("01_single_ripple.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }

        // 阶段 2：重置后触发双点滴水干涉与池壁反射（CFL = 0.44 稳定）
        if f == 95 {
            params.reset = 1.0;
        }
        if f == 100 {
            params.dt = STABLE_DT;
            params.drop_x = 0.34;
            params.drop_y = 0.44;
            params.drop_radius = 0.030;
            params.drop_strength = 0.58;
        }
        if f == 114 {
            params.drop_x = 0.66;
            params.drop_y = 0.56;
            params.drop_radius = 0.030;
            params.drop_strength = 0.58;
        }
        if f == 196 {
            let path = out_dir.join("02_dual_interference.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }

        // 阶段 3：重置后切到 CFL = 0.78 超界失稳模式，复现高频网格发散
        if f == 215 {
            params.reset = 1.0;
            params.dt = UNSTABLE_DT;
        }
        if f == 220 {
            params.dt = UNSTABLE_DT;
            params.drop_x = 0.50;
            params.drop_y = 0.50;
            params.drop_radius = 0.028;
            params.drop_strength = 0.52;
        }
        if f == 296 {
            let path = out_dir.join("03_cfl_divergence.png");
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
        if f == 315 {
            exit.write(AppExit::Success);
        }
        return;
    }

    // 交互模式
    if keys.just_pressed(KeyCode::KeyR) {
        params.reset = 1.0;
    }
    if keys.just_pressed(KeyCode::KeyC) {
        params.dt = if (params.dt - STABLE_DT).abs() < 0.01 {
            UNSTABLE_DT
        } else {
            STABLE_DT
        };
    }
    if keys.just_pressed(KeyCode::Space) {
        params.drop_x = 0.36;
        params.drop_y = 0.50;
        params.drop_radius = 0.032;
        params.drop_strength = 0.55;
    }
    if mouse_buttons.pressed(MouseButton::Left)
        && let Ok(window) = windows.single()
        && let Some(cursor) = window.cursor_position()
    {
        let left = (window.width() - POOL_WORLD_SIZE) * 0.5;
        let top = (window.height() - POOL_WORLD_SIZE) * 0.5;
        let u = (cursor.x - left) / POOL_WORLD_SIZE;
        let v = (cursor.y - top) / POOL_WORLD_SIZE;
        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            params.drop_x = u;
            params.drop_y = v;
            params.drop_radius = 0.026;
            params.drop_strength = 0.32;
        }
    }
}

fn update_hud(params: Res<SimParams>, mut query: Query<&mut Text, With<HudText>>) {
    let cfl = params.gravity.sqrt() * params.dt / params.dx;
    let state = if cfl <= 0.707 { "Stable" } else { "Unstable" };
    if let Ok(mut text) = query.single_mut() {
        **text = format!(
            "256x256 Pipe-Flow SWE  |  dt = {:.2}  |  CFL = {:.2} ({})",
            params.dt, cfl, state
        );
    }
}

fn init_shallow_water_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "shallow_water_compute_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_2d(bevy::render::render_resource::TextureSampleType::Float {
                    filterable: false,
                }),
                texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::WriteOnly),
                uniform_buffer::<SimParams>(false),
            ),
        ),
    );

    let shader = asset_server.load("shaders/shallow_water.wgsl");

    let velocity_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("shallow_water_velocity_pipeline".into()),
        layout: vec![layout.clone()],
        shader: shader.clone(),
        entry_point: Some("step_velocity".into()),
        ..default()
    });

    let height_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("shallow_water_height_pipeline".into()),
        layout: vec![layout.clone()],
        shader,
        entry_point: Some("step_height".into()),
        ..default()
    });

    commands.insert_resource(ShallowWaterPipeline {
        layout,
        velocity_pipeline,
        height_pipeline,
    });
}

fn prepare_shallow_water_bind_groups(
    mut commands: Commands,
    pipeline: Res<ShallowWaterPipeline>,
    pipeline_cache: Res<PipelineCache>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    water_images: Res<WaterImages>,
    params: Res<SimParams>,
    mut uniform_buf: ResMut<SimUniformBuffer>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    uniform_buf.0.set(*params);
    uniform_buf.0.write_buffer(&render_device, &render_queue);

    let Some(binding) = uniform_buf.0.binding() else {
        return;
    };
    let (Some(gpu_a), Some(gpu_b)) = (
        gpu_images.get(&water_images.tex_a),
        gpu_images.get(&water_images.tex_b),
    ) else {
        return;
    };

    let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);

    let a_to_b = render_device.create_bind_group(
        "shallow_water_a_to_b",
        &layout,
        &BindGroupEntries::sequential((&gpu_a.texture_view, &gpu_b.texture_view, binding.clone())),
    );
    let b_to_a = render_device.create_bind_group(
        "shallow_water_b_to_a",
        &layout,
        &BindGroupEntries::sequential((&gpu_b.texture_view, &gpu_a.texture_view, binding)),
    );

    commands.insert_resource(ShallowWaterBindGroups { a_to_b, b_to_a });
}

fn run_shallow_water_compute(
    pipeline: Res<ShallowWaterPipeline>,
    bind_groups: Option<Res<ShallowWaterBindGroups>>,
    pipeline_cache: Res<PipelineCache>,
    mut render_context: RenderContext,
) {
    let Some(bind_groups) = bind_groups else {
        return;
    };
    let (Some(vel_pipe), Some(height_pipe)) = (
        pipeline_cache.get_compute_pipeline(pipeline.velocity_pipeline),
        pipeline_cache.get_compute_pipeline(pipeline.height_pipeline),
    ) else {
        return;
    };

    let wg = GRID_SIZE / WORKGROUP_SIZE;
    let encoder = render_context.command_encoder();

    // Pass 1: 读 tex_a，写 tex_b（压力梯度更新管道速度）
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("shallow_water_step_velocity"),
            timestamp_writes: None,
        });
        pass.set_pipeline(vel_pipe);
        pass.set_bind_group(0, &bind_groups.a_to_b, &[]);
        pass.dispatch_workgroups(wg, wg, 1);
    }

    // Pass 2: 读 tex_b，写 tex_a（守恒通量更新水柱高度 + 滴水冲量）
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("shallow_water_step_height"),
            timestamp_writes: None,
        });
        pass.set_pipeline(height_pipe);
        pass.set_bind_group(0, &bind_groups.b_to_a, &[]);
        pass.dispatch_workgroups(wg, wg, 1);
    }
}
