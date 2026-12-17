# bevy-shallow-water-demo

基于 **Bevy 0.20.1** 的 GPU 2D 浅水波模拟（交错网格 Pipe-Flow + 双缓冲 Ping-Pong Compute Shader）验证工程。

## 核心实现

- **双缓冲纹理**：两张 `256×256` `Rgba32Float` 纹理（`r = h` 水深、`g = u` 右侧管道速度、`b = v` 上侧管道速度）。
- **Bevy 0.20 渲染管线**：通过 `RenderStartup` 初始化 Compute 管线，在 `RenderGraph` Schedule 的 `RenderGraphSystems::Begin` 阶段每帧执行 `A → B`（压力梯度更新速度）与 `B → A`（守恒通量更新水深）两步计算；`Camera2d` 渲染时直接读取最新的 `tex_a`。
- **水面渲染**：`WaterSurfaceMaterial` 通过 `textureLoad` 做手动双线性插值（不依赖 `float32-filterable`），结合梯度法线、池底折射、拉普拉斯焦散近似与菲涅尔高光呈现水面波纹。

## 运行方式

```bash
# 交互模式（左键点击/拖拽起波，Space 双波，C 切换 CFL 稳定/失稳，R 重置）
cargo run

# 确定性批处理截屏（输出单波、双波干涉与 CFL 失稳三张实机截图）
cargo run -- --capture ./shots

# 导出 256×256 同构 CPU 数值对比（CFL = 0.44 vs 0.78 的最大波幅与质量守恒误差）
cargo run -- --export-csv ./cfl_stats.csv
```
