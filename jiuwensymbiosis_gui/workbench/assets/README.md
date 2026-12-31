# GUI 资源

- `favicon.svg` —— 浏览器标签页图标(openJiuwen 官方品牌标,矢量)。`app.py`
  在存在时传给 `ui.run(favicon=...)`;缺失时回落到 NiceGUI 默认图标,不报错。
- `app_icon.png` —— 应用图标(窗口/任务栏/应用菜单)。放一张方形 PNG(建议
  256×256 或 512×512)在此文件名下即生效:`app.py` 会在存在时自动加载,
  `~/.local/share/applications/jiuwen-symbiosis.desktop` 的 `Icon=` 也指向它。
  缺失时回落到系统默认图标,不报错。
- 仿真预览使用内置演示截图（`genesis-demo.webp`、`mujoco-demo.webp`）、[Galbot 缩略图及其 Apache-2.0 来源说明](galbot-one-golf-NOTICE.txt)和原创 SVG 示意图。
  需要真实本地预览时，可在仿真数据根的 `outputs/simulator-assets/previews/` 放置不超过 512 KiB 的 WebP，
  文件名使用资产 ID 加 `.webp`，组合场景使用 `interioragent-moz1.webp`。建议使用 16:9 横图。
  这些文件只在本地工作台展示，无需将授权资产的截图打包分发。
