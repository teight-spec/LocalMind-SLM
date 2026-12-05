# Teight Design System

一套面向桌面级 Web 应用的 Apple HIG 风格设计系统，供 Iris、随阅、LocalMind-SLM 三个项目共用。

```
design-system/
├── tokens.css        语义令牌：色彩 / 字阶 / 间距 / 圆角 / 阴影 / 动效 / 层级
├── primitives.css    组件层：按钮、输入、分段控件、列表、浮层、状态
├── preview.html      组件总览（浏览器直接打开，可切换浅色 / 深色）
└── DESIGN_SYSTEM.md  本文件
```

三个项目各自 vendoring 一份副本（`design-system/`），升级时同步替换并核对版本号。
类名统一带 `ds-` 前缀，不会与宿主项目既有类名冲突。

---

## 一、设计原则

1. **内容优先，chrome 退后。** 界面是为阅读和决策服务的，装饰性元素一律让位。
2. **一个界面一个主按钮。** 只有 `.ds-btn--primary` 使用强调色，其余全部走中性填充。
3. **层级靠亮度和阴影，不靠描边。** 页面内部分隔用 `--separator` 发丝线；阴影只给「浮在内容之上」的层。
4. **克制动效。** 只做有因果的过渡（展开、出现、状态切换），时长 80–360ms，曲线统一走 `--ease-*`。
5. **可访问是默认值。** 焦点环、对比度、44px 触控目标、`prefers-reduced-motion` 全部内置，不靠项目自觉。

---

## 二、令牌（tokens.css）

### 2.1 色彩

采用**语义命名**，不出现 `gray-100` 这类调色板名。组件只引用语义令牌，因此换肤只需改令牌。

| 类别 | 令牌 | 说明 |
|---|---|---|
| 文字 | `--label` `--label-2` `--label-3` `--label-4` | 四级文字，重要性递减、透明度递增 |
| 背景 | `--bg` `--bg-2` `--bg-3` | 窗口 → 分组 → 容器 |
| 容器 | `--surface` `--surface-2` `--surface-3` `--surface-inset` | 卡片与控件底色，`-inset` 用于凹陷区 |
| 填充 | `--fill-1` … `--fill-4` | 控件底色，不透明度递进 |
| 分隔 | `--separator` `--separator-strong` `--separator-opaque` | 发丝线，优先用前两个 |
| 强调 | `--accent` `--accent-hover` `--accent-press` `--accent-soft` | **项目唯一的品牌色入口** |
| 状态 | `--success` `--warning` `--danger` `--info` 及各自 `-soft` | 语义状态，不做装饰用 |
| 材质 | `--glass-bg` `--glass-blur` `--glass-border` | 毛玻璃，工具栏与浮层专用 |

深浅色不是两套色板，而是同一套语义的两组取值。深色下：

- 窗口不用纯黑，用 `#1c1c1e` 起步，靠**抬高亮度**表达层级；
- 分隔线改为透明白，避免出现「发光的灰线」；
- 状态色整体提亮（`#30d158` / `#ff9f0a` / `#ff453a`），保证在深底上的对比度。

### 2.2 字体与字阶

字体栈优先系统字体，中文落到 PingFang SC：

```
--font-sans     SF Pro Text → PingFang SC → …
--font-display  SF Pro Display → PingFang SC → …   （标题）
--font-serif    New York → Songti SC → …           （长文正文）
--font-mono     SF Mono → Menlo → …
```

字阶（桌面端基准，非移动端）：

| 令牌 | 字号 | 用途 |
|---|---|---|
| `--text-xs` / `--text-sm` | 11 / 12px | 徽标、说明、时间戳 |
| `--text-base` | 13px | 脚注、密集列表 |
| `--text-md` | 15px | **正文默认** |
| `--text-lg` | 17px | 小标题、对话框标题 |
| `--text-xl` / `--text-2xl` | 22 / 28px | 页面标题 |
| `--text-3xl` / `--text-4xl` | 34 / 44px | 首屏大标题 |

**大字号必须收紧字距**——这是 Apple 排版质感最容易被忽略的一环：

```
--tracking-display  -0.024em   44px 以上
--tracking-title    -0.018em   22–34px
--tracking-body     -0.004em   正文
--tracking-caption   0.01em    12px 以下（反向放宽，保证小字清晰）
```

### 2.3 间距与圆角

- **间距**：4pt 栅格，`--space-1`(4px) 到 `--space-10`(64px)。组件内部只用 8/12/16，区块之间用 24/32/40。
- **圆角**：连续圆角阶梯 `--radius-xs`(4) → `--radius-2xl`(28)。嵌套时遵守 **外圆角 = 内圆角 + 内边距**，否则内外弧线不同心，一眼就廉价。
- **控件高度**：`--control-h-xs`(22) / `-sm`(26) / `--control-h`(30) / `-md`(34) / `-lg`(40) / `-xl`(44)。触控场景不得低于 44px。

### 2.4 阴影

低透明度、多层、扩散大于偏移——模拟真实光源而非描边感：

```
--shadow-xs   发丝描边 + 极轻投影   卡片静态
--shadow-sm   内容块抬升            hover 态
--shadow-md   浮层 / 卡片组
--shadow-lg   对话框 / 抽屉
--shadow-pop  气泡菜单（带 0.5px 环形描边）
```

### 2.5 动效

| 令牌 | 曲线 | 用途 |
|---|---|---|
| `--ease-standard` | `cubic-bezier(.25,.1,.25,1)` | 通用状态切换 |
| `--ease-out` | `cubic-bezier(.16,1,.3,1)` | 进场、进度条 |
| `--ease-spring` | `cubic-bezier(.32,.72,0,1)` | 抽屉、弹层、分段滑块 |
| `--ease-in` | `cubic-bezier(.4,0,1,1)` | 退场 |

时长：`--dur-instant`(80) / `-fast`(140) / `-base`(220) / `-slow`(360) / `-slower`(520)。
**禁止自造曲线和时长。** `prefers-reduced-motion: reduce` 时所有时长自动降为 1ms。

---

## 三、组件（primitives.css）

| 组件 | 类名 | 要点 |
|---|---|---|
| 按钮 | `.ds-btn` + `--primary` `--secondary` `--ghost` `--danger` `--icon` `--pill` + 尺寸 | 按下 `scale(0.975)`；`data-loading` 内置转圈 |
| 输入 | `.ds-input` `.ds-textarea` `.ds-select` `.ds-field` `.ds-search` | 聚焦时描边转强调色 + 3px 光环；错误态走 `--danger` |
| 分段控件 | `.ds-seg` > `.ds-seg__item[aria-pressed]` | 选中项抬起为 `--surface` + `--shadow-xs` |
| 开关 | `.ds-switch` | 40×24 轨道，滑块用弹簧曲线 |
| 容器 | `.ds-card`（`--raised` `--floating` `--inset`）`.ds-glass` | |
| 列表 | `.ds-list` > `.ds-row`（`--interactive`） | 行高 44px 起，行间发丝线 |
| 徽标 | `.ds-badge` `--accent` `--success` `--warning` `--danger` `--solid` | |
| 导航 | `.ds-nav-item` `.ds-toolbar` `.ds-tabs` | 选中态用 `--fill-1` 填充而非强调色 |
| 浮层 | `.ds-backdrop` `.ds-dialog` `.ds-sheet` `.ds-popover` `.ds-menu` `.ds-toast` `.ds-tooltip` | 一律毛玻璃 + `--shadow-lg`/`--shadow-pop` |
| 状态 | `.ds-empty` `.ds-skeleton` `.ds-progress` | 空态必须给出下一步动作 |

---

## 四、接入方式

### 4.1 引入

```html
<link rel="stylesheet" href="design-system/tokens.css" />
<link rel="stylesheet" href="design-system/primitives.css" />
```

打包器项目：

```css
@import "./design-system/tokens.css";
@import "./design-system/primitives.css";
```

> `tokens.css` 只声明变量，可安全置于任何位置；`primitives.css` 会全局接管滚动条、选区与焦点环，请放在项目自有样式**之前**，让项目样式保留覆盖权。

### 4.2 品牌定制

只覆盖 `--accent` 系列，**不要新增第二强调色**：

```css
:root {
  --accent: #8a2b2b;                                   /* 酒红 */
  --accent-hover: #9c3535;
  --accent-press: #742323;
  --accent-soft: rgba(138, 43, 43, 0.1);
  --accent-ring: rgba(138, 43, 43, 0.35);
}
[data-theme="dark"] {
  --accent: #e06c6c;
  --accent-hover: #eb8585;
  --accent-press: #c95858;
  --accent-soft: rgba(224, 108, 108, 0.16);
  --accent-ring: rgba(224, 108, 108, 0.45);
}
```

### 4.3 存量项目接入：令牌桥接

老项目已有自己的变量名时，**不要重写上千行 CSS**，而是建一层桥接，把旧变量指向新令牌：

```css
:root {
  --muted: var(--label-2);      /* 旧名 → 新语义 */
  --line: var(--separator);
  --wash: var(--bg-2);
  --panel: var(--surface);
  --ink: var(--label);
}
```

桥接能一次性统一色彩与层级，风险极低；之后再逐步把硬编码色值替换成令牌。

### 4.4 主题切换

令牌层同时支持三种驱动方式，按项目需要选用：

1. **跟随系统**：不设置 `data-theme`，由 `prefers-color-scheme` 决定；
2. **手动切换**：`document.documentElement.dataset.theme = 'light' | 'dark'`；
3. **多品牌主题**：自定义 `data-theme="warm"` 等，在该选择器下覆盖令牌。

---

## 五、验收清单

改动合并前逐条确认：

- [ ] 全站只有一个强调色，主按钮每屏不超过一个
- [ ] 没有硬编码的十六进制颜色（品牌色与图片除外）
- [ ] 所有圆角来自 `--radius-*`，嵌套圆角同心
- [ ] 所有过渡使用 `--ease-*` / `--dur-*`，且在「减弱动态效果」下无位移
- [ ] 键盘 Tab 遍历时每个可聚焦元素都有可见焦点环
- [ ] 正文对比度 ≥ 4.5:1，大字 ≥ 3:1（深浅色各查一遍）
- [ ] 浅色 / 深色下截图并排比对，无「浅底浅字」「深底深字」
- [ ] 空态、加载态、错误态都有对应组件承载
- [ ] 触控目标 ≥ 44px

---

## 六、版本

| 版本 | 日期 | 变更 |
|---|---|---|
| v1 | 2026-12-05 | 初始版本：令牌层 + 组件层 + 组件总览 |
