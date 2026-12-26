# 鸿蒙端接入说明（混合架构 ArkWeb + ArkUI）

## 一、这一端用到了哪些鸿蒙能力

| 能力 | 用在哪 | 对应 Kit |
|---|---|---|
| ArkUI 声明式 UI | 底部 Tabs、原生记录页 List | ArkUI |
| ArkWeb（Web 组件） | 承载 8 个业务模块 | ArkWeb |
| 系统相册选择器 | 悬浮「相册」按钮选 X 光片 | MediaLibrary Kit |
| 文件读取 + Base64 | 把选中的图片转成 dataURL 注入网页 | CoreFileKit / ArkTS |
| HTTP 网络请求 | 原生记录页直接调 `/api/records` | NetworkKit |
| 状态管理 @State | 加载态、错误态、Tab 切换 | ArkUI |

> 关键点：**诊断记录页完全是原生 ArkUI 渲染**，一个 WebView 都没有；相册选片走的是系统 Picker。这两处就是"这不是套壳"的证据。

## 二、准备

1. 电脑上后端已能访问：`python backend/server.py` → 浏览器打开 `http://127.0.0.1:8000` 正常
2. 安装 **DevEco Studio 5.0 及以上**（HarmonyOS NEXT），首次启动会自动下载 SDK
3. 一台鸿蒙手机（开发者模式 + USB 调试），或模拟器

## 三、步骤

### 1. 新建工程

`File → New → Create Project → Application → Empty Ability`

| 项 | 填写 |
|---|---|
| Project name | `MedAI` |
| Bundle name | `com.yixun.medai` |
| Compatible SDK | API 12（5.0.0） |
| Model | Stage |
| Language | ArkTS |

### 2. 拷入 3 个文件（保持目录结构）

```
entry/src/main/ets/
├── common/Config.ets          ← 新增
└── pages/
    ├── Index.ets              ← 覆盖
    └── RecordsPage.ets        ← 新增
```

### 3. 改后端地址（只改一处）

打开 `entry/src/main/ets/common/Config.ets`：

```ts
export const SERVER_URL: string = 'http://192.168.1.100:8000';
```

改成你电脑的局域网 IP（cmd 执行 `ipconfig`，找 IPv4 地址）。

> ⚠️ 不能写 `127.0.0.1` —— 手机上它指手机自己。

### 4. 加联网权限

`entry/src/main/module.json5`，在 `"module": { }` 里加：

```json5
"requestPermissions": [
  { "name": "ohos.permission.INTERNET" }
],
```

放在 `"pages"` 和 `"abilities"` 之间，前后注意逗号。**不加这行，Web 和原生请求全部失败。**

> 相册用的是系统 Picker，**不需要**申请读相册权限。

### 5. 确认路由

`entry/src/main/resources/base/profile/main_pages.json`：

```json
{ "src": ["pages/Index"] }
```

### 6. 运行

右上角选设备 → ▶ Run。

## 四、验证顺序（很重要）

1. 电脑：`python backend/server.py`
2. **先用手机浏览器**访问 `http://电脑IP:8000`，能打开再继续
3. 打不开 → 同一 WiFi？IP 对？Windows 防火墙放行 8000？
4. 手机浏览器能开、App 白屏 → 看 DevEco Log 的 `onErrorReceive`；多半是地址写成 127.0.0.1

## 五、演示时的三个"原生证据"

1. **底部 Tab 切到「诊断记录」**：纯 ArkUI 列表，滑动流畅，与网页无关
2. **点右下角悬浮「相册」按钮**：弹出的是**系统相册**（不是网页的文件选择框），选完图自动回到诊疗页
3. **关掉 WiFi 再打开记录页**：原生页会显示「连接后端失败」的错误态 —— 说明它真的在发 HTTP 请求

## 六、常见坑

| 现象 | 原因 / 解决 |
|---|---|
| 白屏、无任何请求 | `Config.ets` 用了 127.0.0.1，或没加 INTERNET 权限 |
| 编译报 ArkTS 类型错误 | 把报错行号发我，ArkTS 比 Python 严格，通常是类型标注问题 |
| 页面能开但图表空白 | ECharts 走 CDN，手机没外网。把 `echarts.min.js` 下载到 `frontend/assets/`，改 `index.html` 的引用 |
| 华为手机装不上 hap | 「纯净模式」拦截，关闭后再装；Run 调试安装一般不受影响 |
| 模拟器连不上宿主机 | 部分版本宿主机是 `10.0.2.2`，建议真机演示 |

## 七、打包提交

`Build → Build Hap(s)/APP(s) → Build Hap(s)`，产物：

```
entry/build/default/outputs/default/entry-default-signed.hap
```

## 八、答辩演示脚本（照着走）

1. 打开 App → 「智能诊疗」页加载出工作台
2. 点右下角 **相册** → 系统相册选一张胸片 → 自动回到页面并显示预览
3. 点「开始 AI 诊断」→ 3 秒内出结果 + 热力图
4. 拖动热力图透明度，讲"模型在看哪里"
5. 切到 **诊断记录** Tab → 刚那条已在列表里（原生渲染，证明真入库）
6. 关 WiFi 再刷新记录页 → 展示原生错误态（可选，很加分）
