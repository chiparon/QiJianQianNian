# 器见千年

瓷器智能学习与演化分析平台：文物库、单图三维重建、历史时间轴、形态对比、带来源的知识问答和互动学习。

## `zzh` 分支更新

本次以团队提供的 `master` 源码为基础，更新了 `zzh` 上的文物库、三维复原、历史演化、形态对比、学习中心和 Android 工程。原 `zzh` 的历史演化数据与实现文件保留在分支中，页面现通过统一的馆藏接口读取数据。

- **馆藏建模**。从馆藏正面照片提取器身轮廓、沿周向补全纹饰，并为器口单独建模和贴图。对白釉暗花罐（`cma-76524`）重新校准了圆唇、短颈和内壁明暗。侧背纹饰和内壁深度由单张馆藏照片估计。
- **AI 讲解**。20 件文物的讲解统一使用文物库的原始馆藏照片和对应 GLB。打开详情页的「AI讲解」可直达该器物。切换器物时，照片、模型和问答上下文同步更新。从三维复原进入「馆藏 AI 讲解」会打开馆藏浏览。
- **首页展示**。给北宋磁州窑梅瓶（`cma-119681`）定制了釉面材质、侧光、展台阴影和镜头。保留实时拖动旋转，在手机布局下给展品名称留出空间，点击名称可打开馆藏详情。
- **Android**。将上述前端更新同步到 Capacitor 工程，按电脑的局域网地址构建调试版。连接配置示例见 [.env.android.example](.env.android.example)，构建和真机检查见下文。

### 效果预览

白釉暗花罐器口。上排为修改前，下排为修改后，同列使用相同视角。

![白釉暗花罐器口优化前后对比](docs/zzh-previews/jar-rim-comparison.png)

首页磁州窑梅瓶。左图为正面，右图为拖动后看到的侧面。

![首页磁州窑梅瓶正面与侧面](docs/zzh-previews/meiping-showcase.png)

### 验证

本地核对了 20 件馆藏的照片和模型路径、白釉暗花罐新版 GLB，以及梅瓶在桌面和手机宽度浏览器中的渲染、旋转和详情链接。Android 调试包的签名和内置后端地址已检查，手机上的安装和交互需在真机上验证。

## 本机运行

在项目目录运行 PowerShell：

```powershell
npm install
npm run build
./start.ps1
```

打开 http://127.0.0.1:8000 。启动脚本优先使用 `backend/.venv`，其次使用 `qjqn-gpu` Conda 环境。首次启动时会在后台下载并预热模型权重。服务同时提供前端页面与 API；开发时可另行运行 `npm run dev`，Vite 将 API、图片和模型请求转发至 8000 端口。Gemini 图片识别是可选增强项：未配置密钥或视觉服务暂时不可用时，系统会跳过器型识别并继续执行本地三维重建。

后端启动后会在后台预热当前使用的三维模型，网页和普通 API 不会被阻塞。`/health` 和三维复原页面会显示“读取权重、加载到 CUDA、已就绪”等状态；保持后端进程运行可避免重复冷加载。若只需运行不使用重建的轻量服务，可在 `.env` 设置 `QJQN_PRELOAD_MODELS=false`。

## Android 真机运行

Android 端已经使用 Capacitor 接入，包名为 `cn.qijianqiannian.app`。构建需要 JDK 21 和 Android SDK 36。脚本优先读取 `JAVA_HOME`、`ANDROID_HOME` 和 `GRADLE_HOME`，也可识别 `backend/cache/android` 下的 `jdk`、`sdk` 和 `gradle-8.14.3`。手机和电脑需连接同一局域网。

```powershell
# 1. 自动把电脑当前局域网 IPv4 写入本机 Android 配置
npm run android:configure

# 识别失败时可手动指定
npm run android:configure -- 192.168.1.11

# 2. 构建网页并同步到 Android 工程
npm run android:sync

# 3. 允许手机访问后端（网页本机运行仍使用普通的 ./start.ps1）
./start.ps1 -Lan

# 4. 打开 Android Studio，连接手机后点击 Run
npm run android:open

# 或直接生成调试 APK
npm run android:apk
```

真机首次调试若无法连接，先在手机浏览器访问 `http://电脑IPv4:8000/health`；无法打开通常是网络不同或 Windows 防火墙未允许 Python。局域网地址变化后重新执行 `android:configure` 和 `android:sync`。Android 端支持后置摄像头拍照、相册选择和分辨率/曝光/清晰度预检；账号采用 Bearer 会话，私人图片和 GLB 使用两小时有效的单文件签名链接，不会公开模型目录。

## 新环境安装

推荐 Python 3.10、Node.js 20 或更高版本。RTX 4060 8GB 等 NVIDIA 显卡使用 CUDA 环境：

```powershell
conda create -n qjqn-gpu python=3.10 pip -y
conda run -n qjqn-gpu python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
conda run -n qjqn-gpu python -m pip install -r backend/requirements.txt
conda run -n qjqn-gpu python backend/setup_triposr.py
Copy-Item backend/.env.example backend/.env
```

在 `backend/.env` 填写模型配置。密钥只由后端读取，文件已被 Git 忽略。

| 配置 | 用途 |
| --- | --- |
| ATRIA_BASE_URL / ATRIA_MODEL / ATRIA_API_KEY | 知识问答、对比分析与解释题评阅 |
| GOOGLE_GEMINI_BASE_URL / GEMINI_MODEL / GEMINI_API_KEY | 图片识别与馆藏资料翻译 |
| TRIPOSR_RESOLUTION | 网格提取分辨率，默认 128 |
| QJQN_DEVICE | `auto` 优先 CUDA，亦可强制设为 `cuda` 或 `cpu` |
| QJQN_RECONSTRUCTION_ENGINE | `auto` 默认按 TripoSR→InstantMesh 顺序选择；也可显式指定 triposr/sf3d/instantmesh/hunyuan 一种。页面上的快速/精细开关会按请求覆盖这一项 |
| SF3D_BAKE_RESOLUTION | SF3D 纹理烘焙分辨率，8GB 显存建议 1024 |
| QJQN_DB_PATH | 可选 SQLite 路径，默认 backend/data/app.sqlite3 |

当前本地可直接跑的是 TripoSR（快速）和 Hunyuan3D-2mini（精细，8GB 显存可跑）；InstantMesh 走云端 Space、需 HF token；SF3D 按团队当前安排暂停接入。各引擎权重均缓存于 `backend/cache`，推理优先使用 CUDA；Windows 等值面提取使用 scikit-image 以避免本地编译扩展。SF3D 若后续启用，其权重需先在 Hugging Face 接受 `stabilityai/stable-fast-3d` 的许可并登录。

## 已接入功能

单图复原默认使用「快速」。TripoSR 估计三维结构，再按照片校正正面网格与纹饰。「精细」使用 Hunyuan3D。单图结果可通过「补拍环绕照片」带入正面图，继续用 Meshroom 建档。

- 文物库：20 件馆藏，唐、宋、元、明、清各 4 件；名称搜索、朝代与器型筛选、图片、尺寸、馆藏编号、来源与收藏。
- 三维重建：可选器型识别、**快速（TripoSR，约 10 秒）与精细（Hunyuan3D，约 1 分钟）两档可在页面直接切换**、无视觉密钥降级、实际阶段进度、取消任务、简化浏览网格、完整 GLB 下载、模型保存与恢复，以及彻底删除任务及其上传图片和模型。
- 环绕建档（页面 `/multiview`）：上传 2–40 张环绕照片，走 Meshroom 摄影测量得到真实几何与实拍贴图；适合能绕器物一周拍摄的教学标本，展柜内文物仍走单图复原。
- 多引擎同图对比（页面 `/engine-compare`）：同一张照片分别用不同引擎生成，保留各自的主体网格并统一朝向和尺度。可切换照片纹理与几何视图，并查看几何 GLB 的顶点、面数、水密性、欧拉数和大小。
- 历史演化：可拖动时间轴；上传器物按器型和可见特征检索同类馆藏；缺少同类记录时显示空状态。
- 形态对比：统一展示高度，计算口径、腹径、足径、比例和腹径位置；同步视角、部位对齐和带资料来源的 AI 差异分析。
- AI 讲解：整体与部位问答、自由输入、当前器物上下文、TF-IDF 检索和馆藏引用。
- 学习中心：注册登录、探索记录、学习时长、进度、收藏、判断、工艺、观察、排序和自由解释题；服务端判分与 AI 评阅。
- 首页：根据已探索器型推荐未探索馆藏与未完成任务。

馆藏数据与照片来自[克利夫兰艺术博物馆 Open Access](https://www.clevelandart.org/open-access)，逐件记录 CC0 许可和原始链接。历史器物三维形态采用前景分割后的照片轮廓建模，正面纹饰由原照片投影并嵌入GLB；上传器物采用本地三维引擎网格，同样保留正面照片纹饰。背面采用正面镜像纹理，前后对称。馆藏厘米尺寸与高度统一为30的展示坐标分别保存。

## 数据与隐私

- 上传的照片、生成的三维模型和浏览网格只保存在运行后端的本机（`backend/data` 与 `backend/outputs`），不随前端分发；私人文件通过两小时有效的单文件签名链接访问，不公开模型目录。
- 用户可以随时删除自己的上传内容：调用 `DELETE /api/models/{taskId}` 会永久删除该任务的原图、完整 GLB、浏览网格、热力图和数据库记录。进行中的任务需先取消再删除。
- 学习中心的答题记录属于学习成果，删除模型时会保留，不会一并清除。
- 没有配置云端密钥时，整条重建链路可完全离线运行，图片不会发送到第三方。

## 验证

```powershell
Set-Location backend
# 使用 qjqn-gpu 环境的 python（按本机实际路径替换）
& "D:\SoftWare\Anaconda\envs\qjqn-gpu\python.exe" -m unittest test_photo_surface test_platform test_morphology -v
# 真实 API 与重建全流程验证（会调用已配置模型服务）
& "D:\SoftWare\Anaconda\envs\qjqn-gpu\python.exe" live_smoke.py
# 页面引擎选择闭环：非法引擎应 400，指定引擎产物的 modelMethod 应回显该引擎
& "D:\SoftWare\Anaconda\envs\qjqn-gpu\python.exe" test_engine_select_api.py 8000 triposr
```

`live_smoke.py` 使用独立的 `backend/cache/smoke.sqlite3` 数据库，验证问答、识别、重建、文件访问、保存和对比。

数据重新导入：

```powershell
& "D:\SoftWare\Anaconda\envs\qjqn-gpu\python.exe" backend/import_collection.py
```

API 入口与存储说明见 [backend/README.md](backend/README.md)。
