# 后端运行与 API

后端采用 FastAPI、SQLite、Gemini、Atria 与 GPU 加速的 TripoSR。安装和启动步骤见项目根目录 README。

## 接口

| 方法 | 路径 | 内容 |
| --- | --- | --- |
| GET | /health | 服务、模型配置与加载状态 |
| POST | /api/auth/register、/api/auth/login | 注册或登录 |
| GET、POST | /api/auth/me、/api/auth/logout | 当前账号、退出 |
| GET | /api/artifacts、/api/porcelain/{id} | 搜索馆藏、详情 |
| GET | /api/timeline | 时间轴 |
| POST | /api/recognize | multipart file 图片识别 |
| POST | /api/evolution/match | 器型与特征匹配 |
| POST | /api/reconstruct | 登录后上传并创建任务；视觉识别不可用时仍继续本地重建 |
| GET、DELETE | /api/task/{id} | 实际进度、取消 |
| GET | /api/model/{id}、/api/models | 单个模型、本人历史任务 |
| POST、DELETE | /api/models/{id}/save | 保存或取消保存 |
| GET | /files/{id}/{filename} | 本人的图片、完整网格、浏览网格、热力图 |
| POST | /api/measure、/api/compare | 几何测量与对比 |
| POST | /api/compare/explain | 根据测量与馆藏资料解释差异 |
| POST | /api/ask、/api/ask/part | 自由问答、部位讲解 |
| GET | /api/learning、/api/learning/tasks | 本人学习汇总、公开题目 |
| POST | /api/learning/events、/api/learning/attempts | 记录行为、提交答案 |
| POST、DELETE | /api/favorites/{id} | 收藏或取消 |
| GET | /api/recommendations | 器物与任务推荐 |

完整字段定义可在服务启动后访问 /docs 。

`/api/recognize` 是独立的云端视觉识别接口，需要 Gemini 配置；`/api/reconstruct` 仅把视觉识别作为可选增强，不以云端密钥作为本地 TripoSR 重建的前置条件。

服务默认在启动后通过后台线程预热三维模型，不阻塞文物库等普通请求。`/health` 的 `triposrModel` 字段提供 `idle/loading/ready/error` 状态、当前阶段和设备信息；重建任务也会显示等待预热、图像分割、结构推理和网格提取阶段。设置 `QJQN_PRELOAD_MODELS=false` 可关闭启动预热。

## Porcelain-Agent3D

在「瓷器三维复原」选择「智能体重建」。自动模式优先选择已配置的云端引擎，再选择可用的本地生成引擎或 CPU 轮廓。选择「离线轮廓」可在无外网环境完成前景提取、生成、四视图质检、版本对比和快修。重建记录可从同页重新打开。

- `POST /api/reconstruct/agentic` 接收 multipart `file`。可选 `engine=auto|hunyuan_cloud|tripo_cloud|hunyuan|triposr|silhouette`、`enableMultiview=true`、`maxRefineRounds=0..2`、`shapePrior=auto|flat`、`height`（厘米）。单张正面图无法直接观察厚度，已知器型是扁壶时可选 `flat`，这会将侧厚纳入质检和返工。返回任务 ID，按原有流程轮询。
- `GET /api/task/{id}` 附带 `agentTrace`、`diagnosis`、`versions`、`currentVersion` 和 `refinement`。自动返工会保留候选版本，并根据严重缺陷和可比较的评分发布当前版本。
- `POST /api/models/{id}/refine` 接收 JSON `instruction`、`mode=auto|fast|deep`、可选 `baseVersion`。返回 HTTP 202，轮询任务的 `refinement.status`。快修保留现有材质，再算几何分。重绘需要云端 3D 和图像编辑模型，并会生成新版本。
- 任务文件位于 `outputs/<taskId>.agent/`。净化和渲染图片、GLB 和热力图通过原有私有文件接口提供。真实原图与侧背合成图分别留存，热力图根据原图朝向估计可观测性。

按 [.env.example](.env.example) 配置服务端密钥。高精分割加载本地 BiRefNet General 的 ONNX 权重，权重不可用时使用已缓存的 U2NetP 或 GrabCut。Gemini 图像模型按 `QJQN_GEMINI_IMAGE_MODEL` 启用。云端 3D 会产生按供应商计量的任务。需要云端原图直出对照时，向旧入口 `POST /api/reconstruct` 显式传入相同云引擎。供应商接口见 [腾讯混元 3D Pro](https://cloud.tencent.com/document/api/1804/123447)、[Tripo OpenAPI](https://developers.tripo3d.ai/en/docs/introduction) 和 [Gemini 图像生成](https://ai.google.dev/gemini-api/docs/image-generation)。

使用 `python -m unittest test_agentic_api -v` 跑 API 自测。批量评测脚本 [agent3d_eval.py](agent3d_eval.py) 使用测试账号登录，可从清单读取照片并写出 CSV。默认只跑 CPU 离线路径。四组消融使用 `--groups triposr,hunyuan,cloud-direct,agentic --cloud-engine hunyuan_cloud`，其中后两组共用云端基座。可加 `--render-dir <目录>` 同时生成各组四视图与横向拼图。CSV 中的几何分和轮廓 IoU 是系统指标，人工盲评和真实环拍误差需要独立标注。

TokenHub 用户在 `backend/.env` 配置 `TOKENHUB_API_KEY` 即可选择「腾讯云混元 3D Pro」。默认使用广州接入点和 `hy-3d-3.1`。要启用 TokenHub 辅助视图，可再配置 `QJQN_TOKENHUB_IMAGE_MODEL=hy-image-v3.5-preview`，让云端 3D 直接使用该图像模型返回的临时图片 URL。现有 TC3 路径继续支持直接提交辅助视图。 [TokenHub 混元 3D 调用指南](https://cloud.tencent.com/document/product/1823/137181) · [Hy-Image 图像接口](https://cloud.tencent.com/document/product/1823/135745)

本地答辩机可使用 `./start.ps1 -Demo` 打开隔离的演示数据库和模型缓存。账号和密码保存于本机 `backend/cache/agent3d-demo/查看账号.txt`。在「瓷器三维复原」展开「智能体重建记录」可回看已预置的结果。演示模式在启动时关闭云端凭证和预热。

## 数据

- backend/data/artifacts.json：20 件馆藏及原始元数据、许可、来源和分割轮廓。
- backend/data/images：压缩后的 CC0 馆藏照片。
- backend/data/app.sqlite3：账号、会话、收藏、学习事件、答题记录、任务与模型保存状态。
- backend/outputs：重建图片与模型；文件接口校验账号归属。
- backend/cache：模型权重与真实接口验证数据库。

密码使用带随机盐的 PBKDF2-SHA256 保存；会话令牌以哈希保存，浏览器使用 HttpOnly cookie。上传图片最多12MB；任务按账号保存，服务重启后进行中的任务标为中断，可重新上传。

## 模型与形态

TripoSR 默认自动选择 CUDA，未检测到兼容 GPU 时回退 CPU；默认等值面分辨率128。U2NetP 由轻量 ONNX Runtime 会话直接执行并在进程内复用，避免 rembg 默认导入 PyMatting/Numba 带来的长时间初始化。完整网格用于几何测量，浏览版本简化至最多18,000面；两个版本均嵌入原照片的正面纹饰贴图。三维展示统一高度30；实际馆藏尺寸保留在measurementsText。

photo_surface.py将正面照片投影到模型，并关于前后分界平面镜像到背面，按器物高度和水平曲面位置计算UV，保持侧面衔接。GLB采用KHR_materials_unlit，避免照片中已有的明暗被二次照明改变。update_surfaces.py可在本机为已下载的馆藏及已完成的上传模型重新生成纹理，无需再次调用云端服务。

热力图以表面法线和假设相机方向计算可观测性指标。TripoSR 源码与许可证从[官方仓库](https://github.com/VAST-AI-Research/TripoSR)下载；setup_triposr.py 在源码目录增加 scikit-image marching cubes 的 CPU 适配模块。
