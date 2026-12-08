# DGX 瓷器远程推理

工作台发送已净化的透明 PNG。Hunyuan3D-2mv 使用正面、右侧以及可选的背面、左侧；Hunyuan3D-2.1 Paint 根据生成的网格、由网格渲染的条件图和正面照片生成颜色、金属度和粗糙度。2mv 没有俯视输入通道。生成的材质不能用于判定背面纹饰的真实性。

## 当前安装

Spark 上使用 `~/porcelain-agent3d`。模型、Python 环境、编译出的 CUDA 扩展和推理记录仅保存在该目录。Python 环境只读复用了机器已有的 CUDA PyTorch 包。工作台和数据库留在 Windows。GPU 服务绑定到远端回环地址，无须开放防火墙或配置商业平台 API 密钥。

| 目录 | 内容 |
| --- | --- |
| src/shape | Tencent-Hunyuan/Hunyuan3D-2，提交 `f8db63096c8282cb27354314d896feba5ba6ff8a` |
| src/paint | Tencent-Hunyuan/Hunyuan3D-2.1，提交 `82920d643c0dc2f7bfd7255f45f62d386edfe60c` |
| weights | 多视角几何、PBR 材质、DINOv2 Giant、Real-ESRGAN 权重 |
| worker | 本目录的服务和推理脚本 |
| jobs | 每次请求独立保存净化输入、形状 GLB、OBJ 与 PBR 贴图、最终 GLB 和推理日志 |

## 启动已部署的服务

远端通过用户级 systemd 管理，不修改系统服务或防火墙。

```bash
systemctl --user start porcelain-agent3d.service
systemctl --user status porcelain-agent3d.service
journalctl --user -u porcelain-agent3d.service -n 30
```

Windows 启动 SSH 隧道，使用该设备当前可达的 SSH 别名或 Tailscale 路由。保持此连接。

```powershell
.\scripts\start_dgx_tunnel.ps1
```

另开终端在项目根目录运行下列命令。已有实例时，可用新的端口。

```powershell
$env:QJQN_DGX_URL = 'http://127.0.0.1:18786'
$env:QJQN_PRELOAD_MODELS = 'false'
npm run build
cd backend
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8774
```

在「三维复原 → 智能体重建」选择 DGX，上传同一件器物的正面和右侧面照片。背、左两张可选。平台先核验轮廓和厚宽比，随后调用远端。返回的 GLB 进入本地材质保留、几何检查、侧图校正和版本发布流程。可以用发布版本查看形态对比、以形搜形、历史演化和讲解。DGX 模型在未配置文本服务时显示基于网格测量的部位说明；演示模式也使用这种说明。

## 工作台去背景

在工作台的 `backend` 目录用项目 Python 执行 `python -m app.foreground`，提前下载并校验 U2NetP 权重。默认缓存为 `backend/cache/rembg`，可用 `U2NET_HOME` 改写。权重留在本机，不随 Git 提交。如果已经配置 BiRefNet，它仍优先；两者均不可用时才退回 GrabCut。验收记录中的 `side.frontMethod` 和 `side.sideMethod` 可用于核对本次实际采用的分割方法。

## 重建环境或复现实验

使用已支持 GB10 的 ARM64 CUDA PyTorch 环境。先运行真实 CUDA 张量运算；本机实验使用 PyTorch 2.13.0+cu132、TorchVision 0.28.0+cu132 和 CUDA 13.0 编译器。请保留前述版本的上游代码。模型使用各自上游许可。

1. 将对应的上游提交放入 `src/shape` 和 `src/paint`。把本目录脚本放入 `worker`，安装上游推理所需的依赖。部署环境参考同目录的版本清单。
2. 运行 `python worker/fetch_weights.py`。如使用镜像，可预先指定 `HF_ENDPOINT`。权重仅需下载一次。
3. 运行 `python worker/prepare_source.py` 和 `bash worker/build_cuda.sh`。前者支持离线加载材质权重及不依赖 Blender 的 GLB 导出，后者针对当前 GPU 编译光栅器和网格补洞扩展。
4. 在工作台机器运行 `backend/.venv/Scripts/python deploy/dgx/make_fixture.py <目录>`。将净化后的 front.png 和 right.png 放入远端 `jobs/meiping`。普通样例的正面是馆藏照片，侧面是既有模型渲染。在 `--flat` 模式，四张图都是同一扁腹控制模型的合成视图。
5. 在远端项目目录运行 `venv/bin/python worker/infer.py shape jobs/meiping`，再运行 `venv/bin/python worker/infer.py paint jobs/meiping`。脚本会记录耗时与 CUDA 峰值分配量。对 `jobs/meiping/result.glb` 运行 `worker/verify_glb.py`，核对网格、内嵌 UV 材质和水密结果，服务会自动检查必要权重和原生扩展是否就绪。更换模型或环境后应重新验收。
6. 在工作台一侧运行 `deploy/dgx/smoke_workbench.py`，传入未净化的正面和右侧照片、输出目录、测试用户名，可以附加左、背两张。脚本实际调用远端推理并访问各教学接口。实验报告将分别记录模型数据和离线讲解来源。

`GET /health` 报告服务就绪状态。`POST /generate` 使用 multipart 字段 front/right/back/left 返回二进制 GLB，GPU 正忙时返回 409。Windows 应用通过本地 SSH 转发访问这两个接口。推理产物保留在用户机器上，服务不会上传到商业 3D 服务。

## 已有 DGX 安装升级

将本目录更新后的脚本同步到部署目录的 `worker/` 后，在 DGX 的 `~/porcelain-agent3d` 中运行：

```sh
venv/bin/python worker/prepare_source.py
venv/bin/python worker/test_obj_precision.py
```

补丁将 Hunyuan Paint 的中间 OBJ 顶点坐标改为九位有效数字，保留 float32 顶点差异。UV 与三角面索引格式保持原样。推理进程会重新读取输出 GLB 检查内嵌贴图和水密性；水密检查失败时不会将该文件返回工作台。可对已有作业执行 `venv/bin/python worker/trace_precision.py jobs/<job-id>`，比较同一张上色前网格在两种坐标精度下的边，以及实际导出的 OBJ 和 GLB。
