# 实拍双视角复原 · 明代景德镇青花扁壶

大都会艺术博物馆将正面与窄侧面照片收录在[同一件藏品的记录](https://www.metmuseum.org/art/collection/search/42505)下。馆藏号 **1991.253.37**，英文名 *Flask with Medallion*，年代为 15 世纪早期。馆方标注照片为 Public Domain。青花团纹所在的宽面和双耳重叠的窄面提供了两种不同的轮廓。

| 工作台输入 | 馆方照片 | 本次上传文件 |
| --- | --- | --- |
| 正面 | [DP342648](https://images.metmuseum.org/CRDImages/as/web-large/DP342648.jpg) | [front-DP342648.jpg](front-DP342648.jpg) |
| 侧面，放入 right 通道 | [DP342660](https://images.metmuseum.org/CRDImages/as/web-large/DP342660.jpg) | [side-DP342660.jpg](side-DP342660.jpg) |

输入文件保留了馆方照片的完整画面，经等比缩放并另存为 JPEG。馆方数据未提供相机位姿或标定，两张照片按可见器形分配视角。没有使用合成视图，底部照片也没有送入推理。

![馆方照片与 DGX 收到的两张去背景输入](inputs.jpg)

净化保留了正面的大部分轮廓，但耳孔中仍有背景，侧面腹部右缘也带入了一块阴影。由这两张图得到的厚宽比属于图像估计，不能代替卡尺测量。未使用实物扫描作参照。

## DGX 实测结果

| 阶段 | 结果 |
| --- | --- |
| Hunyuan3D-2mv 几何 | 89.99 秒，峰值 CUDA 分配量 5.691 GiB，原始 651,132 面 |
| Hunyuan3D-2.1 Paint | 86.76 秒，峰值 CUDA 分配量 13.443 GiB |
| 工作台发布 v1 | 110,000 面，9,884,288 字节（9.43 MiB），包含 2048² 基础色及 2048² 金属度／粗糙度贴图 |
| 水密性 | 原始白模未通过，上色前减面网格通过，DGX 带材质导出和工作台发布 GLB 均未通过 |
| 厚宽比 | 双照轮廓估计 0.8078，模型腹部 0.6039，相差 0.2039；无独立实测厚度 |
| 验收 | 测量、质量检查、馆藏比较、指纹检索、历史演化、部位讲解六个接口成功返回；本地 10 项相关回归通过 |

按几何位置焊接后，最终网格有 0 条开放边，另有 2 条边各被超过两个三角面共用，未达到水密验收条件。两次检查可将问题定位到上色前网格与带材质导出之间，具体原因仍待排查。接口调用成功不代表网格通过验收。

![本次发布模型的正面、侧面、背面及底面](inspection.png)

生成结果保留了扁腹轮廓和正面团纹，但正视图外缘可见块状残留。背面和底面为模型推断，本次未验证其纹饰真实性。计时包含阶段内权重加载和生成，未计传输与工作台后处理。完整数值见 [metrics.json](metrics.json)。

## 复跑

在已连接 DGX 的工作台上，用项目的 Python 环境从仓库根目录执行以下命令。交互输入隔离实验账号的密码，已有账号可省略 `--register`。

```sh
python deploy/dgx/smoke_workbench.py docs/dgx-experiments/met-42505/front-DP342648.jpg docs/dgx-experiments/met-42505/side-DP342660.jpg backend/cache/dgx-workbench/met-42505 --category 扁壶 --username met42505_run --register
```
