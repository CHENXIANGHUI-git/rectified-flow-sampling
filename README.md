# 固定计算预算下 Rectified Flow 的混合阶采样策略研究

陈向辉 · 深度学习概论及应用

实验研究相同模型调用次数下积分阶数和校正位置的影响。全部命令在本目录运行。需要 Python 3.12 和支持 BF16 的 CUDA GPU，实测 RTX 4060 Laptop。包内保留逐图数据和四张示例，完整图片可由脚本生成，模型权重需单独下载。

## 项目结构与快速核验

无需下载权重，使用 Python 3.12 执行 `python verify_results.py` 即可从 CSV 校验论文数据。完整复现需按下文安装环境，再执行 `.\.venv\Scripts\python.exe reproduce.py`。如已使用原项目的环境，也可执行 `..\..\..\.venv\Scripts\python.exe reproduce.py`（仅适用于“提交材料/学号姓名目录/项目代码”位于原项目下的情况）。

| 文件 | 职责 |
|---|---|
| prompts.txt | 六类提示词，按动物、人物、风景、建筑、静物、复杂关系排列，每类五条 |
| model.py | SupraDiT 网络、文本编码、CFG 速度场和 VAE 加载 |
| run.py | plan 分配预算，solve 积分，grid 枚举实验，run 生成图片或计时 |
| test_plan.py | 检查每组调用次数、常速度终点和基础算法收敛阶 |
| evaluate.py | CLIP 余弦相似度及按提示词配对重采样 |
| results/ | 论文原始统计数据，完整复现实验另存 replicate/ |
| examples/ | 同噪声下四种方法的红狐图像 |
| experiment.ipynb | 可选交互分析，需在当前环境安装 ipykernel |

## 独立安装与下载

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('SupraLabs/Supra2-IMG','model_final_ema.pt',local_dir='models/supra2')"
```

首次运行还会加载 google/flan-t5-base、stabilityai/sd-vae-ft-mse、openai/clip-vit-base-patch32。缓存完整后可以设置 $env:HF_HUB_OFFLINE='1'。安装完成或已有环境时，在本目录执行下面整段即可。

```powershell
$python = '.\.venv\Scripts\python.exe'
$weights = 'models/supra2/model_final_ema.pt'
if (!(Test-Path $python)) { $python = '..\.venv\Scripts\python.exe' }
if (!(Test-Path $weights)) { $weights = '../models/supra2/model_final_ema.pt' }
& $python test_plan.py
& $python run.py --weights $weights --out replicate
& $python run.py --weights $weights --out replicate --bench
& $python evaluate.py replicate
```

- run.py 使用 30 条提示词、种子 42/123/2026、CFG 3.0、256×256，默认批量为 5。相同种子的初始噪声在不同提示词间复用。显存不足可加 --batch 1，浮点结果可能变化。支持整批续跑，修改参数、提示词或权重后请换新的输出目录。
- 每个提示词和种子产生 24 张主实验图、2 张位置消融图和 1 张 Euler 64 参考图。文件名依次为从零开始的提示词编号、种子、方法、真实 NFE。每次 CFG 合批前向计一次。Middle 在中间三分之一用显式中点法，其余用 Euler。Early 和 Late 移动相同的中点步到前段、后段。
- results/paired.csv 保存每图的 CLIP 图文余弦 text 与相对 Euler 64 的图像余弦 ref。summary.csv 给出均值、样本标准差、同预算相对 Euler 的配对差、固定三种子按提示词重采样的 95% 区间、严格胜出次数。Euler 64 仅作参考。timing.csv 记录首条提示词、种子 42、单图三次预热后打乱顺序测五轮的同步时间，单位秒，含采样和解码。新实验数据写到 replicate/。
- experiment.ipynb 可直接分析 CSV，重新生成需要上述环境。Notebook 另需 Jupyter 内核。不同平台的耗时与浮点输出会变化。
- 模型来源 https://huggingface.co/SupraLabs/Supra2-IMG 。model.py 沿用原项目根据官方推理代码实现的网络，模型权重遵循各自上游条款。

