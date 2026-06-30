# DR-CPSQ-AIM

**语言：** [English](README.md) | 中文

域随机化跨面板源查询声学逆模型（**DR-CPSQ-AIM**）用于基于仿真的肺部爆裂音样声源三维定位。模型输入来自双平面声学传感背心，在胸前和背部共布置 48 个虚拟传感器。

本仓库目前只发布**代码**。COMSOL 导出数据、处理后的训练数据集、模型权重和论文生成结果体积较大，将通过其他平台单独发布。

## 模型概览

模型根据多频复声压响应估计肺内一个或两个声源的三维坐标。每个频率样本被表示为 `48 x 7` 的传感器特征矩阵，其中包含传感器坐标和复声压相关声学特征。

![DR-CPSQ-AIM 模型架构](docs/figures/model_architecture.png)

最终频域模型包含三个核心部分：

- **显式跨面板编码（ECP）：** 胸前和背部传感器面板共享卷积编码器，并通过双向跨面板注意力学习前后面板之间的声学对应关系。
- **源查询解码：** 使用可学习的 source queries 读取声学记忆，预测无序的单声源或双声源坐标。
- **多频融合预测：** 将不同频率下的逐频预测聚合为场景级定位结果，提高定位稳定性。

### 显式跨面板编码

![显式跨面板编码](docs/figures/ecp.png)

ECP 模块保留双平面背心的空间结构，不直接把所有传感器简单拉平成一条向量。模型先分别编码胸前和背部面板，再通过前到后、后到前的注意力交互形成 48 个声学 token。

### 源查询预测

![源查询预测](docs/figures/source_query.png)

源查询解码器避免了双声源任务中的固定顺序假设。训练时使用 Hungarian 匹配，将预测 query 与真实声源坐标进行置换不变匹配。

## 仓库结构

```text
dataset/        单声源和双声源 CSV 数据加载器
network/        声学逆定位神经网络结构
training/       训练、消融、鲁棒性和评估脚本
utils/          COMSOL 表格预处理与绘图工具
visualization/  早期可视化和分析脚本
docs/figures/   README 使用的轻量示意图
```

## 环境配置

建议使用 Python 3.10 或更高版本。

```bash
pip install -r requirements.txt
```

如果需要 GPU 训练，请先安装与服务器 CUDA 版本匹配的 PyTorch，再安装其他依赖。

## 基本流程

1. 从 COMSOL 导出单声源和双声源参数扫描探针表。
2. 将原始 COMSOL CSV 处理为干净训练表：

```bash
python utils/process_4cm_inlung_exports.py
python utils/process_scan2_exports.py
```

3. 训练域随机化频域模型：

```bash
export V2_EPOCHS=300
export V2_BATCH_SIZE=384
export REVIEW_RUN_NAME=domain_randomized_no_time

python training/train_v2_domain_randomized.py
```

4. 评估声源和传感器扰动下的鲁棒性：

```bash
export V2_BATCH_SIZE=384
export DR_EVAL_REPEATS=10

python training/eval_domain_randomization.py
```

详细实验命令见 [DOMAIN_RANDOMIZATION_RUNBOOK.md](DOMAIN_RANDOMIZATION_RUNBOOK.md)。

## 数据集说明

仿真数据集暂未包含在本 Git 仓库中。后续数据集发布后，可在此处补充下载链接；下载后的文件应根据 runbook 放置到 `data/` 或 `4cm/` 目录。

## 引用

本项目对应论文仍在整理中。论文或数据集条目发布后，将在此处补充引用格式。

