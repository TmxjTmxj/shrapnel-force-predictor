# 弹片力值机器学习预测系统 ⚙️

> 一个从 **CAD 参数化建模 → CAE 批量仿真 → 机器学习回归** 的完整工业件力值预测流水线。

用代码随机生成 200 组弹片零件参数，在 Creo 中参数化批量建模，再经 Abaqus 逐一仿真提取最大受力，最后训练 7 种机器学习回归模型，实现对「任意零件尺寸 → 最大力值」的秒级预测，平均精度差异 **3.72%**。

> 🎯 这是我的第一个 AI 作品：没有现成 agent，只有一只手工构建的流水线——一个零件，Creo 统一参数修改批量生成微调模型，再手动逐个仿真。

## ✨ 功能特性

- 🧩 **参数化数据生成**：按设计范围 4:3:3 分策略随机生成训练参数（重叠区 / 独有区 / 边缘区）
- 🛠️ **多模型训练对比**：线性回归、岭回归、Lasso、随机森林、梯度提升、SVR、神经网络，7 模型同台竞技 + 交叉验证
- 📊 **完整评估可视化**：模型误差对比、R² 对比、预测 vs 实际散点、残差分布
- 🎯 **交互式预测**：单条预测 / Excel 批量预测 / 手动多组预测，一键导出结果
- 📦 **模型持久化**：训练完成即序列化，后续直接加载使用

## 🏗️ 项目流水线

```
随机参数生成 (数据生成.py)
      │  200 组零件尺寸参数（厚度 / 角度 / 距离）
      ▼
Creo 参数化批量建模
      │  ✅ 零件模板 + 统一参数驱动，一键生成 200 个变体模型
      ▼
Abaqus 逐一仿真
      │  ⏱ 手动逐个提交，提取每个零件的最大受力 Force
      ▼
Excel 数据集 (shuju.xlsx)
      │  H / S1 / S2 → Force，共 210 条
      ▼
机器学习训练 (force_predictor.py)
      │  7 模型对比 → 交叉验证 → 最佳模型调优 → 保存
      ▼
在线预测 (main.py + force_prediction_model.pkl)
      💡 输入尺寸，秒级输出力值预测
```

## 📁 目录结构

```
shrapnel-force-predictor/
├── 数据生成.py                    # 随机生成 200 组训练参数（4:3:3 分区策略）
├── shrapnel_training_data_200.xlsx # 生成的训练参数（200 组）
├── force_predictor.py             # 模型训练 / 对比 / 调优 / 预测 / 持久化
├── shuju.xlsx                     # 仿真得到的数据集（H, S1, S2 → Force，210 条）
├── 检测数据.xlsx                   # 独立校验集（12 条，含预测值与精度差异）
├── force_prediction_model.pkl     # 训练好的最佳模型（含 scaler 与配置）
├── main.py                        # 交互式预测程序（单条 / 批量 / 手动）
├── model_analysis.png             # 模型评估可视化
├── 仿真过程演示.mp4                # Abaqus 仿真流程演示（压缩版）
└── requirements.txt
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 依赖：`pip install -r requirements.txt`

### 方式一：直接使用已训练模型（推荐）

```bash
# 已训练好，模型文件在仓库内，直接运行
python main.py
```

主界面提供：

| 选项 | 功能 |
|------|------|
| 1 | 预测单个数据（输入 H / S1 / S2） |
| 2 | 批量预测（Excel 文件，含 H / S1 / S2 三列） |
| 3 | 手动输入多组数据 |
| 4 | 查看模型信息与各模型性能对比 |
| 5 | 退出 |

### 方式二：从零重新训练

```python
from force_predictor import ForcePredictor

predictor = ForcePredictor('shuju.xlsx')
predictor.load_data()
predictor.prepare_data(feature_cols=['H', 'S1', 'S2'], target_col='Force')
predictor.train_models()                    # 7 模型对比，自动选最佳
# predictor.hyperparameter_tuning('随机森林')   # 可选：网格调优
predictor.visualize_results()               # 生成 model_analysis.png
predictor.save_model('force_prediction_model.pkl')
```

### 代码内直接预测

```python
from force_predictor import ForcePredictor

predictor = ForcePredictor('shuju.xlsx')
predictor.load_model('force_prediction_model.pkl')

force = predictor.predict(H=10.5, S1=25.3, S2=18.7)   # 单条预测
```

## 📊 模型评估

7 种回归模型统一按 RMSE / MAE / R² / 5 折交叉验证 RMSE 对比，自动选取最优模型。

![模型评估可视化](model_analysis.png)

独立校验集（12 条，未参与训练）实测：**预测值与仿真值平均精度差异 3.72%**。

## 📝 数据说明

| 文件 | 内容 |
|------|------|
| `shrapnel_training_data_200.xlsx` | 200 组参数：重叠区 80 / 图一独有区 60 / 图二边缘区 60 |
| `shuju.xlsx` | 210 条仿真结果：厚度 H、面积 S1、面积 S2 → 最大力 Force |
| `检测数据.xlsx` | 12 条独立校验数据（仿真值 vs 预测值 vs 精度差异） |

## 📄 License

[MIT](LICENSE)
