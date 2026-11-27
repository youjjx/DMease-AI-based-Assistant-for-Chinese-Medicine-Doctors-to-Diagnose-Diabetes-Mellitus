# DMease 模型文件

| 文件或目录 | 软件用途 |
| --- | --- |
| `public_evidence_kan_ppo.pt` | 根据公开关系为可用候选评分，可在辅助分析中选择 KAN/PPO 策略。模型指纹见 `public_model_manifest.json`。 |
| `planning_v4/` | 约束规划工作区使用的模型。输入包含配对排除、剩余数量和停止动作。 |
| `planning_v5/` | 分子推荐使用的模型，结合症状、靶点及成分亲和度证据逐步生成候选。 |
| `compact_planning.pt` | 紧凑型分子 KAN/PPO 模型，按候选的证据增量和约束特征独立评分。 |
| `nonclinical_kan_ppo.pt` | 使用非临床构造数据的历史模型，供显式启用的旧版流程和回归测试使用。 |

默认分析使用公开证据增益策略。分子模型在加载时核对权重、特征计算版本和证据指纹。模型记录见[分子策略配置](../experiments/v5/planning_selection.json)和[紧凑型模型配置](../experiments/v6/deployment.json)。证据得分用于候选排序，临床解释需由专业人员核查。
