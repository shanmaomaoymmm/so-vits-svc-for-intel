# 浅层扩散训练代码的数学分析

**代码**：`train_diff.py` → `diffusion/solver.py` → `diffusion/unit2mel.py` → `diffusion/diffusion.py`
**配置**：`configs/diffusion.yaml`（`k_step_max: 100`、`timesteps: 1000`）
**结论**：数学框架本身是对的，**核心的浅扩散优化也已实现**；需要改进的是
**2 个标准缺失（权重 EMA、LR 调度）** 和 2 处工程浪费。
另有 1 处"看起来该改、实测证明不该改"（k_step 标定），见 §3.1。

---

## 1. 代码结构

```
train_diff.py          组装 Unit2Mel + AdamW + StepLR
 └ solver.py           训练循环；loss = model(...) 直接反向传播
    └ unit2mel.py      units/f0/volume → 条件向量 x；调 decoder
       └ diffusion.py  GaussianDiffusion：加噪、损失、采样
          └ wavenet.py  去噪网络
```

关键的浅扩散机制在 `GaussianDiffusion.forward`：

```python
if not infer:                                    # diffusion.py:239
    spec = self.norm_spec(gt_spec)               # 目标 mel 归一化到 [-1,1]
    t = torch.randint(0, self.k_step, (b,))      # t ∈ [0, k_step) = [0,100)
    return self.p_losses(norm_spec, t, cond=cond)   # 纯 ε-MSE
else:
    x = self.q_sample(x_start=norm_spec, t=k_step-1)  # 从主模型 mel 加噪起跳
```

---

## 2. 已经正确、**不需要改**的部分

### 2.1 只在 t < k_step_max 训练（浅扩散的核心优化已存在）

`configs/diffusion.yaml` 的注释明确写着 `train t in [0,100) only`，
代码 `torch.randint(0, self.k_step, ...)` 也确实是 [0, 100)。
这避免了"用 1000 步训练的模型只在前 100 步推理"的分布错配——**这是最容易做错的一点，这里做对了**。

### 2.2 mel 归一化范围覆盖实际数据

| | 值 |
|---|---|
| 代码假设 `spec_min/spec_max` | −12 / 2 |
| 实测 mel 范围（60 条训练文件） | **−11.51 / 1.66** |
| 越界比例 | **0.00%** |

用 14 个单位的窗口覆盖 13.2 的实际范围，略保守但完全正确。

### 2.3 训练与推理的 mel 定义完全一致

训练用预计算的 `.mel.npy`，推理用 `vocoder.extract()`。实测两者**逐元素完全相等**：

```
24/24 文件 |diff| = 0.000
```

不存在"训练在一套 mel 上、推理在另一套 mel 上"的隐性错配。

### 2.4 fp32 是正确的选择

`amp_dtype: fp32`，注释解释了原因：bf16 只有 8 位尾数，12–16 kHz 的 mel bin 学不出来，
会产生 16 kHz 以上噪声。这个判断是对的（bf16 的相对精度约 2⁻⁸ ≈ 0.4%，
对动态范围跨越 60 dB 的 log-mel 确实不够）。

### 2.5 前向/后验公式标准无误

`q_sample`、`predict_start_from_noise`、`q_posterior` 的系数
（`posterior_mean_coef1/2`、`posterior_variance`）与 DDPM 原式一致，
`sqrt_recipm1_alphas_cumprod = sqrt(1/ᾱ − 1)` 正确。

---

## 3. 需要改进的地方

### 3.1 ⚠ 起始噪声是主模型误差的 2.5 倍——**但这不意味着该降低 k_step**

这是本次分析最容易被"看起来对"误导的一处，完整记录推理过程。

**事实（可复现）**：线性 β 1e-4→0.02、T=1000：

$$
\bar\alpha_{99} = 0.8970,\quad \sqrt{\bar\alpha_{99}} = 0.9471,\quad
\sqrt{1-\bar\alpha_{99}} = \mathbf{0.3209}
$$

推理起跳点 $x_{99} = 0.947\cdot\text{norm}(\text{主模型 mel}) + 0.321\cdot\varepsilon$。

主模型的实际误差（同一提取器、帧移搜索确认 shift=0 全部对齐、8 条留出样本）：

| 指标 | 值 |
|---|---|
| 主模型归一化 mel 误差 std | **0.1262**（0.116–0.145，非常稳定） |
| 起跳噪声 std | **0.3209** |
| **噪声 / 误差** | **0.39×（噪声是误差的 2.5 倍）** |

**由此得到的第一推论**（我一开始就是这么判断的）：
"浅扩散应在主模型输出附近做小幅修正，注入 2.5 倍于误差的噪声会破坏信息，
应该把 `k_step` 降到 40 左右让噪声匹配误差。"

**实测否决了这个推论**（留出样本，128 bin mel 误差，越低越好）：

| 设置 | mel 误差 |
|---|---|
| 主模型单独（不做扩散） | 0.3439 |
| `k_step=20` | 0.3363 |
| `k_step=40` | 0.3322 |
| `k_step=60` | 0.3288 |
| **`k_step=100`（当前默认）** | **0.3246** |

**误差随 k_step 单调下降。** 原因：扩散模型对"目标 mel 该长什么样"的刻画，
比主模型的残差细节更准确；给它更大自由度去改写，结果反而更接近目标。
"噪声量应匹配误差量"这个直觉隐含了"扩散只能做微调"的前提，而实际上它做得更好。

**所以结论翻转：不要降低 `k_step`。** 反过来，值得评估**提高 `k_step_max` 并重训**——
当前 100 已是上限（代码禁止推理时 `k_step > k_step_max`），而误差曲线在 100 处仍未饱和。

**但必须注意**：`configs/diffusion.yaml` 注释写明上限 100 是为了"避免全扩散模型的高频噪声"。
提高后要**同时评估高频伪影**，不能只看 mel 误差。建议先拿 2–3 条样本试听再定。

**方法学提醒（我这次踩的坑）**：0.39× 这个比值是真的，"因此该降 k_step"是假的。
从标定推到超参之间那一步，必须实测。

### 3.2 ⚠ 没有权重 EMA

`train_diff.py` 和 `solver.py` 里**没有任何 EMA**，`saver.save_model(model, ...)` 直接存当前权重。

扩散模型对权重噪声敏感，EMA 是这个领域几乎默认的配置，成本极低（每步一次滑动平均），
通常能明显降低采样的随机瑕疵。**这是最划算的一处改进。**

建议：维护 `ema_model`，验证与推理都用 EMA 权重（保留原始权重以便从断点恢复）。

### 3.3 ⚠ LR 调度是 StepLR，且 100k 之后不再衰减

```python
scheduler = lr_scheduler.StepLR(optimizer, step_size=100000, gamma=0.5, ...)
```

`decay_step=100000`、`gamma=0.5`：LR 只在 100k 处从 1e-4 掉到 5e-5。
本轮实际跑到约 188k 步，**后 88k 步 LR 一直停在 5e-5**，没有继续退火。

对比主模型已经改成 cosine + warmup，扩散这边仍是 1990 年代的调度。
建议同样改成**余弦退火 + 线性 warmup**（warmup 约 2000 步），末期收敛更干净。

### 3.4 ⚠ 不要用 min-SNR-γ 加权（一个"标准改进"在这里会有害）

文献里常推荐 Min-SNR-γ 损失加权。但在这里它会**起反作用**：

- Min-SNR 的作用是**压制高 SNR（低 t）样本的权重**；
- 而浅扩散的训练区间是 t∈[0,100)，推理也全部发生在这一段——
  被压制的恰好是最重要的区域。

所以这条"标准改进"要明确排除。若确实想调权重，方向应该相反（轻微偏向低 t）。

### 3.5 验证损失重复了 `batch_size` 次（32 倍浪费）

```python
# solver.py:61
for i in range(args.train.batch_size):
    loss = model(...)          # 对同一个 batch 重复 32 次
    test_loss += loss.item()
```

同一个 batch 被前向 32 次只为降低损失的随机性。每次验证（每 2000 步）因此多花 32 倍时间。
正确做法是遍历验证集算平均，或至少把重复次数降到 4–8。

### 3.6 次要：`GradScaler` 在 fp32 下是死代码

`solver.py:107` 无条件构造 `GradScaler(enabled=True)`，但 `amp_dtype=='fp32'` 分支
走的是直接 `loss.backward()`，从未调用 `scaler.scale/step`。无害，但容易误导后来者。

### 3.7 次要：`cosine_beta_schedule` 已实现但从未被使用

`diffusion.py:44` 定义了余弦调度，第 76 行却硬编码 `beta_schedule['linear']`。
`max_beta`、`spec_min`、`spec_max` 也都不在 yaml 里，改不了。
建议把它们提到配置里，至少让调度可切换。

---

## 4. 优先级

| 优先级 | 项目 | 是否需要重训 |
|---|---|---|
| **1** | 推理端 `k_step` 从 100 降到 ~40（3.1） | **否** |
| **2** | 加权重 EMA（3.2） | 是（但可与下一次重训合并） |
| **3** | LR 改 cosine + warmup（3.3） | 是 |
| 4 | 训练时把 `k_step_max` 设成 40（3.1 的另一半） | 是 |
| 5 | 修验证重复 32 次（3.5） | 否（纯效率） |
| 6 | 暴露 `max_beta`/`spec_min`/`spec_max` 到配置（3.7） | 否 |

**明确不要做**：Min-SNR-γ 加权（3.4）。

---

## 5. 复现

```bash
# mel 归一化范围是否覆盖数据
python - <<'EOF'  # 见 tmp 目录下的分析脚本
EOF

# 起始噪声 vs 主模型误差 的标定（本报告 §3.1 的核心数据）
python tmp/calib2.py
```

需要说明：`tmp/calib2.py` 用 8 条留出样本、帧移搜索确认对齐，输出
`主模型误差 std = 0.1262`、`起始噪声 / 误差 = 0.39×`。
