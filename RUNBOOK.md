# 执行说明：GKX (2020) 复现，在 RTX 5090 机器上运行

这份说明写给帮忙跑模型的同学。不需要了解项目内容，按顺序执行即可。
有三个检查点（标 **【检查点】**），到了之后把输出发给 Gina，确认没问题再继续。

## 0. 概览

要跑的是三个模型（Elastic Net、梯度提升树、神经网络）在 1987–2016 年共 30 个年度窗口上的训练和预测，之后再跑一组扩展模型（E2）。

| 部分 | 用什么算 | 预计耗时（以第 5 步实测为准） |
|---|---|---|
| ENet+H | GPU | 1–3 h |
| GBRT+H | CPU，所有核 | 10–20 h |
| NN1 | GPU | 3–8 h |
| E2 扩展（以上三个模型再跑约两遍） | 同上 | 约为复现的 2 倍 |

GPU 和 CPU 部分可以同时跑，所以复现总共约 1 天，E2 约 1–2 天。

**硬件要求**：NVIDIA GPU（RTX 5090），内存 32 GB 以上（推荐 64 GB），硬盘剩余 30 GB 以上。Windows 和 Linux 都可以。

**中途断了不要紧**：每个年度窗口算完都会存一个检查点文件，重新运行同一条命令会跳过已完成的窗口，从断点继续。不要删除 `results/` 文件夹。

## 1. 收到的文件

```
RUNBOOK.md                   本说明
gkx-vol-regimes-gpu.zip      代码（含 git 历史，不含数据）
data/
  datashare.zip              公司特征数据（压缩包 1.6 GB，解压后 datashare.csv 约 3.8 GB）
  crsp_msf_web.csv.gz        CRSP 月度股票数据（保持 .gz，不用解压）
  ff_monthly.csv             无风险利率
  goyal_monthly.csv          宏观变量
```

## 2. 安装环境

解压 `gkx-vol-regimes-gpu.zip`，得到 `gkx-vol-regimes` 文件夹。下面所有命令都在这个文件夹里执行。

推荐用 conda 新建一个 Python 3.11 环境（没有 conda 的话，用 `python -m venv .venv` 也可以）：

```bash
conda create -n gkx python=3.11 -y
conda activate gkx
```

**先装 GPU 版 PyTorch，再装其他依赖。** 顺序反过来的话，pip 可能装成 CPU 版。RTX 50 系列需要 CUDA 12.8 或更新的版本：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

如果 cu128 的版本装不上，到 https://pytorch.org/get-started/locally/ 选择对应系统和最新的 CUDA 版本，复制它给出的命令。

## 3. 放入数据

解压 `datashare.zip`，把其中的 `datashare.csv`（不要 `__MACOSX` 文件夹）和另外 3 个文件（`crsp_msf_web.csv.gz`、`ff_monthly.csv`、`goyal_monthly.csv`）放进 `gkx-vol-regimes/data/raw/`，然后依次运行：

```bash
python scripts/00_csv_to_parquet.py      # datashare.csv 转成 parquet，约 5–10 分钟
python scripts/02_build_dataset.py       # 构建面板数据，约 10–30 分钟
```

（没有 01 这一步，01 是从 WRDS 下载数据，数据已经提供了。）

完成后 `data/processed/` 里应有 `panel.parquet`、`X.npy`、`X.cols.csv`、`char_cols.csv`、`sigma_12m.parquet`、`sigma_6m.parquet`。

## 4. 检查环境

```bash
python scripts/check_env.py
python -m pytest -q
```

- `check_env.py` 最后应显示 `All checks passed.`。GPU 一行应显示 RTX 5090，且 `GPU matmul test ran`。
- `pytest` 应显示 `22 passed`，约 1 分钟。

## 5. 测速 【检查点 1】

```bash
python scripts/benchmark_fold.py
```

约 10–20 分钟。第一行应为 `device for ENet+H and NN1: cuda`；如果显示 `cpu`，说明 GPU 没有被识别，回到第 2 步。

**把全部输出发给 Gina**，等她确认后再继续。

## 6. 试跑一个窗口 【检查点 2】

```bash
python scripts/03_replicate.py --max-years 1
```

这一步用完整设定跑第一个窗口（1987 年），三个模型都会跑，约 1–2 小时。算出来的结果会存成检查点，正式运行时直接复用，不会浪费。

完成后运行 `python scripts/pack_results.py`，**把生成的 `results_xxx.zip` 发给 Gina**，等她确认。

## 7. 正式运行：复现

开 **3 个终端**，每个都先 `conda activate gkx` 并进入 `gkx-vol-regimes` 文件夹，分别运行：

```bash
# 终端 1（CPU）
python scripts/03_replicate.py --models gbrt
# 终端 2（GPU）
python scripts/03_replicate.py --models nn
# 终端 3（GPU）
python scripts/03_replicate.py --models enet
```

三个都结束后（每个最后会打印 `replication done`），**再运行一次三个模型一起的命令**。所有窗口都已有检查点，这一步只是把三个模型的结果合并成最终文件，几分钟就完成：

```bash
python scripts/03_replicate.py --models enet gbrt nn
```

## 8. 正式运行：E2 扩展

和第 7 步一样，3 个终端分别运行：

```bash
python scripts/04_extend.py --skip e3 --models gbrt     # 终端 1
python scripts/04_extend.py --skip e3 --models nn       # 终端 2
python scripts/04_extend.py --skip e3 --models enet     # 终端 3
```

全部结束后（最后打印 `extensions done`）合并：

```bash
python scripts/04_extend.py --skip e3
```

`--skip e3` 是有意的：E3（交易成本）不需要训练模型，Gina 在自己电脑上做。

## 9. 打包回传 【检查点 3】

```bash
python scripts/pack_results.py
```

把生成的 `results_xxx.zip` 发给 Gina。里面只有预测结果、表格和日志，不包含原始数据。

全部完成后，请删除 `data/` 文件夹（`data/raw`、`data/interim`、`data/processed`）。这些数据来自 WRDS，只能在项目内部使用。

## 10. 常见问题

| 现象 | 处理 |
|---|---|
| `check_env` 提示 sees no CUDA GPU | 装成了 CPU 版 PyTorch：`pip uninstall torch`，再按第 2 步装 cu128 版 |
| 提示 no kernels for sm_120 / `no kernel image is available` | PyTorch 版本太旧，不支持 50 系显卡，按第 2 步重装 |
| GBRT 报内存不足（MemoryError、进程被杀） | 关掉其他占内存的程序；在 `configs/config.yaml` 里把 `compute: threads` 改成核数的一半，然后重新运行同一条命令 |
| 中途断电、报错、关机 | 重新运行同一条命令，会从断点继续 |
| 某个终端报错退出 | 把报错的最后 30 行发给 Gina，其他终端不用停 |

运行期间请把电脑的睡眠关掉（Windows：设置 → 系统 → 电源 → 屏幕和睡眠，都设为"从不"）。

**除了第 10 节提到的 `threads`，请不要修改 `configs/config.yaml`**。超参数和论文一一对应，改了就不是原论文的设定了。
