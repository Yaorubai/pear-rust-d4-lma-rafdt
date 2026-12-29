# Paper 2 Standalone Codebase (`D4 + LMA + RA-FDT`)

本目录为副论文（SPIE *Journal of Electronic Imaging*, **Paper 2**）的**独立整理纯净版代码库**，仅保留论文最终方案 **`Ours = D4 + LMA + RA-FDT`** 及其最小必需的训练、评估、配置与单元测试。

## 核心模块清单

| 模块 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| **D4 二面体群等变增强** | `engine/data/transforms/random_d4.py` | 训练期 8 种正方形对称变换（`0°/90°/180°/270°` + 镜像），推理 0 参数 / 0ms |
| **D4 群逆映射与边置换** | `engine/deim/d4_group.py` | `transform_image` / `transform_boxes` / `inverse_boxes` / `inverse_edges` |
| **LMA 线性流形增广** | `engine/data/transforms/linear_manifold_aug.py` | 训练期亮度/对立色/锐度随机扰动（`p_color=0.85, p_sharp=0.5`），推理 0 参数 / 0ms |
| **RA-FDT 分布输运一致性** | `engine/deim/rafdt_loss.py` | 双视角 GT 对齐 1D $W_1$ FDR 分布一致性损失（`d03_rafdt_w1`, `teacher='quality'`） |
| **RA-FDT 双视角训练步** | `engine/solver/rafdt_step.py` | 由环境变量 `RAFDT_MODE` 触发的可选配对训练步（默认 `off`） |
| **基座检测器** | `engine/deim/hybrid_encoder.py`、`engine/deim/dfine_decoder.py`、`engine/deim/orchard.py` | 对应论文已训练 `10.30M / 35.05 GFLOPs` 基座（`use_p2_sem: true`, `use_halv: true`, `orchard_flags: R`） |

> **重要说明**：论文表 1–5 的全部 `B00` / `D01` / `R03` 实验均基于同一 `10.30M / 35.05 GFLOPs` 基座（`configs/deim_dfine/deim_hgnetv2_s_gymnsa_grouped_v3_halv.yml`）。为保证与论文权重和数值 100% 一致，本目录保留了该基座必需的 `use_p2_sem`、`use_halv` 与 `orchard.py`（`R`），但已彻底清除主论文的 `HRSV`、`Canopy-Gauge/CRN`、`PhysUDA`、`P1-SC`、`P1-G`、`neg_score_cap`、`JM-MAL` 等模块。

## 已清理内容

1. **主论文（Paper 1）残留**：已从 `engine/deim/dfine_decoder.py` 与 `deim_criterion.py` 清除 `HRSV`（`HRSVModule`、`stable_hrsv_image_id`）、`neg_score_cap`、`JM-MAL` 等全部代码与配置项。
2. **副论文试错/淘汰模块**：已删除以下全部文件与分支：
   - 代码：`bico_kernel.py`、`virtual_sortie.py`、`test_ddf_monotone.py`
   - 测试：`test_bear.py`、`test_bico_kernel.py`、`test_cbpc_odur*.py`、`test_gcqs.py`、`test_tacs.py`
   - 工具：`check_virtual_sortie.py`、`diagnose_cbpc_odur_probe.py`、`diagnose_d0_d2.py`、`diagnose_d1_gcqs.py`、`diagnose_gymnsa_frozen.py`、`eval_fdr_poe_full.py`、`probe_b1_b2_frozen.py`
   - 配置：`configs/gcqs_tacs/`、`configs/gcqs_tacs_90ep/` 以及 `B10v2*` / `B11v2*` / `B13*` / `E01*` / `E10*` / `E11*` / `D01_d4_ddf*` / `D01_d4_ulqe*`
   - 钩子：从 `ema.py`、`det_engine.py`、`det_solver.py` 清除 `cbpc` / `odur` / `virtual_sortie` 全部钩子。

## 配置文件（`configs/paper2_ours/`）

保留 3 套数据划分（`ca` = `cross_altitude`, `gs` = `grouped_std`, `cb` = `cross_batch`）× 4 组核心配置（共 12 个）：
- `B00_noLMA_{ca,gs,cb}_s0_22.yml`：DEIM-S 基线
- `D01_vflip_{ca,gs,cb}_s0_22.yml`：`+ V-Flip` 消融
- `D01_d4aug_{ca,gs,cb}_s0_22.yml`：`+ D4`
- `D01_d4_lma_{ca,gs,cb}_s0_22.yml`：`+ D4 + LMA`

> 配置文件中的 `img_folder` / `ann_file` 默认保留原服务器路径，本地或其他机器运行时请通过 `-u` 覆盖或改为本地 `GYMNSA` 数据集路径。

## 运行命令示例

```bash
# 1. 运行单元测试
python -m unittest tests.test_random_d4 tests.test_rafdt -v

# 2. 训练 D4 + LMA（以 cross_altitude 为例）
python train.py -c configs/paper2_ours/D01_d4_lma_ca_s0_22.yml -t <pretrained_coco.pth> --seed 0 --use-amp

# 3. 训练完整 Ours: D4 + LMA + RA-FDT（通过环境变量启用配对训练）
RAFDT_MODE=d03_rafdt_w1 RAFDT_WEIGHT=0.25 RAFDT_BOX_WEIGHT=0.0 RAFDT_TEACHER=quality RAFDT_SYMMETRIC=0 \
  python train.py -c configs/paper2_ours/D01_d4_lma_ca_s0_22.yml -t <pretrained_coco.pth> --seed 0 --use-amp

# 4. D4 等变误差诊断（表 4）
python tools/eval_d4_equivariance_error.py --help
```
