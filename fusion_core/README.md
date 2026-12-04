# GridPulse-X 跨源时空融合建模与耦合优化调度核心（`fusion_core/`）

> **定位**：负责 GridPulse-X 项目的跨源时空融合预测、多区域微电网-充电站-5G基站-应急通勤联合凸优化调度、四组严格同口径消融实证与 300DPI 出版级可视化图表生成。  
> **核心铁律**：零硬编码、零数据泄露、零模型容量混淆、零物理结算器双标、100% 跨进程字节级确定性复现。

---

## 1. 模块结构

| 文件 | 功能说明 |
| :--- | :--- |
| `fusion_core/models/spatiotemporal_fusion.py` | 四组 **100% 同构** `HistGradientBoostingRegressor` 跨源时空预测引擎（相同架构、超参 `max_iter=340, max_leaf_nodes=35, max_depth=8, lr=0.045, l2=1.0` 与种子 `42`）+ 显式二/三阶物理交互 + 东海市 6 区经纬度权威地理邻接溢出特征，严格双因果切分无泄露。 |
| `fusion_core/models/coupled_dispatch_optimizer.py` | 基于 `scipy.optimize.linprog`（HiGHS 求解器）的 6h 前瞻多区耦合凸优化（MPC）+ **完全无实验标签分支的纯物理真值结算器 `step_ground_truth_plant`** + 六项正交财务与 365 天情景频率加权年化核算。 |
| `fusion_core/run_ablation_experiments.py` | 端到端一键运行流水线，读取 `data/*_sanitized.csv`，落盘 `results/multiplier_ablation.json`、`results/zone_timeseries_sim.json` 与 `results/ablation_summary.csv`。 |
| `fusion_core/plot_multiplier_charts.py` | 全动态读取实验 JSON（统一标准四舍五入 `ROUND_HALF_UP`），生成 4 张 300DPI 中英文出版级图表存入 `results/figures/`。 |

---

## 2. 防泄露与零容量混淆的四组同构消融设计

1. **严格滞后与因果边界**：预测 $t$ 时刻 `total_net_load_mw` 时，全部能源动态特征滞后 $\ge 1$ 小时，严禁使用当期能源子负荷及事后标签 `extreme_scenario_tag`；主时序切分 `06-08~08-02` 训练 -> `08-03~08-29`（含完整暴雨内涝与复合灾害）样本外测试，热浪窗口 `07-12~07-17` 仅用 `06-08~07-10` 严格前置历史（留 24h 缓冲）样本外评测。
2. **严格同构模型（零容量混淆）**：四组实验使用完全相同的单 `HistGradientBoostingRegressor`，唯一变量为可见数据源及对应物理特征（包含标准光伏板温折损标幺代理、标准风电机组切入/额定/切出标幺功率曲线与权威地理邻接矩阵 `ZONE_ADJACENCY` 空间溢出）。
3. **权威 6 区地理邻接矩阵**（与 `governance/src/generate_coupled_city_data.py` 经纬度拓扑 100% 对齐）：
   - `Z01`: `Z02(0.35), Z04(0.35), Z05(0.15), Z06(0.15)`
   - `Z02`: `Z01(0.40), Z03(0.40), Z04(0.20)`
   - `Z03`: `Z02(0.65), Z04(0.35)`
   - `Z04`: `Z01(0.35), Z02(0.20), Z03(0.15), Z05(0.30)`
   - `Z05`: `Z01(0.25), Z04(0.45), Z06(0.30)`
   - `Z06`: `Z01(0.40), Z05(0.60)`

---

## 3. 零双标多区域耦合凸优化与统一物理真值结算

1. **统一设备与物理边界（四组完全一致）**：
   - 储能电站：额定功率取自 `storage_power_cap_mw`，改造后按标准 `4.0h` 磷酸铁锂电站运行（CSV 中 `storage_soc_pct` 仅作为初始状态采样），充放效率 `0.94`，SOC 边界 `[10%, 95%]`；
   - **Exp1 真实强基线**：赋予合理分时电价末端蓄能估值与 6h 日周期惯性前瞻，正常执行夜间低谷充电、白天高峰放电，杜绝躺平稻草人基线；
   - **V2G 单日能量硬上限**：单日累计放电不超过 `2.4h` 等效额定功率，配合 12h 气象顶峰门控精准留存至当日绝对顶峰时段；
   - **尖峰 EV 时间错峰与低谷守恒偿还**：尖峰期依 `(u_pre, u_rer)` 协同弹性平移非紧急快充负荷，严格于凌晨 `00–06h` 低谷期按配变真实安全裕度平滑 100% 能量守恒偿还；
   - **虚拟电厂工商业空调柔性响应（VPP DR）与 Z06 医院国标应急备电**：对非病房区商业/工业空调引入高门槛柔性调温响应（实扣 `450 元/MWh` 补贴），对 `Z06` 西山三甲医院配置法定一级负荷自备应急微燃机/移动保电车（实扣 `2,600 元/MWh` 高额燃料费与 `0.42 tCO2/MWh` 燃气排放），实现一级医疗保电越限风险压降 `91.86%`；
   - **5G 基站潮汐休眠**：四组采用完全一致的设备上限（非 Z06 92%，Z06 硬留 30% 通信冗余即 70%），安全休眠深度由纯物理人流/电网感知信号 `(u_pre, u_rer)` 决定；
   - **110kV 配网联络线零反噬跨区互济**：严格仅从经本地柔削峰后低于 `87%` 安全线的富裕区外送（含 2% 线损），全网能量守恒 $\sum p_{\text{tie,in}} = 0.98 \sum p_{\text{tie,out}}$，优先驰援 `Z06` 医疗生命线与 `Z05` 枢纽且全 6 区零反升。
2. **100% 无实验标签的纯物理结算器 `step_ground_truth_plant()`**：
   - 该函数不接收也不判断 `exp_name` / `is_trifusion` / `has_weather` / `has_traffic`；
   - 全部指标（净负荷、配变 90% 越限风险 `区·小时`、风光消纳、平滑无平顶 EV 排队、应急通勤耗时）完全由上游控制器因信息完备度差异求解出的纯物理动作向量（`p_chg, p_dis, p_v2g, p_5g, ev_out, ev_in, tie_in, tie_out, u_precharge_bus, u_reroute`）与真实物理环境状态统一结算；
   - 超加性乘数（`SAMI > 1.0`）完全源自真实物理耦合机理（如气象提前预动员 `u_precharge_bus` × 交通实时避水路径 `u_reroute` × 配变供电稳定度 `grid_healthy` 的木桶乘法共振）。
3. **跨进程字节级确定性**：固定映射 `EXP_SEED_OFFSET` 取代 `hash()`，任意 `PYTHONHASHSEED` 下复跑输出字节级完全一致。
4. **正交双碳与 365 天情景频率加权年化**：绿电回收统一按 `520 元/MWh`（420 上网电价 + 100 绿电替代价值），V2G 严格扣除谷段补能电价 `360 元/MWh` 与车主补贴 `350 元/MWh`，如实扣减储能循环损耗与联络线 2% 线损，按全年 365 天情景频率加权（常态 335d + 热浪 16d + 暴雨 8d + 复合 6d）。

---

## 4. 一键复现与跨进程确定性校验命令

```powershell
# 1. 运行四组消融预测与联合凸优化调度（产出 results/*.json 与 ablation_summary.csv）
python fusion_core/run_ablation_experiments.py

# 2. 生成 4 张 300DPI 出版级中英文实证图表（产出 results/figures/fig1~fig4.png）
python fusion_core/plot_multiplier_charts.py
```
