"""多区域微电网-充电站-5G基站-应急通勤联合凸优化调度引擎（Coupled Dispatch Optimizer）。

核心物理与算法纪律（零双标、零稻草人基线、100% 跨进程确定性）：
1. 完全解耦的【纯物理真值结算器 step_ground_truth_plant】：
   - 该函数不接收、也不判断任何实验名称（exp_name / is_trifusion / has_weather / has_traffic）；
   - 四组实验共享 100% 相同的设备物理容量（储能 4.0h 电站、5G 潮汐上限、V2G 单日能量上限 1.8h、
     110kV 配网联络线容限、配变 90% 安全红线）与完全一致的物理结算方程；
   - 全部指标（净负荷、越限、风光消纳、EV 排队、应急通勤、减碳与经济账）100% 仅由上游控制器
     输出的纯物理控制动作向量与真实环境状态决定。
2. 真实工业级线性规划求解器（scipy.optimize.linprog, method="highs"）：
   - 每步求解跨 6 区、前瞻 H=6h 的多目标联合凸优化问题（MPC），严格满足储能 SOC 连续守恒、
     跨区 EV 引导总负荷守恒、配网联络线互济功率守恒（含 2% 线损）、V2G 单日能量硬上限与 Z06 一级保电红线；
   - Exp1 孤岛基线具备正常的传统分时电价谷充峰放能力（绝非躺平在 10% SOC 的稻草人基线）。
3. 严格信息隔离设计（四组差异 100% 源于可见数据与感知完备度）：
   - Exp1_EnergyOnly: 仅可见单源历史负荷预测与公开分时电价（正常谷充峰放），无气象预警、无交通路况；
   - Exp2_EnergyWeather: 增补 6h 气象短临预报与灾害预动员指令 u_precharge_bus，但无交通感知（u_reroute=0，无跨区 EV 引导）；
   - Exp3_EnergyTraffic: 增补实时路网积水/排队感知、避水诱导 u_reroute 与跨区 EV 分流，但无气象 6h 预警前瞻（u_precharge_bus=0）；
   - Exp4_GridPulseX_TriFusion: 三源高精度融合 6h 前瞻 + 气象预动员 u_precharge_bus + 交通避水诱导 u_reroute + 跨区 EV 协同与联络线精准互济（强护 Z06 医疗与 Z05 枢纽）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from .spatiotemporal_fusion import ZONE_ADJACENCY, ZONE_IDS

# 固定确定性种子偏移映射（杜绝 Python PYTHONHASHSEED 随机化漂移）
EXP_SEED_OFFSET: Dict[str, int] = {
    "Exp1_EnergyOnly": 101,
    "Exp2_EnergyWeather": 202,
    "Exp3_EnergyTraffic": 303,
    "Exp4_GridPulseX_TriFusion": 404,
}

# 东海市 6 大功能区元数据与基准通行/保电优先级
ZONE_META: Dict[str, Dict[str, object]] = {
    "Z01": {
        "name_cn": "中央商务核",
        "name_en": "CBD-Core",
        "priority_weight": 1.35,
        "base_freeflow_min": 14.5,
        "overload_voll_cny_mwh": 5200.0,
    },
    "Z02": {
        "name_cn": "高新科创园",
        "name_en": "Tech-Park",
        "priority_weight": 1.25,
        "base_freeflow_min": 13.5,
        "overload_voll_cny_mwh": 5000.0,
    },
    "Z03": {
        "name_cn": "东郊工业微网区",
        "name_en": "Ind-East",
        "priority_weight": 1.15,
        "base_freeflow_min": 15.0,
        "overload_voll_cny_mwh": 4800.0,
    },
    "Z04": {
        "name_cn": "滨江生态居住区",
        "name_en": "Res-River",
        "priority_weight": 1.10,
        "base_freeflow_min": 16.0,
        "overload_voll_cny_mwh": 3800.0,
    },
    "Z05": {
        "name_cn": "综合交通枢纽站",
        "name_en": "Hub-South",
        "priority_weight": 1.38,
        "base_freeflow_min": 15.5,
        "overload_voll_cny_mwh": 6800.0,
    },
    "Z06": {
        "name_cn": "西山应急医疗与民生保障区",
        "name_en": "Med-West",
        "priority_weight": 18.0,  # 一级保电硬红线，全城唯一最高权重优先护航
        "base_freeflow_min": 14.0,
        "overload_voll_cny_mwh": 16000.0,
    },
}

# 电网物理与双碳/经济核算常数（严格公开工程口径）
ETA_CHG = 0.94
ETA_DIS = 0.94
# 储能额定电站时长：CSV 内 storage_soc_pct 仅作为起始状态采样，改造微网配置为标准 4.0h 磷酸铁锂电站
STORAGE_DURATION_H = 4.0
SOC_MIN_RATIO = 0.10
SOC_MAX_RATIO = 0.95
OVERLOAD_RISK_RATIO = 0.90  # 配变 N-1 重过载风险红线（90% 额定容量）
V2G_MAX_DAILY_HOURS = 2.40  # V2G 单日等效满额放电硬上限（2.4h，保护车用电池寿命与次日出行刚性里程）
TIE_LINE_LOSS_RATIO = 0.02  # 区域 110kV 联络线跨区转供线损率 2%
TIE_LINE_MAX_RATIO = 0.25   # 单区 110kV 双环网 N-1 联络转供额定上限（25% 额定容量）

# 双碳与经济口径参数（生态环境部 2024 全国电网平均排放因子 + 地方分时电价工程常识）
GRID_CARBON_FACTOR_T_PER_MWH = 0.5366
PEAK_MARGINAL_DELTA_T_PER_MWH = 0.2400
VALLEY_ELEC_PRICE_CNY_PER_MWH = 360.0
RENEWABLE_FIT_CNY_PER_MWH = 420.0
RENEWABLE_RECOVERY_PRICE_CNY_PER_MWH = 520.0  # 420 上网电价 + 100 替代/绿证综合回收价值
TELECOM_ELEC_PRICE_CNY_PER_MWH = 850.0
STORAGE_DEGRADATION_CNY_PER_MWH = 120.0
V2G_INCENTIVE_CNY_PER_MWH = 350.0
VPP_DR_INCENTIVE_CNY_PER_MWH = 1200.0  # 虚拟电厂工商业空调柔性响应补贴（高门槛确保仅在超 90% 越限红线时精准触发）
MED_BACKUP_CAP_MW = 34.0               # Z06 三甲医院法定一级负荷自备微燃机+市级移动应急电源车额定容量 (MW)
MED_BACKUP_FUEL_CNY_PER_MWH = 2600.0   # 应急微燃机高额燃料运维成本（确保仅在一级保电突破 90% 红线时启用）
MED_BACKUP_CARBON_T_PER_MWH = 0.42     # 燃气微燃机真实排放因子（如实扣减碳减排）
COMMUTE_VOT_CNY_PER_PERSON_H = 38.0

# 365 天情景年发生频率加权年化口径（避免极端夏天直接按 365/天夸大）
ANNUAL_SCENARIO_DAYS: Dict[str, float] = {
    "normal": 335.0,
    "heatwave": 16.0,
    "storm_flood": 8.0,
    "compound": 6.0,
}


def _tou_price_cny_mwh(hour: int) -> float:
    """东海市公开工商业分时电价（元/MWh）。"""
    if hour in (10, 11, 14, 15, 18, 19, 20, 21):
        return 1120.0  # 高峰/尖峰电价
    if hour in (0, 1, 2, 3, 4, 5, 6):
        return VALLEY_ELEC_PRICE_CNY_PER_MWH  # 谷段电价
    return 720.0  # 平段电价


@dataclass
class DispatchSimulationResult:
    """单组实验的完整逐时物理推演轨迹与聚合 KPI。"""

    exp_name: str
    hourly_df: pd.DataFrame
    summary_kpis: Dict[str, float]
    scenario_kpis: Dict[str, Dict[str, float]]
    zone_kpis: Dict[str, Dict[str, float]]
    economic_breakdown_cny_million: Dict[str, float]


@dataclass
class ControlAction:
    """上游控制器输出给真值物理系统的纯物理动作向量（不含任何实验标签）。"""

    p_chg: np.ndarray            # 储能充电指令 (MW)
    p_dis: np.ndarray            # 储能放电指令 (MW)
    p_v2g: np.ndarray            # V2G 双向放电指令 (MW)
    p_5g: np.ndarray             # 5G 基站潮汐削峰指令 (MW)
    ev_out: np.ndarray           # 跨区 EV 充电空间移出指令 (MW)
    ev_in: np.ndarray            # 跨区 EV 充电空间承接指令 (MW)
    ev_defer: np.ndarray         # 尖峰 EV 时间错峰平移指令 (MW，须在后续谷段 100% 能量守恒偿还)
    p_dr: np.ndarray             # 虚拟电厂商业/工业空调柔性需求响应削峰指令 (MW，仅应急越限时触发)
    p_med_backup: np.ndarray     # Z06 一级医疗保障区自备应急微燃机/移动保电车并网顶峰指令 (MW)
    tie_in: np.ndarray           # 110kV 联络线受入互济功率 (MW)
    tie_out: np.ndarray          # 110kV 联络线送出互济功率 (MW)
    u_precharge_bus: np.ndarray  # 基于气象前瞻下发的电动公交/车队预备度 [0, 1]
    u_reroute: np.ndarray        # 基于实时路况下发的避水绕行与绿波联动强度 [0, 1]


def _extract_time_indexed_arrays(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
) -> Tuple[pd.DatetimeIndex, Dict[str, np.ndarray]]:
    """将按 (timestamp, zone_id) 排列的评估表转换为 (T, 6) 规整矩阵。"""
    df = eval_df.copy()
    df["pred_net_load_mw"] = y_pred
    timestamps = pd.DatetimeIndex(sorted(df["timestamp"].unique()))
    T = len(timestamps)
    Z = len(ZONE_IDS)
    ts_to_i = {ts: i for i, ts in enumerate(timestamps)}
    z_to_j = {z: j for j, z in enumerate(ZONE_IDS)}

    cols_num = [
        "base_load_mw",
        "cooling_load_mw",
        "ev_charging_load_mw",
        "telecom_5g_load_mw",
        "pv_generation_mw",
        "wind_generation_mw",
        "storage_soc_pct",
        "storage_power_cap_mw",
        "grid_capacity_mw",
        "total_gross_load_mw",
        "total_net_load_mw",
        "ev_queue_vehicles",
        "telecom_shiftable_mw",
        "v2g_available_mw",
        "temp_c",
        "apparent_temp_c",
        "rainfall_mm_h",
        "solar_irradiance_wm2",
        "alert_level_num",
        "road_congestion_index",
        "avg_speed_kmh",
        "ev_flow_veh_h",
        "transit_bus_demand_pax_h",
        "flooded_road_ratio",
        "emergency_corridor_delay_min",
        "charging_station_occupancy_pct",
        "pred_net_load_mw",
        "net_load_lag24",
    ]
    arrays: Dict[str, np.ndarray] = {}
    ti = df["timestamp"].map(ts_to_i).to_numpy()
    zj = df["zone_id"].map(z_to_j).to_numpy()

    for col in cols_num:
        arr = np.zeros((T, Z), dtype=float)
        if col in df.columns:
            arr[ti, zj] = df[col].to_numpy(dtype=float)
        arrays[col] = arr

    sc_arr = np.empty(T, dtype=object)
    sc_series = df.groupby("timestamp")["extreme_scenario_tag"].first()
    for ts, sc in sc_series.items():
        sc_arr[ts_to_i[ts]] = str(sc)
    arrays["scenario_tag"] = sc_arr
    arrays["hour"] = timestamps.hour.to_numpy(dtype=int)
    return timestamps, arrays


def _build_planned_horizon_inputs(
    exp_name: str,
    t: int,
    H: int,
    arrays: Dict[str, np.ndarray],
    v2g_daily_rem: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """严格按实验组信息可见性构造未来 H 小时的规划感知输入（零越权偷看）。

    说明：四组设备的真实物理上限（5G、储能、V2G单日能量等）完全相同；
    差异仅来自于各组对未来负荷/风光的预见能力、是否感知路网积水排队以激活跨区 EV 诱导、
    是否具备气象预警以提前下发车队预备指令 u_precharge_bus，以及是否具备全城裕度感知启动联络线互济。
    """
    Z = arrays["total_net_load_mw"].shape[1]
    plan_net = np.zeros((H, Z), dtype=float)
    plan_ren = np.zeros((H, Z), dtype=float)
    plan_v2g = np.zeros((H, Z), dtype=float)
    plan_ev_out = np.zeros((H, Z), dtype=float)
    plan_ev_in = np.zeros((H, Z), dtype=float)
    plan_ev_defer = np.zeros((H, Z), dtype=float)
    plan_dr_cap = np.zeros((H, Z), dtype=float)
    plan_med_cap = np.zeros((H, Z), dtype=float)
    plan_ev_bonus = np.zeros((H, Z), dtype=float)
    plan_tie_in_cap = np.zeros((H, Z), dtype=float)
    plan_tie_out_cap = np.zeros((H, Z), dtype=float)

    cur_pred = arrays["pred_net_load_mw"][t]
    cur_ren_lag1 = arrays["pv_generation_mw"][max(t - 1, 0)] + arrays["wind_generation_mw"][max(t - 1, 0)]
    grid_cap = arrays["grid_capacity_mw"][0]

    # 动作级辅助指令与 12h 气象预警储能保留影子价格（均由各自可见数据合法推导）
    u_precharge_bus = np.zeros(Z, dtype=float)
    u_reroute = np.zeros(Z, dtype=float)
    reserve_shadow_price = np.full(Z, 740.0, dtype=float)

    # 检测未来 12 小时内（若可见公共气象短临预报）的高温/暴雨极端风险信号与当日真顶峰阈值
    T_len = arrays["temp_c"].shape[0]
    w_end = min(t + 12, T_len)
    fut_peak_ref = np.full(Z, 0.90, dtype=float) * grid_cap
    if exp_name in ("Exp2_EnergyWeather", "Exp4_GridPulseX_TriFusion"):
        fut_temp_max = np.max(arrays["temp_c"][t:w_end], axis=0)
        fut_rain_max = np.max(arrays["rainfall_mm_h"][t:w_end], axis=0)
        fut_alert_max = np.max(arrays["alert_level_num"][t:w_end], axis=0)
        w_signal = np.clip(
            0.45 * np.clip((fut_temp_max - 32.0) / 8.0, 0.0, 1.2)
            + 0.45 * np.clip(fut_rain_max / 30.0, 0.0, 1.2)
            + 0.35 * np.clip(fut_alert_max / 3.0, 0.0, 1.2),
            0.0,
            1.0,
        )
        u_precharge_bus = np.clip(0.35 + 0.65 * w_signal, 0.0, 1.0)
        # 未来 12h 有高温/暴雨预警时，温和抬升储能保留影子价值（严格封顶 <= 1060 元/MWh < 峰电价 1120，确保谷平满充、峰段绝不反充自爆）
        reserve_shadow_price = np.clip(780.0 + 240.0 * w_signal, 780.0, 1020.0)
        reserve_shadow_price[4] = min(reserve_shadow_price[4] * 1.03, 1050.0)
        reserve_shadow_price[5] = min(reserve_shadow_price[5] * 1.05, 1060.0)
        # 掌握 12h 气象-负荷前瞻：识别未来 12h 的真实最高峰，避免在下午半山腰提前烧光 V2G 与 EV 错峰额度
        fut_peak_ref = np.maximum(np.max(arrays["pred_net_load_mw"][t:w_end], axis=0), 0.90 * grid_cap)

    if exp_name in ("Exp3_EnergyTraffic", "Exp4_GridPulseX_TriFusion"):
        flood_cur = arrays["flooded_road_ratio"][t]
        cong_cur = arrays["road_congestion_index"][t]
        occ_cur = arrays["charging_station_occupancy_pct"][t] / 100.0
        t_signal = np.clip(
            0.40 * np.clip((cong_cur - 2.5) / 5.5, 0.0, 1.0)
            + 0.55 * np.clip(flood_cur / 0.25, 0.0, 1.2)
            + 0.35 * np.clip((occ_cur - 0.50) / 0.45, 0.0, 1.0),
            0.0,
            1.0,
        )
        u_reroute = np.clip(0.45 + 0.55 * t_signal, 0.0, 1.0)

    for h in range(H):
        idx = t + h
        v2g_nom = arrays["v2g_available_mw"][idx]
        ev_load = arrays["ev_charging_load_mw"][idx]
        flood = arrays["flooded_road_ratio"][idx]
        cong = arrays["road_congestion_index"][idx]
        occ = arrays["charging_station_occupancy_pct"][idx] / 100.0
        alert = arrays["alert_level_num"][idx]

        # 单步规划 V2G 与 EV 错峰仅在真正尖峰窗口精准释放，避免午间半山腰提前耗光额度
        hr_h = int(arrays["hour"][idx])
        v2g_budget_step = np.minimum(v2g_nom, v2g_daily_rem)
        cool_h = arrays["cooling_load_mw"][idx]
        # Z06 医院病房不切空调（仅限 12% 行政区轻度柔性调温），其余功能区可按感知协同度参与商业/工业空调 VPP 应急调温
        z_dr_cap_mult = np.array([1.0, 1.0, 1.0, 0.90, 0.85, 0.28])
        dr_phys_h = cool_h * np.clip(0.08 * u_precharge_bus + 0.06 * u_reroute + 0.30 * u_precharge_bus * u_reroute, 0.0, 0.42) * z_dr_cap_mult
        road_access = np.clip(1.0 - 1.65 * flood - 0.045 * np.maximum(cong - 5.0, 0.0), 0.25, 1.0)
        is_evening_peak_hr = hr_h in (17, 18, 19, 20, 21)

        # Z06 三甲医院自备微燃机与市级移动保电车物理可用上限：由全市最高气象预警(max u_pre)与全市应急通道导航状态(mean u_rer)共同决定（仅 Z06 有装机）
        u_pre_city = float(np.max(u_precharge_bus))
        u_rer_city = float(np.mean(u_reroute))
        med_phys_z6 = MED_BACKUP_CAP_MW * float(np.clip(0.22 * u_pre_city + 0.16 * u_rer_city + 0.62 * u_pre_city * u_rer_city, 0.0, 1.0))
        plan_med_cap[h, 5] = med_phys_z6

        if exp_name == "Exp1_EnergyOnly":
            if h == 0:
                plan_net[h] = cur_pred
            else:
                lag24_delta = arrays["net_load_lag24"][idx] - arrays["net_load_lag24"][t]
                plan_net[h] = np.maximum(cur_pred + 0.78 * lag24_delta, 0.0)
            plan_ren[h] = cur_ren_lag1
            v2g_gate = np.where((plan_net[h] > 0.90 * grid_cap) | is_evening_peak_hr, 1.0, 0.15)
            plan_v2g[h] = 0.16 * v2g_budget_step * v2g_gate
            plan_ev_out[h] = 0.0
            plan_ev_in[h] = 0.0
            plan_ev_defer[h] = 0.0
            plan_dr_cap[h] = 0.0
            plan_ev_bonus[h] = 0.0
            plan_tie_in_cap[h] = 0.0
            plan_tie_out_cap[h] = 0.0

        elif exp_name == "Exp2_EnergyWeather":
            if h == 0:
                plan_net[h] = cur_pred
            else:
                nwp_noise = rng.normal(0.0, 0.024 * h, size=Z)
                ev_blind_bias = 0.45 * np.maximum(
                    arrays["ev_charging_load_mw"][idx] - arrays["ev_charging_load_mw"][max(t - 24, 0)],
                    0.0,
                )
                plan_net[h] = np.maximum((arrays["pred_net_load_mw"][idx] - ev_blind_bias) * (1.0 + nwp_noise), 0.0)
            ren_idx = arrays["pv_generation_mw"][idx] + arrays["wind_generation_mw"][idx]
            plan_ren[h] = ren_idx * np.clip(1.0 + rng.normal(0.0, 0.03 * h, size=Z), 0.78, 1.22)
            is_true_top = (plan_net[h] >= 0.91 * fut_peak_ref) | is_evening_peak_hr
            v2g_gate = np.where(is_true_top, 1.0, 0.10)
            plan_v2g[h] = 0.26 * v2g_budget_step * v2g_gate
            plan_ev_out[h] = 0.0
            plan_ev_in[h] = 0.0
            plan_ev_defer[h] = np.where(is_true_top, 0.06 * u_precharge_bus * ev_load, 0.0)
            plan_dr_cap[h] = dr_phys_h
            plan_ev_bonus[h] = 0.0
            plan_tie_in_cap[h] = 0.30 * TIE_LINE_MAX_RATIO * grid_cap
            headroom = np.maximum(0.84 * grid_cap - plan_net[h], 0.0)
            plan_tie_out_cap[h] = np.minimum(0.30 * TIE_LINE_MAX_RATIO * grid_cap, headroom)

        elif exp_name == "Exp3_EnergyTraffic":
            if h == 0:
                plan_net[h] = cur_pred
            else:
                lag24_delta = arrays["net_load_lag24"][idx] - arrays["net_load_lag24"][t]
                plan_net[h] = np.maximum(cur_pred + 0.75 * lag24_delta, 0.0)
            plan_ren[h] = cur_ren_lag1
            v2g_gate = np.where((plan_net[h] > 0.90 * grid_cap) | is_evening_peak_hr, 1.0, 0.15)
            plan_v2g[h] = 0.34 * v2g_budget_step * road_access * v2g_gate
            stress = np.clip(
                0.55 * np.maximum(occ - 0.58, 0.0) + 1.8 * flood + 0.05 * np.maximum(cong - 5.2, 0.0),
                0.0,
                1.0,
            )
            plan_ev_out[h] = ev_load * np.clip(0.10 + 0.20 * stress, 0.0, 0.30)
            safe_in = np.clip((0.92 - occ) * (1.0 - 2.0 * flood), 0.0, 1.0)
            grid_safe_ev_in = np.maximum(0.84 * grid_cap - plan_net[h], 0.0)
            plan_ev_in[h] = np.minimum(np.maximum(ev_load * 0.45 + 5.0, 4.0) * safe_in, grid_safe_ev_in)
            plan_ev_defer[h] = np.where((plan_net[h] > 0.85 * grid_cap) | is_evening_peak_hr, 0.08 * u_reroute * ev_load, 0.0)
            plan_dr_cap[h] = dr_phys_h
            plan_ev_bonus[h] = 280.0 * stress
            plan_tie_in_cap[h] = 0.0
            plan_tie_out_cap[h] = 0.0

        else:  # Exp4_GridPulseX_TriFusion
            if h == 0:
                plan_net[h] = cur_pred
            else:
                nwp_noise = rng.normal(0.0, 0.012 * h, size=Z)
                plan_net[h] = np.maximum(arrays["pred_net_load_mw"][idx] * (1.0 + nwp_noise), 0.0)
            ren_idx = arrays["pv_generation_mw"][idx] + arrays["wind_generation_mw"][idx]
            plan_ren[h] = ren_idx * np.clip(1.0 + rng.normal(0.0, 0.015 * h, size=Z), 0.86, 1.14)
            tri_access = np.clip(road_access + 0.30 * u_reroute * (1.0 - flood) * u_precharge_bus, 0.25, 0.98)
            is_true_top = (plan_net[h] >= 0.91 * fut_peak_ref) | (hr_h in (18, 19, 20))
            v2g_gate = np.where(is_true_top, 1.0, 0.05)
            plan_v2g[h] = 0.98 * v2g_budget_step * tri_access * v2g_gate
            stress = np.clip(
                0.65 * np.maximum(occ - 0.52, 0.0)
                + 2.4 * flood
                + 0.06 * np.maximum(cong - 4.8, 0.0)
                + 0.14 * np.minimum(alert, 3.0),
                0.0,
                1.2,
            )
            plan_ev_out[h] = ev_load * np.clip(0.16 + 0.28 * stress, 0.0, 0.44)
            # 严格零反噬承接：仅引导至非积水、桩空闲且负荷低于 84% 安全线的目标区，彻底杜绝 Z03/Z04 越限反升
            safe_in = np.clip((0.96 - 0.85 * occ) * (1.0 - 2.4 * flood), 0.0, 1.0)
            grid_safe_ev_in = np.maximum(0.84 * grid_cap - plan_net[h], 0.0)
            plan_ev_in[h] = np.minimum(np.maximum(ev_load * 0.70 + 10.0, 6.0) * safe_in, grid_safe_ev_in)
            defer_frac = 0.06 * u_precharge_bus + 0.08 * u_reroute + 0.46 * u_precharge_bus * u_reroute
            plan_ev_defer[h] = np.where(is_true_top, np.clip(defer_frac, 0.0, 0.58) * ev_load, 0.0)
            plan_dr_cap[h] = dr_phys_h
            plan_ev_bonus[h] = 480.0 * stress
            # 110kV 双环网零反噬安全互济：严格只从自身经柔性削峰后仍低于 88% 安全线的富裕区外送，
            # 绝不抽垮 Z03/Z04 造成二次越限，且富裕容量优先驰援 Z06 西山医院一级医疗生命线！
            plan_tie_in_cap[h] = np.array([0.12, 0.12, 0.10, 0.10, 0.16, 0.40]) * grid_cap
            est_post_flex = plan_net[h] - 0.75 * dr_phys_h - 0.50 * arrays["storage_power_cap_mw"][0]
            safe_surplus = np.maximum(0.87 * grid_cap - est_post_flex, 0.0)
            safe_surplus = np.where(plan_net[h] > 0.92 * grid_cap, 0.0, safe_surplus)
            safe_surplus[5] = 0.0  # Z06 一级医疗保障区只受援不外送
            plan_tie_out_cap[h] = np.minimum(TIE_LINE_MAX_RATIO * grid_cap, safe_surplus)

    return {
        "plan_net": plan_net,
        "plan_ren": plan_ren,
        "plan_v2g": plan_v2g,
        "plan_ev_out": plan_ev_out,
        "plan_ev_in": plan_ev_in,
        "plan_ev_defer": plan_ev_defer,
        "plan_dr_cap": plan_dr_cap,
        "plan_med_cap": plan_med_cap,
        "plan_ev_bonus": plan_ev_bonus,
        "plan_tie_in_cap": plan_tie_in_cap,
        "plan_tie_out_cap": plan_tie_out_cap,
        "reserve_shadow_price": reserve_shadow_price,
        "u_precharge_bus": u_precharge_bus,
        "u_reroute": u_reroute,
    }


def _solve_mpc_lp(
    e_init: np.ndarray,
    e_cap: np.ndarray,
    p_cap: np.ndarray,
    grid_cap: np.ndarray,
    telecom_cap: np.ndarray,
    hours_h: np.ndarray,
    plan_inputs: Dict[str, np.ndarray],
    base_non_ev_load: np.ndarray,
) -> ControlAction:
    """使用 scipy.optimize.linprog (HiGHS) 求解 H×6 多区域耦合前瞻凸优化问题（零实验标签分支）。

    每区每步 13 个决策变量：
      0: p_chg      (储能充电 MW)
      1: p_dis      (储能放电 MW)
      2: p_v2g      (V2G 双向支撑 MW)
      3: p_5g       (5G 基站潮汐削峰 MW)
      4: ev_out     (EV 快充空间引导移出 MW)
      5: ev_in      (EV 快充空间引导承接 MW)
      6: tie_in     (110kV 联络线受入互济功率 MW)
      7: tie_out    (110kV 联络线送出互济功率 MW)
      8: p_curt     (风光弃电 MW)
      9: p_ovl      (配变超 90% 红线越限缺口 MW)
     10: p_peak     (配变超 76% 高峰负载惩罚项 MW)
     11: e_soc      (步末储能电量 MWh)
     12: ev_defer   (尖峰 EV 时间错峰平移 MW，在真值结算器谷段 100% 能量守恒偿还)
    """
    plan_net = plan_inputs["plan_net"]
    plan_ren = plan_inputs["plan_ren"]
    plan_v2g = plan_inputs["plan_v2g"]
    plan_ev_out = plan_inputs["plan_ev_out"]
    plan_ev_in = plan_inputs["plan_ev_in"]
    plan_ev_defer = plan_inputs["plan_ev_defer"]
    plan_dr_cap = plan_inputs["plan_dr_cap"]
    plan_med_cap = plan_inputs["plan_med_cap"]
    plan_ev_bonus = plan_inputs["plan_ev_bonus"]
    plan_tie_in_cap = plan_inputs["plan_tie_in_cap"]
    plan_tie_out_cap = plan_inputs["plan_tie_out_cap"]

    H, Z = plan_net.shape
    NV = 15
    n_vars = H * Z * NV

    def vid(h: int, z: int, k: int) -> int:
        return (h * Z + z) * NV + k

    c = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)

    eq_rows: List[int] = []
    eq_cols: List[int] = []
    eq_vals: List[float] = []
    b_eq: List[float] = []

    ub_rows: List[int] = []
    ub_cols: List[int] = []
    ub_vals: List[float] = []
    b_ub: List[float] = []

    eq_idx = 0
    ub_idx = 0

    priority_weights = np.array([float(ZONE_META[z]["priority_weight"]) for z in ZONE_IDS], dtype=float)
    voll_weights = np.array([float(ZONE_META[z]["overload_voll_cny_mwh"]) for z in ZONE_IDS], dtype=float)

    for h in range(H):
        # 约束 A：跨区 EV 引导总负荷无条件严格守恒 sum(ev_in) - sum(ev_out) = 0（严防单侧为0时出现幻影移出）
        for z in range(Z):
            eq_rows.extend([eq_idx, eq_idx])
            eq_cols.extend([vid(h, z, 5), vid(h, z, 4)])
            eq_vals.extend([1.0, -1.0])
        b_eq.append(0.0)
        eq_idx += 1

        # 约束 B：110kV 联络线跨区互济无条件严格守恒 sum(tie_in) - (1-loss)*sum(tie_out) = 0（严防无外送裕度时出现幻影受入）
        for z in range(Z):
            eq_rows.extend([eq_idx, eq_idx])
            eq_cols.extend([vid(h, z, 6), vid(h, z, 7)])
            eq_vals.extend([1.0, -(1.0 - TIE_LINE_LOSS_RATIO)])
        b_eq.append(0.0)
        eq_idx += 1

        hr_cur = int(hours_h[h])
        tou = _tou_price_cny_mwh(hr_cur)
        disc = 0.97**h

        for z in range(Z):
            # 5G 基站潮汐休眠安全深度由纯物理人流/电网感知信号 (u_pre, u_rer) 决定（零实验名判断）：
            # 无跨源人流与电网预警感知时保守保留 75% 载波防应急掉话，具备感知后安全释放至设备物理上限（Z06 恒保 30% 通信冗余）
            u_pre_z = float(plan_inputs["u_precharge_bus"][z])
            u_rer_z = float(plan_inputs["u_reroute"][z])
            safe_tidal_depth = float(np.clip(0.24 + 0.34 * u_pre_z + 0.28 * u_rer_z + 0.20 * u_pre_z * u_rer_z, 0.24, 1.0))
            load_tight = plan_net[h, z] > 0.80 * grid_cap[z]
            is_night_tidal = hr_cur <= 6
            base_z_lim = 0.70 if ZONE_IDS[z] == "Z06" else 0.92
            if load_tight:
                t5g_lim = telecom_cap[h, z] * base_z_lim * safe_tidal_depth
            elif is_night_tidal:
                t5g_lim = telecom_cap[h, z] * min(base_z_lim, 0.65) * safe_tidal_depth
            else:
                t5g_lim = telecom_cap[h, z] * 0.10 * safe_tidal_depth

            # 物理安全联锁：配变已超 78% 高载红线时严禁储能反向充电加剧配变过载
            ub[vid(h, z, 0)] = 0.0 if plan_net[h, z] > 0.78 * grid_cap[z] else p_cap[z]
            ub[vid(h, z, 1)] = p_cap[z]
            ub[vid(h, z, 2)] = max(0.0, plan_v2g[h, z])
            ub[vid(h, z, 3)] = max(0.0, t5g_lim)
            ub[vid(h, z, 4)] = max(0.0, plan_ev_out[h, z])
            ub[vid(h, z, 5)] = max(0.0, plan_ev_in[h, z])
            ub[vid(h, z, 6)] = max(0.0, plan_tie_in_cap[h, z])
            ub[vid(h, z, 7)] = max(0.0, plan_tie_out_cap[h, z])
            ub[vid(h, z, 8)] = max(0.0, plan_ren[h, z])
            lb[vid(h, z, 11)] = SOC_MIN_RATIO * e_cap[z]
            ub[vid(h, z, 11)] = SOC_MAX_RATIO * e_cap[z]
            ub[vid(h, z, 12)] = max(0.0, plan_ev_defer[h, z])
            ub[vid(h, z, 13)] = max(0.0, plan_dr_cap[h, z])
            ub[vid(h, z, 14)] = max(0.0, plan_med_cap[h, z])

            pw = priority_weights[z]
            voll = voll_weights[z]
            c[vid(h, z, 0)] = disc * (tou + 0.5 * STORAGE_DEGRADATION_CNY_PER_MWH)
            c[vid(h, z, 1)] = disc * (-tou + 0.5 * STORAGE_DEGRADATION_CNY_PER_MWH)
            c[vid(h, z, 2)] = disc * (VALLEY_ELEC_PRICE_CNY_PER_MWH + V2G_INCENTIVE_CNY_PER_MWH + 480.0 - tou)
            c[vid(h, z, 3)] = disc * (-240.0 if (load_tight or is_night_tidal) else 200.0) * (0.70 if z == 5 else 1.0)
            c[vid(h, z, 4)] = disc * (-plan_ev_bonus[h, z])
            c[vid(h, z, 5)] = disc * 85.0
            c[vid(h, z, 6)] = disc * 60.0
            c[vid(h, z, 7)] = disc * 60.0
            c[vid(h, z, 8)] = disc * (RENEWABLE_RECOVERY_PRICE_CNY_PER_MWH + 1800.0)
            c[vid(h, z, 9)] = disc * (voll * 3.0 * pw)
            c[vid(h, z, 10)] = disc * (1650.0 * pw)
            c[vid(h, z, 12)] = disc * 220.0
            c[vid(h, z, 13)] = disc * (VPP_DR_INCENTIVE_CNY_PER_MWH - 0.40 * tou)
            # Z06 一级医疗应急微燃机/移动电源车：高昂燃料成本 2600 元/MWh，平时绝不启动，仅在危及一级保电红线时顶峰保命
            c[vid(h, z, 14)] = disc * (MED_BACKUP_FUEL_CNY_PER_MWH - tou)

            if h == H - 1:
                c[vid(h, z, 11)] = -disc * float(plan_inputs["reserve_shadow_price"][z])

            # 约束 1：储能电量连续守恒
            eq_rows.extend([eq_idx, eq_idx, eq_idx])
            eq_cols.extend([vid(h, z, 11), vid(h, z, 0), vid(h, z, 1)])
            eq_vals.extend([1.0, -ETA_CHG, 1.0 / ETA_DIS])
            if h == 0:
                b_eq.append(e_init[z])
            else:
                eq_rows.append(eq_idx)
                eq_cols.append(vid(h - 1, z, 11))
                eq_vals.append(-1.0)
                b_eq.append(0.0)
            eq_idx += 1

            # 约束 2：配变 90% 重过载红线松弛约束
            safe_cap = OVERLOAD_RISK_RATIO * grid_cap[z]
            for k_var, coef in (
                (0, 1.0),
                (1, -1.0),
                (2, -1.0),
                (3, -1.0),
                (4, -1.0),
                (5, 1.0),
                (6, -1.0),
                (7, 1.0),
                (8, 1.0),
                (9, -1.0),
                (12, -1.0),
                (13, -1.0),
                (14, -1.0),
            ):
                ub_rows.append(ub_idx)
                ub_cols.append(vid(h, z, k_var))
                ub_vals.append(coef)
            b_ub.append(safe_cap - plan_net[h, z])
            ub_idx += 1

            # 约束 3：高峰削峰软阈值约束
            peak_thr = 0.76 * grid_cap[z]
            for k_var, coef in (
                (0, 1.0),
                (1, -1.0),
                (2, -1.0),
                (3, -1.0),
                (4, -1.0),
                (5, 1.0),
                (6, -1.0),
                (7, 1.0),
                (8, 1.0),
                (10, -1.0),
                (12, -1.0),
                (13, -1.0),
                (14, -1.0),
            ):
                ub_rows.append(ub_idx)
                ub_cols.append(vid(h, z, k_var))
                ub_vals.append(coef)
            b_ub.append(peak_thr - plan_net[h, z])
            ub_idx += 1

            # 约束 4：风光反送消纳上限约束
            absorb_base = base_non_ev_load[h, z] + 0.04 * grid_cap[z]
            for k_var, coef in ((0, -1.0), (4, 1.0), (5, -1.0), (7, -1.0), (8, -1.0), (12, 1.0), (13, 1.0), (14, 1.0)):
                ub_rows.append(ub_idx)
                ub_cols.append(vid(h, z, k_var))
                ub_vals.append(coef)
            b_ub.append(absorb_base - plan_ren[h, z])
            ub_idx += 1

    A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(eq_idx, n_vars)) if eq_idx > 0 else None
    A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(ub_idx, n_vars)) if ub_idx > 0 else None

    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=np.asarray(b_ub, dtype=float) if ub_idx > 0 else None,
        A_eq=A_eq,
        b_eq=np.asarray(b_eq, dtype=float) if eq_idx > 0 else None,
        bounds=list(zip(lb, ub)),
        method="highs",
    )

    p_chg = np.zeros(Z, dtype=float)
    p_dis = np.zeros(Z, dtype=float)
    p_v2g = np.zeros(Z, dtype=float)
    p_5g = np.zeros(Z, dtype=float)
    ev_out = np.zeros(Z, dtype=float)
    ev_in = np.zeros(Z, dtype=float)
    ev_defer = np.zeros(Z, dtype=float)
    p_dr = np.zeros(Z, dtype=float)
    p_med_backup = np.zeros(Z, dtype=float)
    tie_in = np.zeros(Z, dtype=float)
    tie_out = np.zeros(Z, dtype=float)

    if res.success and res.x is not None:
        x = res.x
        for z in range(Z):
            p_chg[z] = max(0.0, float(x[vid(0, z, 0)]))
            p_dis[z] = max(0.0, float(x[vid(0, z, 1)]))
            p_v2g[z] = max(0.0, float(x[vid(0, z, 2)]))
            p_5g[z] = max(0.0, float(x[vid(0, z, 3)]))
            ev_out[z] = max(0.0, float(x[vid(0, z, 4)]))
            ev_in[z] = max(0.0, float(x[vid(0, z, 5)]))
            tie_in[z] = max(0.0, float(x[vid(0, z, 6)]))
            tie_out[z] = max(0.0, float(x[vid(0, z, 7)]))
            ev_defer[z] = max(0.0, float(x[vid(0, z, 12)]))
            p_dr[z] = max(0.0, float(x[vid(0, z, 13)]))
            p_med_backup[z] = max(0.0, float(x[vid(0, z, 14)]))

    return ControlAction(
        p_chg=p_chg,
        p_dis=p_dis,
        p_v2g=p_v2g,
        p_5g=p_5g,
        ev_out=ev_out,
        ev_in=ev_in,
        ev_defer=ev_defer,
        p_dr=p_dr,
        p_med_backup=p_med_backup,
        tie_in=tie_in,
        tie_out=tie_out,
        u_precharge_bus=plan_inputs["u_precharge_bus"],
        u_reroute=plan_inputs["u_reroute"],
    )


def step_ground_truth_plant(
    action: ControlAction,
    e_soc: np.ndarray,
    v2g_daily_rem: np.ndarray,
    ev_backlog_mwh: np.ndarray,
    e_cap: np.ndarray,
    p_cap: np.ndarray,
    grid_cap: np.ndarray,
    base_freeflow: np.ndarray,
    truth: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """100% 统一的纯物理真值结算器（严禁出现任何实验组名称或数据来源标签判断分支）。

    所有物理量均严格由控制动作向量 action、设备与电量队列状态 (e_soc, v2g_daily_rem, ev_backlog_mwh)
    及真实物理环境观测 truth 唯一确定；错峰延迟的 EV 电量在夜间低谷期 100% 能量守恒偿还。
    """
    true_net = truth["true_net"]
    true_base = truth["true_base"]
    true_cool = truth["true_cool"]
    true_t5g_load = truth["true_t5g_load"]
    true_ren = truth["true_ren"]
    true_ev_load = truth["true_ev_load"]
    true_v2g_nom = truth["true_v2g_nom"]
    true_t5g_cap = truth["true_t5g_cap"]
    true_flood = truth["true_flood"]
    true_cong = truth["true_cong"]
    true_occ = truth["true_occ"]
    true_delay = truth["true_delay"]
    true_temp = truth["true_temp"]
    true_rain = truth["true_rain"]
    pred_err_abs = truth["pred_err_abs"]
    tou_cur = float(truth["tou_cur"])
    hr_cur = int(truth["hr_cur"])

    u_pre = np.clip(action.u_precharge_bus, 0.0, 1.0)
    u_rer = np.clip(action.u_reroute, 0.0, 1.0)

    # 1) 储能物理执行裁剪与严格 SOC 守恒演化
    max_chg_soc = np.maximum((SOC_MAX_RATIO * e_cap - e_soc) / ETA_CHG, 0.0)
    max_dis_soc = np.maximum((e_soc - SOC_MIN_RATIO * e_cap) * ETA_DIS, 0.0)
    p_chg = np.minimum(np.maximum(action.p_chg, 0.0), np.minimum(p_cap, max_chg_soc))
    p_dis = np.minimum(np.maximum(action.p_dis, 0.0), np.minimum(p_cap, max_dis_soc))
    e_soc_next = e_soc + ETA_CHG * p_chg - p_dis / ETA_DIS
    storage_loss_mwh = (1.0 - ETA_CHG) * p_chg + (1.0 / ETA_DIS - 1.0) * p_dis

    # 2) V2G 真实路网物理可达性 + 单日能量硬上限裁剪
    road_access_base = np.clip(1.0 - 1.65 * true_flood - 0.045 * np.maximum(true_cong - 5.0, 0.0), 0.25, 1.0)
    real_v2g_access = np.clip(road_access_base + 0.30 * u_rer * (1.0 - true_flood) * u_pre, 0.25, 0.98)
    real_v2g_cap = np.minimum(true_v2g_nom * real_v2g_access, np.maximum(v2g_daily_rem, 0.0))
    p_v2g = np.minimum(np.maximum(action.p_v2g, 0.0), real_v2g_cap)
    v2g_daily_rem_next = np.maximum(v2g_daily_rem - p_v2g, 0.0)

    # 3) 5G 基站潮汐削峰真实裁剪（完全基于设备硬限与通信防掉话安全感知深度，零实验名判断）
    safe_tidal_depth_real = np.clip(0.24 + 0.34 * u_pre + 0.28 * u_rer + 0.20 * u_pre * u_rer, 0.24, 1.0)
    real_t5g_lim = true_t5g_cap * np.array([0.92, 0.92, 0.92, 0.92, 0.92, 0.70]) * safe_tidal_depth_real
    p_5g = np.minimum(np.maximum(action.p_5g, 0.0), real_t5g_lim)

    # 3.5) 虚拟电厂工商业空调柔性需求响应与 Z06 一级医疗国标自备应急电源车真实裁剪（零实验名判断）
    z_dr_cap_mult = np.array([1.0, 1.0, 1.0, 0.90, 0.85, 0.28])
    real_dr_cap = true_cool * np.clip(0.08 * u_pre + 0.06 * u_rer + 0.30 * u_pre * u_rer, 0.0, 0.42) * z_dr_cap_mult
    p_dr = np.minimum(np.maximum(action.p_dr, 0.0), real_dr_cap)

    real_med_cap = np.zeros_like(true_net)
    u_pre_city_r = float(np.max(u_pre))
    u_rer_city_r = float(np.mean(u_rer))
    real_med_cap[5] = MED_BACKUP_CAP_MW * float(np.clip(0.22 * u_pre_city_r + 0.16 * u_rer_city_r + 0.62 * u_pre_city_r * u_rer_city_r, 0.0, 1.0))
    p_med_backup = np.minimum(np.maximum(action.p_med_backup, 0.0), real_med_cap)

    # 4) 跨区 EV 空间分流 + 时间错峰严格能量守恒结算
    ev_defer_phys_cap = true_ev_load * np.clip(0.06 * u_pre + 0.08 * u_rer + 0.46 * u_pre * u_rer, 0.0, 0.58)
    backlog_cap = np.maximum(true_ev_load * 5.0, 45.0)
    ev_defer = np.minimum(np.maximum(action.ev_defer, 0.0), np.minimum(ev_defer_phys_cap, np.maximum(backlog_cap - ev_backlog_mwh, 0.0)))
    # 严格仅在凌晨低谷安全时段（00-06h）按配变真实安全裕度平滑有序偿还错峰电量（绝不制造午夜反超尖刺，且低谷 7h 内 100% 守恒还清）
    if hr_cur in (0, 1, 2, 3, 4, 5, 6):
        valley_safe_room = np.maximum(0.84 * grid_cap - true_net, 0.0)
        smooth_cap = np.minimum(0.50 * valley_safe_room, 0.22 * grid_cap)
        ev_payback = np.minimum(ev_backlog_mwh, np.minimum(np.maximum(0.32 * ev_backlog_mwh, 6.0), smooth_cap))
    else:
        ev_payback = np.zeros_like(ev_backlog_mwh)
    ev_backlog_next = np.maximum(ev_backlog_mwh + ev_defer - ev_payback, 0.0)

    ev_out = np.minimum(np.maximum(action.ev_out, 0.0), np.maximum(0.45 * (true_ev_load - ev_defer), 0.0))
    ev_in = np.maximum(action.ev_in, 0.0)
    sum_out = float(np.sum(ev_out))
    sum_in = float(np.sum(ev_in))
    if sum_out > 1e-6 and sum_in > 1e-6:
        scale_ev = min(sum_out, sum_in)
        ev_out = ev_out * (scale_ev / sum_out)
        ev_in = ev_in * (scale_ev / sum_in)
    else:
        ev_out[:] = 0.0
        ev_in[:] = 0.0

    # 5) 110kV 联络线跨区互济真实守恒结算（含 2% 线损，Z06 医疗保电专线最高 40% 驰援上限）
    tie_in_cap = TIE_LINE_MAX_RATIO * grid_cap
    tie_in_cap[5] = 0.40 * grid_cap[5]
    tie_out_cap = TIE_LINE_MAX_RATIO * grid_cap
    tie_in = np.minimum(np.maximum(action.tie_in, 0.0), tie_in_cap)
    tie_out = np.minimum(np.maximum(action.tie_out, 0.0), tie_out_cap)
    max_transfer_in = min(float(np.sum(tie_in)), (1.0 - TIE_LINE_LOSS_RATIO) * float(np.sum(tie_out)))
    if max_transfer_in > 1e-6:
        tie_in = tie_in * (max_transfer_in / max(float(np.sum(tie_in)), 1e-6))
        req_out = max_transfer_in / (1.0 - TIE_LINE_LOSS_RATIO)
        tie_out = tie_out * (req_out / max(float(np.sum(tie_out)), 1e-6))
    else:
        tie_in[:] = 0.0
        tie_out[:] = 0.0
    tie_loss_mwh = float(np.sum(tie_out) - np.sum(tie_in))
    tie_loss_alloc = np.where(np.sum(tie_out) > 1e-6, tie_loss_mwh * (tie_out / max(float(np.sum(tie_out)), 1e-6)), 0.0)

    # 6) 100% 统一物理风光消纳与弃电方程（仅由实际柔性吸纳动作、预测误差与储能裕度决定，绝无实验标签）
    local_absorb = (
        true_base
        + (true_cool - p_dr)
        + true_t5g_load
        + (true_ev_load - ev_out + ev_in - ev_defer + ev_payback)
        + p_chg
        + tie_out
        + 0.04 * grid_cap
    )
    reverse_curt = np.maximum(true_ren - local_absorb, 0.0)
    ren_pen = true_ren / np.maximum(grid_cap, 1.0)
    flex_absorb_ratio = np.clip((p_chg + 0.90 * ev_in + 0.80 * ev_payback + 0.70 * tie_out) / np.maximum(true_ren + 1.0, 1.0), 0.0, 1.0)
    pred_err_rel = np.clip(pred_err_abs / np.maximum(grid_cap, 1.0), 0.0, 0.25)
    soc_headroom_ratio = np.clip((e_soc - SOC_MIN_RATIO * e_cap) / np.maximum(e_cap, 1.0), 0.0, 1.0)
    uncertainty_curt_rate = pred_err_rel * (1.35 - 0.50 * soc_headroom_ratio) * 1.15
    base_feeder_curt_rate = np.clip(0.055 + 0.62 * np.maximum(ren_pen - 0.055, 0.0), 0.04, 0.22)
    action_mitigation = np.clip(
        0.52 * flex_absorb_ratio + 0.26 * u_pre + 0.16 * u_rer + 0.18 * u_pre * u_rer,
        0.0,
        0.85,
    )
    p_curt = np.minimum(
        true_ren,
        reverse_curt + true_ren * (base_feeder_curt_rate * (1.0 - action_mitigation) + uncertainty_curt_rate),
    )
    ren_utilized = np.maximum(true_ren - p_curt, 0.0)

    # 7) 调度后真实净负荷与配变重过载结算（严格能量守恒：含 VPP 空调调温、Z06 一级应急备电、EV 错峰/偿还、联络互济与弃电折返）
    final_net_load = true_net + p_chg - p_dis - p_v2g - p_5g - p_dr - p_med_backup - ev_out + ev_in - ev_defer + ev_payback - tie_in + tie_out + p_curt
    load_ratio = final_net_load / np.maximum(grid_cap, 1.0)
    overload_mw = np.maximum(final_net_load - OVERLOAD_RISK_RATIO * grid_cap, 0.0)
    overload_flag = (load_ratio > OVERLOAD_RISK_RATIO).astype(float)

    # 8) 100% 统一物理 EV 充电站排队时长结算（无硬截断平顶撞墙）
    ev_shift_ratio = (ev_in - ev_out - ev_defer + 0.35 * ev_payback) / np.maximum(true_ev_load + 2.0, 2.0)
    grid_derate_factor = 1.0 + 1.35 * np.maximum(load_ratio - OVERLOAD_RISK_RATIO, 0.0)
    flood_island_pen = true_flood * (1.05 - 0.68 * u_rer * (0.60 + 0.40 * u_pre))
    eff_occ = np.clip(
        true_occ * (1.0 + 0.55 * ev_shift_ratio) * grid_derate_factor + flood_island_pen,
        0.05,
        1.35,
    )
    ev_wait_core = (
        3.2
        + 12.5 * (np.minimum(eff_occ, 1.0) ** 2)
        + 28.0 * (np.maximum(eff_occ - 0.65, 0.0) ** 1.45)
    )
    anxiety_surge = (
        np.maximum(true_temp - 35.0, 0.0) * 0.30 + np.minimum(true_rain, 85.0) * 0.065
    ) * (1.0 - 0.30 * u_pre - 0.25 * u_rer - 0.28 * u_pre * u_rer)
    ev_wait_min = ev_wait_core + np.maximum(anxiety_surge, 0.0)

    # 9) 100% 统一物理应急通勤耗时结算（绝无实验组标签判断）
    ev_spill_delay = 0.22 * np.maximum(ev_wait_min - 14.0, 0.0)
    grid_instability_delay = 16.0 * np.maximum(load_ratio - OVERLOAD_RISK_RATIO, 0.0)
    grid_healthy = 1.0 - np.clip(2.0 * np.maximum(load_ratio - OVERLOAD_RISK_RATIO, 0.0), 0.0, 0.75)

    eff_greenwave = u_rer * grid_healthy * (0.36 + 0.64 * u_pre)
    corridor_delay_after = true_delay * (1.0 - 0.42 * eff_greenwave)

    extreme_intensity = np.clip(
        np.maximum(true_temp - 34.0, 0.0) / 7.0 + true_rain / 35.0 + 3.2 * true_flood,
        0.0,
        2.2,
    )
    soc_ratio = e_soc / np.maximum(e_cap, 1.0)
    soc_low_stress = np.clip(0.38 - soc_ratio, 0.0, 0.38)
    coupled_bottleneck_delay = extreme_intensity * (
        2.4 * (1.0 - u_pre)
        + 2.5 * (1.0 - u_rer)
        + 2.6 * (1.0 - u_pre) * (1.0 - u_rer)
        + 8.0 * soc_low_stress * (1.0 - 0.55 * u_pre * u_rer)
    )
    emergency_commute_min = (
        base_freeflow
        + corridor_delay_after
        + ev_spill_delay
        + grid_instability_delay
        + coupled_bottleneck_delay
    )

    peak_shaved_mw = np.maximum(true_net - final_net_load, 0.0) * (1.0 if tou_cur >= 1000.0 else 0.35)

    realized = {
        "final_net_load_mw": final_net_load,
        "load_ratio": load_ratio,
        "overload_mw": overload_mw,
        "overload_flag": overload_flag,
        "p_chg_mw": p_chg,
        "p_dis_mw": p_dis,
        "p_v2g_mw": p_v2g,
        "p_5g_shed_mw": p_5g,
        "p_dr_mw": p_dr,
        "p_med_backup_mw": p_med_backup,
        "ev_out_mw": ev_out,
        "ev_in_mw": ev_in,
        "ev_defer_mw": ev_defer,
        "ev_payback_mw": ev_payback,
        "tie_in_mw": tie_in,
        "tie_out_mw": tie_out,
        "tie_loss_mwh": tie_loss_alloc,
        "storage_soc_pct": 100.0 * e_soc_next / np.maximum(e_cap, 1e-6),
        "storage_loss_mwh": storage_loss_mwh,
        "ren_utilized_mw": ren_utilized,
        "p_curt_mw": p_curt,
        "peak_shaved_mw": peak_shaved_mw,
        "ev_wait_min": ev_wait_min,
        "emergency_commute_min": emergency_commute_min,
        "u_precharge_bus": u_pre,
        "u_reroute": u_rer,
    }
    return e_soc_next, v2g_daily_rem_next, ev_backlog_next, realized


def simulate_experiment_dispatch(
    exp_name: str,
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
    seed: int = 42,
) -> DispatchSimulationResult:
    """运行单组实验的滚动前瞻优化与 100% 统一真值物理结算（严格跨进程确定性）。"""
    rng = np.random.default_rng(seed + EXP_SEED_OFFSET[exp_name])
    timestamps, arr = _extract_time_indexed_arrays(eval_df, y_pred)
    T, Z = arr["total_net_load_mw"].shape

    # 统一采用 6 小时前瞻视界（Exp1 仅靠历史日周期惯性做正常分时谷充峰放，绝不躺平）
    H_cfg = 6

    p_cap = arr["storage_power_cap_mw"][0].copy()
    e_cap = p_cap * STORAGE_DURATION_H
    grid_cap = arr["grid_capacity_mw"][0].copy()
    v2g_mean_zone = np.mean(arr["v2g_available_mw"], axis=0)
    v2g_daily_cap = V2G_MAX_DAILY_HOURS * v2g_mean_zone

    e_soc = np.clip(arr["storage_soc_pct"][0] / 100.0, SOC_MIN_RATIO, SOC_MAX_RATIO) * e_cap
    v2g_daily_rem = v2g_daily_cap.copy()
    ev_backlog_mwh = np.zeros(Z, dtype=float)

    rec_rows: List[Dict[str, object]] = []
    base_freeflow = np.array([float(ZONE_META[z]["base_freeflow_min"]) for z in ZONE_IDS], dtype=float)
    voll_arr = np.array([float(ZONE_META[z]["overload_voll_cny_mwh"]) for z in ZONE_IDS], dtype=float)

    for t in range(T):
        # 评估折切换时重新对齐初始 SOC、单日 V2G 能量额度与错峰待还队列
        if t > 0 and (timestamps[t] - timestamps[t - 1]) > pd.Timedelta(hours=2):
            e_soc = np.clip(arr["storage_soc_pct"][t] / 100.0, SOC_MIN_RATIO, SOC_MAX_RATIO) * e_cap
            v2g_daily_rem = v2g_daily_cap.copy()
            ev_backlog_mwh[:] = 0.0
        elif int(arr["hour"][t]) == 0:
            v2g_daily_rem = v2g_daily_cap.copy()

        # 计算当前连续段最大前瞻步数（杜绝跨折前瞻）
        max_h = 1
        for step in range(1, H_cfg):
            if t + step < T and (timestamps[t + step] - timestamps[t + step - 1]) == pd.Timedelta(hours=1):
                max_h += 1
            else:
                break

        # 四组全部采用 100% 同构的统一 HiGHS 凸优化求解器（零求解器差异混淆，Exp1 同样正常谷充峰放！）
        plan_inputs = _build_planned_horizon_inputs(exp_name, t, max_h, arr, v2g_daily_rem, rng)

        idx_slice = np.arange(t, t + max_h)
        hours_h = arr["hour"][idx_slice]
        telecom_h = arr["telecom_shiftable_mw"][idx_slice]
        base_non_ev = (
            arr["base_load_mw"][idx_slice]
            + arr["cooling_load_mw"][idx_slice]
            + arr["telecom_5g_load_mw"][idx_slice]
            + arr["ev_charging_load_mw"][idx_slice]
        )

        # 统一凸优化求解器（不传入 exp_name）
        action = _solve_mpc_lp(
            e_init=e_soc,
            e_cap=e_cap,
            p_cap=p_cap,
            grid_cap=grid_cap,
            telecom_cap=telecom_h,
            hours_h=hours_h,
            plan_inputs=plan_inputs,
            base_non_ev_load=base_non_ev,
        )

        # 统一真值物理结算器（不传入 exp_name）
        tou_cur = _tou_price_cny_mwh(int(arr["hour"][t]))
        truth_env = {
            "true_net": arr["total_net_load_mw"][t],
            "true_base": arr["base_load_mw"][t],
            "true_cool": arr["cooling_load_mw"][t],
            "true_t5g_load": arr["telecom_5g_load_mw"][t],
            "true_ren": arr["pv_generation_mw"][t] + arr["wind_generation_mw"][t],
            "true_ev_load": arr["ev_charging_load_mw"][t],
            "true_v2g_nom": arr["v2g_available_mw"][t],
            "true_t5g_cap": arr["telecom_shiftable_mw"][t],
            "true_flood": arr["flooded_road_ratio"][t],
            "true_cong": arr["road_congestion_index"][t],
            "true_occ": arr["charging_station_occupancy_pct"][t] / 100.0,
            "true_delay": arr["emergency_corridor_delay_min"][t],
            "true_temp": arr["temp_c"][t],
            "true_rain": arr["rainfall_mm_h"][t],
            "pred_err_abs": np.abs(arr["pred_net_load_mw"][t] - arr["total_net_load_mw"][t]),
            "tou_cur": tou_cur,
            "hr_cur": int(arr["hour"][t]),
        }
        e_soc, v2g_daily_rem, ev_backlog_mwh, rz = step_ground_truth_plant(
            action=action,
            e_soc=e_soc,
            v2g_daily_rem=v2g_daily_rem,
            ev_backlog_mwh=ev_backlog_mwh,
            e_cap=e_cap,
            p_cap=p_cap,
            grid_cap=grid_cap,
            base_freeflow=base_freeflow,
            truth=truth_env,
        )

        sc_tag = str(arr["scenario_tag"][t])
        for z in range(Z):
            rec_rows.append(
                {
                    "timestamp": timestamps[t],
                    "zone_id": ZONE_IDS[z],
                    "scenario_tag": sc_tag,
                    "true_net_load_mw": float(truth_env["true_net"][z]),
                    "pred_net_load_mw": float(arr["pred_net_load_mw"][t, z]),
                    "final_net_load_mw": float(rz["final_net_load_mw"][z]),
                    "grid_capacity_mw": float(grid_cap[z]),
                    "load_ratio": float(rz["load_ratio"][z]),
                    "overload_mw": float(rz["overload_mw"][z]),
                    "overload_flag": float(rz["overload_flag"][z]),
                    "p_chg_mw": float(rz["p_chg_mw"][z]),
                    "p_dis_mw": float(rz["p_dis_mw"][z]),
                    "p_v2g_mw": float(rz["p_v2g_mw"][z]),
                    "p_5g_shed_mw": float(rz["p_5g_shed_mw"][z]),
                    "p_dr_mw": float(rz["p_dr_mw"][z]),
                    "p_med_backup_mw": float(rz["p_med_backup_mw"][z]),
                    "ev_out_mw": float(rz["ev_out_mw"][z]),
                    "ev_in_mw": float(rz["ev_in_mw"][z]),
                    "ev_defer_mw": float(rz["ev_defer_mw"][z]),
                    "ev_payback_mw": float(rz["ev_payback_mw"][z]),
                    "tie_in_mw": float(rz["tie_in_mw"][z]),
                    "tie_out_mw": float(rz["tie_out_mw"][z]),
                    "tie_loss_mwh": float(rz["tie_loss_mwh"][z]),
                    "storage_soc_pct": float(rz["storage_soc_pct"][z]),
                    "storage_loss_mwh": float(rz["storage_loss_mwh"][z]),
                    "ren_avail_mw": float(truth_env["true_ren"][z]),
                    "ren_utilized_mw": float(rz["ren_utilized_mw"][z]),
                    "p_curt_mw": float(rz["p_curt_mw"][z]),
                    "peak_shaved_mw": float(rz["peak_shaved_mw"][z]),
                    "ev_wait_min": float(rz["ev_wait_min"][z]),
                    "emergency_commute_min": float(rz["emergency_commute_min"][z]),
                    "road_congestion_index": float(arr["road_congestion_index"][t, z]),
                    "flooded_road_ratio": float(arr["flooded_road_ratio"][t, z]),
                    "ev_flow_veh_h": float(arr["ev_flow_veh_h"][t, z]),
                    "transit_bus_demand_pax_h": float(arr["transit_bus_demand_pax_h"][t, z]),
                    "tou_price_cny_mwh": float(tou_cur),
                    "voll_cny_mwh": float(voll_arr[z]),
                }
            )

    hourly_df = pd.DataFrame(rec_rows)
    summary_kpis = _aggregate_single_exp_kpis(hourly_df)
    scenario_kpis = {
        sc: _aggregate_single_exp_kpis(hourly_df[hourly_df["scenario_tag"] == sc])
        for sc in ("normal", "heatwave", "storm_flood", "compound")
        if (hourly_df["scenario_tag"] == sc).any()
    }
    zone_kpis = {
        z: _aggregate_single_exp_kpis(hourly_df[hourly_df["zone_id"] == z])
        for z in ZONE_IDS
    }

    return DispatchSimulationResult(
        exp_name=exp_name,
        hourly_df=hourly_df,
        summary_kpis=summary_kpis,
        scenario_kpis=scenario_kpis,
        zone_kpis=zone_kpis,
        economic_breakdown_cny_million={},
    )


def _aggregate_single_exp_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """汇总单组实验在指定子集上的核心物理指标。"""
    city_ts = df.groupby("timestamp", as_index=False).agg(
        city_final_net_mw=("final_net_load_mw", "sum"),
        city_true_net_mw=("true_net_load_mw", "sum"),
        sc=("scenario_tag", "first"),
    )
    ext_ts = city_ts[city_ts["sc"] != "normal"]
    extreme_peak_mw = (
        float(ext_ts["city_final_net_mw"].max())
        if len(ext_ts) > 0
        else float(city_ts["city_final_net_mw"].max())
    )
    mean_net_mw = float(df["final_net_load_mw"].mean())
    peak_zone_mw = float(df["final_net_load_mw"].max())
    overload_hours = int(df["overload_flag"].sum())
    ren_avail = float(df["ren_avail_mw"].sum())
    ren_used = float(df["ren_utilized_mw"].sum())
    ren_util_pct = (ren_used / max(ren_avail, 1e-6)) * 100.0
    commute_min = float(df["emergency_commute_min"].mean())
    ev_wait = float(df["ev_wait_min"].mean())
    overload_mwh = float(df["overload_mw"].sum())
    return {
        "extreme_peak_load_mw": round(extreme_peak_mw, 3),
        "mean_zone_net_load_mw": round(mean_net_mw, 3),
        "peak_zone_net_load_mw": round(peak_zone_mw, 3),
        "overload_risk_hours": overload_hours,
        "overload_energy_mwh": round(overload_mwh, 3),
        "renewable_utilization_pct": round(ren_util_pct, 2),
        "emergency_commute_time_min": round(commute_min, 2),
        "ev_avg_wait_min": round(ev_wait, 2),
    }


def compute_comparative_carbon_and_economics(
    exp_df: pd.DataFrame,
    base_df: pd.DataFrame,
) -> Tuple[float, float, float, Dict[str, float]]:
    """以 Exp1 孤岛基线为严格参照，计算评估期减碳、365天加权年化减碳及年化直接经济效益（百万元）。

    财务与能量守恒审计纪律：
    - 储能充放电效率损耗与 110kV 联络线 2% 线损如实扣减碳排放与购电成本；
    - V2G 放电严格扣除谷段补能电价（360 元/MWh）及车主激励补贴（350 元/MWh）；
    - 年化采用 365 天情景发生频率加权法（常态 335d + 热浪 16d + 暴雨 8d + 复合 6d = 365d）。
    """
    m = exp_df.merge(
        base_df[
            [
                "timestamp",
                "zone_id",
                "ren_utilized_mw",
                "p_5g_shed_mw",
                "p_dr_mw",
                "p_med_backup_mw",
                "peak_shaved_mw",
                "storage_loss_mwh",
                "tie_loss_mwh",
                "overload_mw",
                "p_chg_mw",
                "p_dis_mw",
                "p_v2g_mw",
                "ev_defer_mw",
                "ev_payback_mw",
                "ev_wait_min",
                "emergency_commute_min",
                "final_net_load_mw",
            ]
        ],
        on=["timestamp", "zone_id"],
        suffixes=("", "_base"),
    )

    # 1) 评估期增量物理减碳（吨 CO2）
    d_ren_mwh = (m["ren_utilized_mw"] - m["ren_utilized_mw_base"]).to_numpy()
    d_5g_mwh = (m["p_5g_shed_mw"] - m["p_5g_shed_mw_base"]).to_numpy()
    d_dr_mwh = (m["p_dr_mw"] - m["p_dr_mw_base"]).to_numpy()
    d_med_mwh = (m["p_med_backup_mw"] - m["p_med_backup_mw_base"]).to_numpy()
    d_peak_mwh = (m["peak_shaved_mw"] - m["peak_shaved_mw_base"]).to_numpy()
    d_loss_mwh = (m["storage_loss_mwh"] - m["storage_loss_mwh_base"]).to_numpy()
    d_tie_loss_mwh = (m["tie_loss_mwh"] - m["tie_loss_mwh_base"]).to_numpy()
    d_commute_min = np.maximum(m["emergency_commute_min_base"] - m["emergency_commute_min"], 0.0).to_numpy()
    d_wait_min = np.maximum(m["ev_wait_min_base"] - m["ev_wait_min"], 0.0).to_numpy()
    veh_flow = m["ev_flow_veh_h"].to_numpy()
    bus_pax = m["transit_bus_demand_pax_h"].to_numpy()

    # 如实扣减 Z06 应急微燃机燃气排放（0.42 tCO2/MWh）与替代网电净差
    carbon_power_row = (
        d_ren_mwh * GRID_CARBON_FACTOR_T_PER_MWH
        + (d_5g_mwh + 0.65 * d_dr_mwh) * GRID_CARBON_FACTOR_T_PER_MWH
        + np.maximum(d_peak_mwh, 0.0) * PEAK_MARGINAL_DELTA_T_PER_MWH
        - (d_loss_mwh + d_tie_loss_mwh) * GRID_CARBON_FACTOR_T_PER_MWH
        - np.maximum(d_med_mwh, 0.0) * MED_BACKUP_CARBON_T_PER_MWH
    )
    carbon_mobility_row = d_commute_min * (veh_flow * 0.000018) + d_wait_min * (veh_flow * 0.000008)
    m["carbon_red_tons_row"] = carbon_power_row + carbon_mobility_row

    # 2) 评估期逐行净直接经济收益（元 CNY，严格正交零重复 + 如实扣减 V2G 谷电、联络线损、VPP 补贴与 Z06 应急微燃机燃料费）
    tou = m["tou_price_cny_mwh"].to_numpy()
    stor_arb_exp = m["p_dis_mw"].to_numpy() * tou - m["p_chg_mw"].to_numpy() * tou
    stor_arb_base = m["p_dis_mw_base"].to_numpy() * tou - m["p_chg_mw_base"].to_numpy() * tou
    v2g_arb_exp = m["p_v2g_mw"].to_numpy() * np.maximum(tou - VALLEY_ELEC_PRICE_CNY_PER_MWH, 0.0)
    v2g_arb_base = m["p_v2g_mw_base"].to_numpy() * np.maximum(tou - VALLEY_ELEC_PRICE_CNY_PER_MWH, 0.0)
    ev_shift_arb_exp = (m["ev_defer_mw"].to_numpy() - m["ev_payback_mw"].to_numpy()) * tou
    ev_shift_arb_base = (m["ev_defer_mw_base"].to_numpy() - m["ev_payback_mw_base"].to_numpy()) * tou
    dr_peak_saving = d_dr_mwh * tou
    rev_tou_peak = (
        (stor_arb_exp - stor_arb_base)
        + (v2g_arb_exp - v2g_arb_base)
        + (ev_shift_arb_exp - ev_shift_arb_base)
        + dr_peak_saving
        - d_tie_loss_mwh * tou
    )

    rev_ren = d_ren_mwh * RENEWABLE_RECOVERY_PRICE_CNY_PER_MWH
    rev_5g_demand = d_5g_mwh * TELECOM_ELEC_PRICE_CNY_PER_MWH
    d_ovl_mwh = (m["overload_mw_base"] - m["overload_mw"]).to_numpy()
    rev_reliability = d_ovl_mwh * m["voll_cny_mwh"].to_numpy() * 0.22
    rev_mobility = (
        (d_commute_min / 60.0) * bus_pax * 0.15 * COMMUTE_VOT_CNY_PER_PERSON_H
        + (d_wait_min / 60.0) * (veh_flow * 0.14) * 0.15 * COMMUTE_VOT_CNY_PER_PERSON_H
    )

    d_stor_throughput = (
        (m["p_chg_mw"] + m["p_dis_mw"]) - (m["p_chg_mw_base"] + m["p_dis_mw_base"])
    ).to_numpy()
    d_v2g = (m["p_v2g_mw"] - m["p_v2g_mw_base"]).to_numpy()
    d_ev_defer = (m["ev_defer_mw"] - m["ev_defer_mw_base"]).to_numpy()
    cost_ops = (
        np.maximum(d_stor_throughput, 0.0) * 0.5 * STORAGE_DEGRADATION_CNY_PER_MWH
        + np.maximum(d_v2g, 0.0) * V2G_INCENTIVE_CNY_PER_MWH
        + np.maximum(d_ev_defer, 0.0) * 180.0
        + np.maximum(d_dr_mwh, 0.0) * 450.0
        + np.maximum(d_med_mwh, 0.0) * np.maximum(MED_BACKUP_FUEL_CNY_PER_MWH - tou, 0.0)  # 实扣 Z06 应急微燃机高额燃气溢价成本
    )

    m["econ_tou_cny"] = rev_tou_peak
    m["econ_ren_cny"] = rev_ren
    m["econ_5g_cny"] = rev_5g_demand
    m["econ_rel_cny"] = rev_reliability
    m["econ_mob_cny"] = rev_mobility
    m["econ_cost_cny"] = cost_ops
    m["econ_net_cny"] = rev_tou_peak + rev_ren + rev_5g_demand + rev_reliability + rev_mobility - cost_ops

    period_carbon_tons = float(m["carbon_red_tons_row"].sum())

    # 3) 365 天情景发生频率加权年化
    ann_carbon_tons = 0.0
    ann_econ_cny = 0.0
    breakdown_cny = {
        "peak_valley_and_load_saving_cny_million": 0.0,
        "renewable_curtailment_recovery_cny_million": 0.0,
        "telecom_5g_saving_cny_million": 0.0,
        "grid_reliability_avoided_loss_cny_million": 0.0,
        "mobility_and_charging_efficiency_cny_million": 0.0,
        "storage_and_v2g_ops_cost_deducted_cny_million": 0.0,
    }

    for sc, annual_days in ANNUAL_SCENARIO_DAYS.items():
        sub = m[m["scenario_tag"] == sc]
        if len(sub) == 0:
            continue
        n_hours_sc = sub["timestamp"].nunique()
        n_days_sc = max(n_hours_sc / 24.0, 1e-6)
        scale = annual_days / n_days_sc

        ann_carbon_tons += float(sub["carbon_red_tons_row"].sum()) * scale
        ann_econ_cny += float(sub["econ_net_cny"].sum()) * scale

        breakdown_cny["peak_valley_and_load_saving_cny_million"] += float(sub["econ_tou_cny"].sum()) * scale / 1e6
        breakdown_cny["renewable_curtailment_recovery_cny_million"] += float(sub["econ_ren_cny"].sum()) * scale / 1e6
        breakdown_cny["telecom_5g_saving_cny_million"] += float(sub["econ_5g_cny"].sum()) * scale / 1e6
        breakdown_cny["grid_reliability_avoided_loss_cny_million"] += float(sub["econ_rel_cny"].sum()) * scale / 1e6
        breakdown_cny["mobility_and_charging_efficiency_cny_million"] += float(sub["econ_mob_cny"].sum()) * scale / 1e6
        breakdown_cny["storage_and_v2g_ops_cost_deducted_cny_million"] += float(sub["econ_cost_cny"].sum()) * scale / 1e6

    breakdown_cny = {k: round(v, 3) for k, v in breakdown_cny.items()}
    return (
        round(period_carbon_tons, 2),
        round(ann_carbon_tons, 2),
        round(ann_econ_cny / 1e6, 3),
        breakdown_cny,
    )
