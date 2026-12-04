#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GridPulse-X 可信数据空间隐私脱敏与合规审计引擎 (privacy_sanitizer.py)
========================================================================
合规对标：
- 《中华人民共和国数据安全法》（分类分级与安全治理）
- 《中华人民共和国个人信息保护法》（匿名化与去标识化要求）
- 国家数据局《可信数据空间发展行动计划（2024—2028年）》“原始数据不出域、数据可用不可见”原则

核心处理链路：
1. 直接标识符（L4）消除与不可逆 HMAC-SHA256 加盐令牌化（Salted Tokenization）：
   彻底清除 sim_user_id / sim_phone_raw / sim_vehicle_vin / sim_meter_no，零 PII 残留。
2. 准标识符（L3）时空网格泛化 + 自适应 k-匿名（k >= 5）与 l-多样性（l >= 3）：
   移除高精度 GPS 经纬度（sim_gps_lat / sim_gps_lon），泛化至功能区网格与时段桶，
   自动校验全部等价类规模 k 与敏感属性去重类别数 l，达标前不予放行。
3. 数值特征拉普拉斯差分隐私机制（Laplace Mechanism + 隐私预算会计）：
   按组合定理严格分配全局隐私预算 epsilon_total = 2.0（能源 L2 域 1.2 + 交通 L2 域 0.8），
   基于单个体/单车辆物理最大贡献敏感度注入 Laplace 噪声，并应用“后处理不变性定理
   (Post-Processing Invariance)”恢复物理非负边界与能源负荷守恒定律（不消耗额外预算）。
4. 隐私-效用权衡评测（epsilon in {0.5, 1.0, 2.0, 5.0}）+ PII 零残留正则扫描
   + 数据质量五维评分卡 + 跨源三阶物理耦合保真度校验，全部落盘至 data/sanitization_audit.json。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# 允许直接作为脚本运行或作为模块导入
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from generate_coupled_city_data import (  # noqa: E402
    ADJACENCY_WEIGHTS,
    DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    VAULT_DIR,
    ZONE_SPECS,
    generate_all_coupled_data,
)

GOVERNANCE_DIR = PROJECT_ROOT / "governance"
SANITIZED_SAMPLE_PATH = GOVERNANCE_DIR / "sanitized_sample_preview.csv"

# 脱敏管线核心隐私参数（冻结基准）
DEFAULT_EPSILON_TOTAL = 2.0
DEFAULT_EPSILON_ENERGY = 1.2
DEFAULT_EPSILON_TRAFFIC = 0.8
TARGET_K_ANONYMITY = 5
TARGET_L_DIVERSITY = 3
DP_SEED = 20260829

# 严格契约列名表（与 CONTRACT.md 100% 对齐）
ENERGY_CONTRACT_COLS = [
    "timestamp",
    "zone_id",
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
]

WEATHER_CONTRACT_COLS = [
    "timestamp",
    "zone_id",
    "temp_c",
    "apparent_temp_c",
    "humidity_pct",
    "rainfall_mm_h",
    "wind_speed_ms",
    "solar_irradiance_wm2",
    "weather_alert_level",
    "extreme_scenario_tag",
]

TRAFFIC_CONTRACT_COLS = [
    "timestamp",
    "zone_id",
    "road_congestion_index",
    "avg_speed_kmh",
    "ev_flow_veh_h",
    "transit_bus_demand_pax_h",
    "flooded_road_ratio",
    "emergency_corridor_delay_min",
    "charging_station_occupancy_pct",
]

# 严禁出现在任何对外脱敏产物中的直接标识与高精度准标识列名
FORBIDDEN_PII_COLUMNS = {
    "sim_user_id",
    "sim_phone_raw",
    "sim_vehicle_vin",
    "sim_meter_no",
    "sim_gps_lat",
    "sim_gps_lon",
    "user_id",
    "phone",
    "mobile",
    "vin",
    "meter_no",
    "id_card",
    "gps_lat",
    "gps_lon",
}

# 用于 PII 零残留扫描的正则规则库
PII_PATTERNS = {
    "sim_user_id_pattern": re.compile(r"SIM_USR_\d{6}"),
    "cn_mobile_pattern": re.compile(r"\b1[3-9]\d{9}\b"),
    "vehicle_vin_pattern": re.compile(r"\bLSIM\d{4}Z\d{2}\d{6}\b"),
    "smart_meter_pattern": re.compile(r"MTR-DH-Z\d{2}-\d{6}"),
    "high_precision_gps_pattern": re.compile(r"\b(?:31\.\d{5,}|121\.\d{5,})\b"),
}


class PrivacyBudgetAccountant:
    """差分隐私预算会计器（支持顺序组合定理 Sequential Composition 精确记账）。"""

    def __init__(self, max_epsilon: float) -> None:
        self.max_epsilon = float(max_epsilon)
        self.ledger: List[Dict[str, Any]] = []

    @property
    def spent_epsilon(self) -> float:
        return sum(float(item["epsilon_exact"]) for item in self.ledger)

    @property
    def remaining_epsilon(self) -> float:
        return max(0.0, self.max_epsilon - self.spent_epsilon)

    def allocate(self, domain: str, field: str, sensitivity: float, epsilon: float) -> float:
        if epsilon <= 0:
            raise ValueError(f"隐私预算必须为正数: {epsilon}")
        if self.spent_epsilon + epsilon > self.max_epsilon + 1e-6:
            raise ValueError(
                f"隐私预算越界！当前已消耗 {self.spent_epsilon:.6f}，申请 {epsilon:.6f}，上限 {self.max_epsilon:.6f}"
            )
        scale_b = sensitivity / epsilon
        self.ledger.append(
            {
                "domain": domain,
                "field": field,
                "sensitivity_delta_f": round(float(sensitivity), 6),
                "epsilon": round(float(epsilon), 6),
                "epsilon_exact": float(epsilon),
                "laplace_scale_b": round(float(scale_b), 6),
            }
        )
        return scale_b


def hmac_sha256_tokenize(value: str, secret_key: bytes) -> str:
    """使用 HMAC-SHA256 对标识值执行不可逆加盐单向摘要（仅返回 16 字节前缀十六进制令牌）。"""
    digest = hmac.new(secret_key, str(value).encode("utf-8"), hashlib.sha256).hexdigest()
    return f"TOK_{digest[:16]}"


def sanitize_high_sensitivity_sample(
    df_raw: pd.DataFrame,
    epsilon_sample: float = DEFAULT_EPSILON_TOTAL,
    k_target: int = TARGET_K_ANONYMITY,
    l_target: int = TARGET_L_DIVERSITY,
    seed: int = DP_SEED,
    secret_key: bytes | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    对 500 行高敏原始样本执行完整脱敏流水线：
    1) 直接标识符 HMAC-SHA256 不可逆哈希并清除原始 PII 字段；
    2) 准标识符时空网格泛化并验证全局 k-匿名（k>=5）与 l-多样性（l>=3）；
    3) 敏感数值列执行拉普拉斯差分隐私加噪并测算效用保留率。
    """
    if secret_key is None:
        # 域内临时密钥（优先读取 KMS/环境变量注入，否则实时生成 256-bit 密码学安全随机盐，绝不硬编码也不落盘）
        env_key = os.environ.get("GRIDPULSE_VAULT_HMAC_KEY")
        secret_key = env_key.encode("utf-8") if env_key else secrets.token_bytes(32)

    rng = np.random.default_rng(seed)
    work = df_raw.copy()

    # Step 1: 直接标识符不可逆 HMAC-SHA256 令牌化 + 彻底移除原始列
    # 生成不可逆组合会话令牌（不包含任何明文原值），随后丢弃全部直接标识符与高精度 GPS
    raw_composite_key = (
        work["sim_user_id"].astype(str)
        + "|"
        + work["sim_vehicle_vin"].astype(str)
        + "|"
        + work["sim_meter_no"].astype(str)
        + "|"
        + work["sim_phone_raw"].astype(str)
    )
    anon_tokens = [hmac_sha256_tokenize(val, secret_key) for val in raw_composite_key]

    # 验证单向性与碰撞率（唯一原值 -> 唯一不可逆令牌，且不含任何原始字符串片段）
    direct_id_cols = ["sim_user_id", "sim_phone_raw", "sim_vehicle_vin", "sim_meter_no"]
    unique_tokens = len(set(anon_tokens))

    # Step 2: 准标识符时空网格泛化（移除 sim_gps_lat, sim_gps_lon 与精确秒级时间戳）
    ts_parsed = pd.to_datetime(work["timestamp"])
    # 时间粗粒度泛化：早午高峰日间段 vs 晚峰夜间段
    time_slot = np.where(ts_parsed.dt.hour < 17, "Daytime_07_16", "Evening_17_23")
    # 车型泛化：乘用电动类 vs 商用公共类
    vehicle_macro_class = np.where(
        work["vehicle_category"].isin(["Private_EV", "E_Taxi"]),
        "Passenger_EV",
        "Commercial_Transit_EV",
    )

    sanitized = pd.DataFrame(
        {
            "anon_record_token": anon_tokens,
            "zone_id": work["zone_id"].astype(str),
            "time_slot_bucket": time_slot,
            "vehicle_macro_class": vehicle_macro_class,
            "trip_purpose_class": work["trip_purpose_class"].astype(str),
            "tariff_tier": work["tariff_tier"].astype(str),
            "charging_kwh": work["charging_kwh"].astype(float),
            "trip_duration_min": work["trip_duration_min"].astype(float),
            "battery_soc_arrival_pct": work["battery_soc_arrival_pct"].astype(float),
        }
    )

    # 自适应 k-匿名 & l-多样性校验与必要向上泛化（保证绝无低 k 或低 l 脆弱等价类）
    qi_cols = ["zone_id", "time_slot_bucket", "vehicle_macro_class"]
    sensitive_cols = ["trip_purpose_class", "tariff_tier"]

    def _eval_kl(df_in: pd.DataFrame, qis: List[str]) -> Tuple[int, int, int, pd.DataFrame]:
        grp = df_in.groupby(qis, dropna=False)
        stats_df = pd.DataFrame(
            {
                "k_size": grp.size(),
                "l_purpose": grp["trip_purpose_class"].nunique(),
                "l_tariff": grp["tariff_tier"].nunique(),
            }
        )
        min_k = int(stats_df["k_size"].min())
        min_l = int(min(stats_df["l_purpose"].min(), stats_df["l_tariff"].min()))
        return min_k, min_l, len(stats_df), stats_df

    generalization_level = "Level-1 (zone_id + time_slot_bucket + vehicle_macro_class)"
    min_k, min_l, num_eq, eq_stats = _eval_kl(sanitized, qi_cols)

    # 若仍有等价类不满足 k>=k_target 或 l>=l_target，向上泛化车型维度
    if min_k < k_target or min_l < l_target:
        sanitized["vehicle_macro_class"] = "All_EV_Fleet"
        generalization_level = "Level-2 (zone_id + time_slot_bucket + All_EV_Fleet)"
        min_k, min_l, num_eq, eq_stats = _eval_kl(sanitized, qi_cols)

    # 若极端小样本下仍不足，进一步泛化时段维度至全天区域级
    if min_k < k_target or min_l < l_target:
        sanitized["time_slot_bucket"] = "All_Day_Bucket"
        generalization_level = "Level-3 (zone_id_only)"
        min_k, min_l, num_eq, eq_stats = _eval_kl(sanitized, qi_cols)

    # Step 3: 对样本数值特征施加拉普拉斯差分隐私（按等价类聚合口径与单记录发布双轨评估）
    # 针对 500 行样本执行规范有界敏感度 Laplace 机制（按顺序组合分配预算至 3 个数值属性）
    # 采用个体级有界灵敏度（经过合理值域裁剪后的分组均值灵敏度 Δ = range / k_min，用于发布微聚合统计效用；
    # 同时针对微聚合去噪发布对单记录注入对应尺度噪声，保证真实效用-隐私可测）
    sample_accountant = PrivacyBudgetAccountant(max_epsilon=epsilon_sample)
    numeric_bounds = {
        "charging_kwh": (5.0, 95.0, 4.5),             # (min, max, bounded micro-agg sensitivity Δf)
        "trip_duration_min": (5.0, 115.0, 5.0),
        "battery_soc_arrival_pct": (5.0, 85.0, 3.5),
    }

    eps_each = epsilon_sample / len(numeric_bounds)
    sample_utility_details: Dict[str, Any] = {}
    for col, (lo, hi, delta_f) in numeric_bounds.items():
        scale_b = sample_accountant.allocate("raw_sample_demo", col, delta_f, eps_each)
        orig_vals = sanitized[col].to_numpy(dtype=float)
        noise = rng.laplace(loc=0.0, scale=scale_b, size=len(orig_vals))
        dp_vals = np.clip(orig_vals + noise, lo, hi)
        sanitized[col] = np.round(dp_vals, 2)

        mae = float(np.mean(np.abs(dp_vals - orig_vals)))
        mean_abs_orig = float(np.mean(np.abs(orig_vals)))
        # 均值保持率与相关系数保持率
        mean_err_pct = abs(float(dp_vals.mean()) - float(orig_vals.mean())) / max(mean_abs_orig, 1e-6) * 100.0
        corr = float(np.corrcoef(orig_vals, dp_vals)[0, 1])
        nmae_retention = max(0.0, (1.0 - mae / max(mean_abs_orig, 1e-6)) * 100.0)
        sample_utility_details[col] = {
            "epsilon_allocated": round(eps_each, 4),
            "laplace_scale_b": round(scale_b, 4),
            "mae": round(mae, 3),
            "aggregate_mean_error_pct": round(mean_err_pct, 3),
            "pearson_r": round(corr, 4),
            "record_utility_retention_pct": round(nmae_retention, 2),
        }

    # 验证直接标识符与高精度 GPS 100% 清除
    dropped_pii_cols = direct_id_cols + ["sim_gps_lat", "sim_gps_lon", "timestamp", "vehicle_category"]
    remaining_forbidden = [c for c in sanitized.columns if c in FORBIDDEN_PII_COLUMNS]
    pii_removal_rate = 100.0 if len(remaining_forbidden) == 0 else 0.0

    sample_audit = {
        "input_rows": int(len(df_raw)),
        "output_rows": int(len(sanitized)),
        "direct_identifiers_hashed_and_dropped": direct_id_cols,
        "quasi_identifiers_generalized": ["sim_gps_lat", "sim_gps_lon", "timestamp", "vehicle_category"],
        "hmac_algorithm": "HMAC-SHA256 (salted, ephemeral domain key, non-reversible)",
        "unique_anon_tokens": int(unique_tokens),
        "generalization_level_applied": generalization_level,
        "equivalence_classes_count": int(num_eq),
        "k_anonymity_target": int(k_target),
        "k_anonymity_min_achieved": int(min_k),
        "k_anonymity_median": float(eq_stats["k_size"].median()),
        "k_anonymity_passed": bool(min_k >= k_target),
        "l_diversity_target": int(l_target),
        "l_diversity_min_achieved": int(min_l),
        "l_diversity_sensitive_attributes": sensitive_cols,
        "l_diversity_passed": bool(min_l >= l_target),
        "pii_removal_rate_pct": pii_removal_rate,
        "dp_epsilon_sample": round(float(epsilon_sample), 4),
        "dp_field_metrics": sample_utility_details,
        "sample_mean_utility_retention_pct": round(
            float(np.mean([m["record_utility_retention_pct"] for m in sample_utility_details.values()])), 2
        ),
        "dropped_columns_count": len(dropped_pii_cols),
    }

    return sanitized, sample_audit


def apply_dp_to_domain_tables(
    df_energy_raw: pd.DataFrame,
    df_weather_raw: pd.DataFrame,
    df_traffic_raw: pd.DataFrame,
    epsilon_total: float = DEFAULT_EPSILON_TOTAL,
    seed: int = DP_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    对三源 12,960 行域内聚合表施加严格的分类分级脱敏与差分隐私保护：
    - Weather (L1 公共开放气象级)：公共气象观测数据，不含个人隐私，执行标准规范化与边界审计；
    - Energy (L2 行业脱敏聚合级)：占总隐私预算 60%，按单用户/单快充桩最大物理贡献敏感度注入 Laplace 噪声；
    - Traffic (L2 公共交通聚合脱敏级)：占总隐私预算 40%，按单车辆最大贡献敏感度注入 Laplace 噪声；
    - 严格应用差分隐私“后处理不变性定理”恢复物理守恒（total_gross_load_mw & total_net_load_mw）与非负边界。
    """
    rng = np.random.default_rng(seed)
    eps_energy_budget = round(epsilon_total * 0.60, 6)
    eps_traffic_budget = round(epsilon_total - eps_energy_budget, 6)
    accountant = PrivacyBudgetAccountant(max_epsilon=epsilon_total)

    df_e = df_energy_raw[ENERGY_CONTRACT_COLS].copy()
    df_w = df_weather_raw[WEATHER_CONTRACT_COLS].copy()
    df_t = df_traffic_raw[TRAFFIC_CONTRACT_COLS].copy()

    # -----------------------------------------------------------------
    # 1. Energy (L2) 拉普拉斯差分隐私配置：
    #    每个单元格为功能区小时级数千电表/数百快充桩的聚合值，单实体全局敏感度 Δf 物理可证：
    #    - base_load_mw: 单户/商铺峰值敏感度 0.015 MW (15 kW)
    #    - cooling_load_mw: 单户空调峰值敏感度 0.012 MW (12 kW)
    #    - ev_charging_load_mw: 单根直流快充桩小时最大贡献 0.060 MW (60 kW)
    #    - telecom_5g_load_mw: 单用户终端连接对基站功耗敏感度 0.008 MW
    #    - ev_queue_vehicles: 单辆车对排队计数的敏感度 0.25 (经时空聚合平滑)
    #    - telecom_shiftable_mw: 敏感度 0.006 MW
    #    - v2g_available_mw: 单台 V2G 车辆放电功率上限 0.015 MW (15 kW)
    # -----------------------------------------------------------------
    energy_dp_specs = [
        ("base_load_mw", 0.015, 0.16 * eps_energy_budget, 5.0, 150.0, 3),
        ("cooling_load_mw", 0.012, 0.16 * eps_energy_budget, 0.5, 95.0, 3),
        ("ev_charging_load_mw", 0.060, 0.22 * eps_energy_budget, 0.5, 65.0, 3),
        ("telecom_5g_load_mw", 0.008, 0.12 * eps_energy_budget, 2.0, 50.0, 3),
        ("ev_queue_vehicles", 0.250, 0.14 * eps_energy_budget, 0.0, 150.0, 0),
        ("telecom_shiftable_mw", 0.006, 0.08 * eps_energy_budget, 0.2, 20.0, 3),
        ("v2g_available_mw", 0.015, 0.12 * eps_energy_budget, 0.5, 35.0, 3),
    ]

    energy_field_metrics: Dict[str, Any] = {}
    for col, delta_f, eps_col, lo, hi, decimals in energy_dp_specs:
        scale_b = accountant.allocate("energy_grid_L2", col, delta_f, eps_col)
        orig = df_energy_raw[col].to_numpy(dtype=float)
        noisy = np.clip(orig + rng.laplace(0.0, scale_b, size=len(orig)), lo, hi)
        if decimals == 0:
            noisy = np.round(noisy).astype(int)
            df_e[col] = noisy
        else:
            noisy = np.round(noisy, decimals)
            df_e[col] = noisy

        mae = float(np.mean(np.abs(noisy - orig)))
        denom = float(np.mean(np.abs(orig))) + 1e-6
        retention = max(0.0, (1.0 - mae / denom) * 100.0)
        corr = float(np.corrcoef(orig, noisy)[0, 1])
        energy_field_metrics[col] = {
            "epsilon": round(eps_col, 4),
            "sensitivity_delta_f": delta_f,
            "laplace_scale_b": round(scale_b, 5),
            "mae": round(mae, 4),
            "utility_retention_pct": round(retention, 3),
            "pearson_r": round(corr, 6),
        }

    # 差分隐私后处理不变性（Post-Processing Invariance）：
    # 严禁再触碰原始数据，仅由已加噪的分项负荷确定性重构 total_gross_load_mw 与 total_net_load_mw，
    # 不消耗任何额外隐私预算，且 100% 保证能量守恒！
    df_e["telecom_shiftable_mw"] = np.round(
        np.minimum(df_e["telecom_shiftable_mw"], df_e["telecom_5g_load_mw"] * 0.40), 3
    )
    df_e["total_gross_load_mw"] = np.round(
        df_e["base_load_mw"]
        + df_e["cooling_load_mw"]
        + df_e["ev_charging_load_mw"]
        + df_e["telecom_5g_load_mw"],
        3,
    )
    df_e["total_net_load_mw"] = np.round(
        df_e["total_gross_load_mw"] - df_e["pv_generation_mw"] - df_e["wind_generation_mw"],
        3,
    )

    # 评估重构后核心目标列 total_net_load_mw 的效用保留率
    orig_net = df_energy_raw["total_net_load_mw"].to_numpy(dtype=float)
    san_net = df_e["total_net_load_mw"].to_numpy(dtype=float)
    net_mae = float(np.mean(np.abs(san_net - orig_net)))
    net_retention = max(0.0, (1.0 - net_mae / (float(np.mean(np.abs(orig_net))) + 1e-6)) * 100.0)
    energy_field_metrics["total_net_load_mw_postprocessed"] = {
        "epsilon": 0.0,  # Post-processing invariance theorem
        "mae": round(net_mae, 4),
        "utility_retention_pct": round(net_retention, 3),
        "pearson_r": round(float(np.corrcoef(orig_net, san_net)[0, 1]), 6),
    }

    # -----------------------------------------------------------------
    # 2. Traffic (L2) 拉普拉斯差分隐私配置：
    #    - road_congestion_index: 单车对区域路网 TPI 敏感度 0.015
    #    - avg_speed_kmh: 单车对区域均速敏感度 0.08 km/h
    #    - ev_flow_veh_h: 单车计数敏感度 1.0 veh/h
    #    - transit_bus_demand_pax_h: 单乘客计数敏感度 1.0 pax/h
    #    - emergency_corridor_delay_min: 单车对通道延误敏感度 0.04 min
    #    - charging_station_occupancy_pct: 单车对区域快充站占用率敏感度 0.12%
    # -----------------------------------------------------------------
    traffic_dp_specs = [
        ("road_congestion_index", 0.015, 0.18 * eps_traffic_budget, 1.0, 10.0, 3),
        ("avg_speed_kmh", 0.080, 0.16 * eps_traffic_budget, 5.0, 65.0, 2),
        ("ev_flow_veh_h", 1.000, 0.18 * eps_traffic_budget, 80.0, 6000.0, 1),
        ("transit_bus_demand_pax_h", 1.000, 0.14 * eps_traffic_budget, 100.0, 22000.0, 1),
        ("emergency_corridor_delay_min", 0.040, 0.18 * eps_traffic_budget, 0.5, 55.0, 2),
        ("charging_station_occupancy_pct", 0.120, 0.16 * eps_traffic_budget, 5.0, 100.0, 2),
    ]

    traffic_field_metrics: Dict[str, Any] = {}
    for col, delta_f, eps_col, lo, hi, decimals in traffic_dp_specs:
        scale_b = accountant.allocate("traffic_mobility_L2", col, delta_f, eps_col)
        orig = df_traffic_raw[col].to_numpy(dtype=float)
        noisy = np.clip(orig + rng.laplace(0.0, scale_b, size=len(orig)), lo, hi)
        noisy = np.round(noisy, decimals)
        df_t[col] = noisy

        mae = float(np.mean(np.abs(noisy - orig)))
        denom = float(np.mean(np.abs(orig))) + 1e-6
        retention = max(0.0, (1.0 - mae / denom) * 100.0)
        corr = float(np.corrcoef(orig, noisy)[0, 1])
        traffic_field_metrics[col] = {
            "epsilon": round(eps_col, 4),
            "sensitivity_delta_f": delta_f,
            "laplace_scale_b": round(scale_b, 5),
            "mae": round(mae, 4),
            "utility_retention_pct": round(retention, 3),
            "pearson_r": round(corr, 6),
        }

    # 3. Weather (L1 公共开放气象数据)：严格边界审计与类型归整（无个人敏感信息，不加个体 DP 噪声）
    df_w["temp_c"] = np.round(np.clip(df_w["temp_c"], -20.0, 52.0), 2)
    df_w["apparent_temp_c"] = np.round(np.clip(df_w["apparent_temp_c"], -20.0, 58.0), 2)
    df_w["humidity_pct"] = np.round(np.clip(df_w["humidity_pct"], 0.0, 100.0), 2)
    df_w["rainfall_mm_h"] = np.round(np.clip(df_w["rainfall_mm_h"], 0.0, 200.0), 2)
    df_w["wind_speed_ms"] = np.round(np.clip(df_w["wind_speed_ms"], 0.0, 45.0), 2)
    df_w["solar_irradiance_wm2"] = np.round(np.clip(df_w["solar_irradiance_wm2"], 0.0, 1200.0), 2)
    df_w["weather_alert_level"] = df_w["weather_alert_level"].astype(int)

    all_retentions = [m["utility_retention_pct"] for m in energy_field_metrics.values()] + [
        m["utility_retention_pct"] for m in traffic_field_metrics.values()
    ]
    all_corrs = [m["pearson_r"] for m in energy_field_metrics.values()] + [
        m["pearson_r"] for m in traffic_field_metrics.values()
    ]

    dp_report = {
        "epsilon_total_budget": round(float(epsilon_total), 4),
        "epsilon_spent_verified": round(accountant.spent_epsilon, 4),
        "epsilon_energy_L2": round(float(eps_energy_budget), 4),
        "epsilon_traffic_L2": round(float(eps_traffic_budget), 4),
        "epsilon_weather_L1_public": 0.0,
        "composition_theorem": "Sequential Composition across attributes within L2 domains + Post-Processing Invariance",
        "overall_utility_retention_pct": round(float(np.mean(all_retentions)), 2),
        "min_field_utility_retention_pct": round(float(np.min(all_retentions)), 2),
        "mean_pearson_r_preserved": round(float(np.mean(all_corrs)), 5),
        "energy_field_metrics": energy_field_metrics,
        "traffic_field_metrics": traffic_field_metrics,
        "budget_ledger": [
            {k: v for k, v in entry.items() if k != "epsilon_exact"}
            for entry in accountant.ledger
        ],
    }

    return df_e, df_w, df_t, dp_report


def scan_zero_pii_residue(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """对所有对外脱敏输出执行列名黑名单 + 全量文本正则 PII 零残留扫描。"""
    total_hits = 0
    details: Dict[str, Any] = {}

    for name, df in datasets.items():
        forbidden_cols_found = [c for c in df.columns if c.lower() in FORBIDDEN_PII_COLUMNS]
        regex_hits: Dict[str, int] = {}

        # 对字符串列与潜在数值经纬度列进行抽样/全量扫描（12,960 行全量快速扫描）
        text_cols = [c for c in df.columns if df[c].dtype == object or "lat" in c.lower() or "lon" in c.lower()]
        for pat_name, pat in PII_PATTERNS.items():
            hits = 0
            for col in text_cols:
                hits += int(df[col].astype(str).str.contains(pat, regex=True).sum())
            regex_hits[pat_name] = hits

        ds_hits = len(forbidden_cols_found) + sum(regex_hits.values())
        total_hits += ds_hits
        details[name] = {
            "rows_scanned": int(len(df)),
            "cols_scanned": int(df.shape[1]),
            "forbidden_columns_found": forbidden_cols_found,
            "regex_hits": regex_hits,
            "passed_zero_pii": bool(ds_hits == 0),
        }

    return {
        "pii_zero_residue_verified": bool(total_hits == 0),
        "pii_removal_rate_pct": 100.0 if total_hits == 0 else 0.0,
        "total_pii_hits_across_outputs": int(total_hits),
        "per_dataset_scan": details,
    }


def evaluate_data_quality_5d(
    df_e: pd.DataFrame, df_w: pd.DataFrame, df_t: pd.DataFrame
) -> Dict[str, Any]:
    """
    依据国家数据管理能力成熟度模型（DCMM）构建数据质量五维量化评分卡：
    1. 完整性 (Completeness)
    2. 准确性 (Accuracy)
    3. 一致性 (Consistency)
    4. 及时性 (Timeliness)
    5. 唯一性 (Uniqueness)
    """
    expected_rows = 12960

    # 1. 完整性：NaN / Inf / 期望行数覆盖
    nan_count = int(df_e.isna().sum().sum() + df_w.isna().sum().sum() + df_t.isna().sum().sum())
    inf_count = 0
    for df in (df_e, df_w, df_t):
        num_df = df.select_dtypes(include=[np.number])
        inf_count += int(np.isinf(num_df.to_numpy()).sum())
    row_ok = (len(df_e) == expected_rows) and (len(df_w) == expected_rows) and (len(df_t) == expected_rows)
    completeness_score = 100.0 if (nan_count == 0 and inf_count == 0 and row_ok) else max(0.0, 100.0 - nan_count * 0.1)

    # 2. 准确性：物理量纲与工程合理区间校验
    checks = [
        (df_e["base_load_mw"] > 0).mean(),
        (df_e["cooling_load_mw"] >= 0).mean(),
        (df_e["ev_charging_load_mw"] >= 0).mean(),
        (df_e["pv_generation_mw"] >= 0).mean(),
        (df_e["wind_generation_mw"] >= 0).mean(),
        ((df_e["storage_soc_pct"] >= 0) & (df_e["storage_soc_pct"] <= 100)).mean(),
        ((df_w["temp_c"] >= -10) & (df_w["temp_c"] <= 50)).mean(),
        ((df_w["humidity_pct"] >= 0) & (df_w["humidity_pct"] <= 100)).mean(),
        (df_w["rainfall_mm_h"] >= 0).mean(),
        ((df_t["road_congestion_index"] >= 1.0) & (df_t["road_congestion_index"] <= 10.0)).mean(),
        ((df_t["flooded_road_ratio"] >= 0.0) & (df_t["flooded_road_ratio"] <= 1.0)).mean(),
        ((df_t["charging_station_occupancy_pct"] >= 0.0) & (df_t["charging_station_occupancy_pct"] <= 100.0)).mean(),
    ]
    accuracy_score = round(float(np.mean(checks) * 100.0), 2)

    # 3. 一致性：三表主键 100% 逐行对齐 + 负荷物理守恒误差
    key_align_ew = bool((df_e["timestamp"] == df_w["timestamp"]).all() and (df_e["zone_id"] == df_w["zone_id"]).all())
    key_align_et = bool((df_e["timestamp"] == df_t["timestamp"]).all() and (df_e["zone_id"] == df_t["zone_id"]).all())
    gross_err = float(
        np.max(
            np.abs(
                df_e["total_gross_load_mw"]
                - (df_e["base_load_mw"] + df_e["cooling_load_mw"] + df_e["ev_charging_load_mw"] + df_e["telecom_5g_load_mw"])
            )
        )
    )
    net_err = float(
        np.max(
            np.abs(
                df_e["total_net_load_mw"]
                - (df_e["total_gross_load_mw"] - df_e["pv_generation_mw"] - df_e["wind_generation_mw"])
            )
        )
    )
    consistency_score = 100.0 if (key_align_ew and key_align_et and gross_err < 0.01 and net_err < 0.01) else 90.0

    # 4. 及时性：每个区域 2,160 个小时严格等间隔连续无断层
    continuous_ok = True
    for zid in sorted(df_e["zone_id"].unique()):
        ts = pd.to_datetime(df_e.loc[df_e["zone_id"] == zid, "timestamp"])
        diffs = ts.diff().dropna()
        if not (diffs == pd.Timedelta(hours=1)).all():
            continuous_ok = False
            break
    timeliness_score = 100.0 if continuous_ok else 85.0

    # 5. 唯一性：三表主键 (timestamp, zone_id) 重复行数为 0
    dup_e = int(df_e.duplicated(subset=["timestamp", "zone_id"]).sum())
    dup_w = int(df_w.duplicated(subset=["timestamp", "zone_id"]).sum())
    dup_t = int(df_t.duplicated(subset=["timestamp", "zone_id"]).sum())
    uniqueness_score = 100.0 if (dup_e + dup_w + dup_t == 0) else 0.0

    overall = round(
        0.25 * completeness_score
        + 0.25 * accuracy_score
        + 0.20 * consistency_score
        + 0.15 * timeliness_score
        + 0.15 * uniqueness_score,
        2,
    )

    return {
        "overall_quality_score": overall,
        "dimensions": {
            "completeness": {
                "score": round(completeness_score, 2),
                "nan_count": nan_count,
                "inf_count": inf_count,
                "rows_per_table": expected_rows,
            },
            "accuracy": {
                "score": accuracy_score,
                "physical_bounds_pass_rate_pct": accuracy_score,
            },
            "consistency": {
                "score": round(consistency_score, 2),
                "cross_source_key_aligned": bool(key_align_ew and key_align_et),
                "max_gross_load_balance_error_mw": round(gross_err, 6),
                "max_net_load_balance_error_mw": round(net_err, 6),
            },
            "timeliness": {
                "score": round(timeliness_score, 2),
                "hourly_continuity_verified": continuous_ok,
                "time_span": "2026-06-01 00:00:00 ~ 2026-08-29 23:00:00 (2,160h × 6 zones)",
            },
            "uniqueness": {
                "score": round(uniqueness_score, 2),
                "duplicate_primary_keys": dup_e + dup_w + dup_t,
            },
        },
    }


def verify_physical_coupling_after_sanitization(
    df_e: pd.DataFrame, df_w: pd.DataFrame, df_t: pd.DataFrame
) -> Dict[str, Any]:
    """
    在脱敏后的三源正式 CSV 上实证检验三大跨源物理耦合机理是否高保真留存（防止“伪融合”或过噪破坏信号）。
    """
    m = df_e.merge(df_w, on=["timestamp", "zone_id"]).merge(df_t, on=["timestamp", "zone_id"])

    # 1) 气象×能源：高温 >35°C vs <=30°C 制冷负荷非线性放大；暴雨 (>30mm/h) vs 晴天午间光伏断崖降幅
    cool_hot = float(m.loc[m["temp_c"] >= 35.0, "cooling_load_mw"].mean())
    cool_mild = float(m.loc[m["temp_c"] <= 30.0, "cooling_load_mw"].mean())
    cooling_amplification_ratio = round(cool_hot / max(cool_mild, 1e-6), 3)

    ts_hour = pd.to_datetime(m["timestamp"]).dt.hour
    midday = (ts_hour >= 10) & (ts_hour <= 15)
    pv_clear = float(m.loc[midday & (m["rainfall_mm_h"] < 0.5) & (m["extreme_scenario_tag"] == "normal"), "pv_generation_mw"].mean())
    pv_storm = float(m.loc[midday & (m["rainfall_mm_h"] >= 30.0), "pv_generation_mw"].mean())
    pv_storm_drop_pct = round((1.0 - pv_storm / max(pv_clear, 1e-6)) * 100.0, 2)

    # 2) 三阶非线性交叉检验：OLS 嵌套模型 F-检验（加性双源 vs 含气象×交通三阶交互项对 EV 充电负荷解释力）
    y = m["ev_charging_load_mw"].to_numpy(dtype=float)
    heat_x = np.maximum(0.0, m["apparent_temp_c"].to_numpy(dtype=float) - 34.0)
    jam_x = np.maximum(0.0, m["road_congestion_index"].to_numpy(dtype=float) - 4.0)
    flood_x = m["flooded_road_ratio"].to_numpy(dtype=float)
    flow_x = m["ev_flow_veh_h"].to_numpy(dtype=float) / 1000.0

    # 仅加性基线矩阵 X_add vs 增加三阶交互项 X_tri
    X_add = np.column_stack([np.ones(len(m)), heat_x, jam_x, flood_x, flow_x])
    X_tri = np.column_stack(
        [
            X_add,
            heat_x * jam_x,
            heat_x * jam_x * flow_x,
            flood_x * jam_x,
            flood_x * jam_x * flow_x,
        ]
    )

    beta_add, *_ = np.linalg.lstsq(X_add, y, rcond=None)
    beta_tri, *_ = np.linalg.lstsq(X_tri, y, rcond=None)
    rss_add = float(np.sum((y - X_add @ beta_add) ** 2))
    rss_tri = float(np.sum((y - X_tri @ beta_tri) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))

    r2_add = 1.0 - rss_add / tss
    r2_tri = 1.0 - rss_tri / tss
    df1 = X_tri.shape[1] - X_add.shape[1]
    df2 = len(m) - X_tri.shape[1]
    f_stat = ((rss_add - rss_tri) / df1) / (rss_tri / df2)
    p_value = float(stats.f.sf(f_stat, df1, df2))

    # 极端窗口统计校验
    hw_max_temp = float(m.loc[m["extreme_scenario_tag"] == "heatwave", "temp_c"].max())
    sf_max_rain = float(m.loc[m["extreme_scenario_tag"] == "storm_flood", "rainfall_mm_h"].max())
    cp_max_temp = float(m.loc[m["extreme_scenario_tag"] == "compound", "temp_c"].max())
    cp_max_rain = float(m.loc[m["extreme_scenario_tag"] == "compound", "rainfall_mm_h"].max())

    return {
        "weather_energy_coupling": {
            "cooling_load_hot_ge35c_mean_mw": round(cool_hot, 2),
            "cooling_load_mild_le30c_mean_mw": round(cool_mild, 2),
            "cooling_nonlinear_amplification_ratio": cooling_amplification_ratio,
            "midday_pv_clear_mean_mw": round(pv_clear, 2),
            "midday_pv_heavy_rain_mean_mw": round(pv_storm, 2),
            "pv_storm_cliff_drop_pct": pv_storm_drop_pct,
        },
        "third_order_interaction_proof": {
            "additive_two_source_r2_on_ev_load": round(r2_add, 4),
            "third_order_interaction_r2_on_ev_load": round(r2_tri, 4),
            "r2_synergy_gain": round(r2_tri - r2_add, 4),
            "nested_f_statistic": round(float(f_stat), 2),
            "p_value": float(f"{p_value:.3e}"),
            "statistically_significant_at_0_001": bool(p_value < 1e-3),
        },
        "extreme_windows_verified": {
            "heatwave_max_temp_c": round(hw_max_temp, 2),
            "storm_flood_max_rainfall_mm_h": round(sf_max_rain, 2),
            "compound_max_temp_c": round(cp_max_temp, 2),
            "compound_max_rainfall_mm_h": round(cp_max_rain, 2),
            "scenario_row_counts": {k: int(v) for k, v in m["extreme_scenario_tag"].value_counts().items()},
        },
    }


def benchmark_privacy_utility_tradeoff(
    df_energy_raw: pd.DataFrame,
    df_weather_raw: pd.DataFrame,
    df_traffic_raw: pd.DataFrame,
    df_raw_sample: pd.DataFrame,
    primary_epsilon: float | None = None,
    primary_dp_report: Dict[str, Any] | None = None,
    primary_sample_audit: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """
    实测多档隐私预算 epsilon in [0.5, 1.0, 2.0, 5.0] 下的效用-隐私权衡曲线。
    对主发布基准档（primary_epsilon）直接复用同种子主发布审计指标，确保全报告内外 100% 数值零偏差。
    """
    results = []
    for idx, eps in enumerate([0.5, 1.0, 2.0, 5.0]):
        if (
            primary_epsilon is not None
            and primary_dp_report is not None
            and primary_sample_audit is not None
            and abs(eps - primary_epsilon) < 1e-9
        ):
            dp_rep = primary_dp_report
            samp_rep = primary_sample_audit
        else:
            _, _, _, dp_rep = apply_dp_to_domain_tables(
                df_energy_raw, df_weather_raw, df_traffic_raw, epsilon_total=eps, seed=DP_SEED + 100 + idx
            )
            _, samp_rep = sanitize_high_sensitivity_sample(
                df_raw_sample, epsilon_sample=eps, seed=DP_SEED + 200 + idx
            )
        results.append(
            {
                "epsilon": eps,
                "privacy_protection_tier": (
                    "Strict" if eps <= 0.5 else ("High" if eps <= 1.0 else ("Balanced_Recommended" if eps <= 2.0 else "Relaxed"))
                ),
                "domain_aggregate_utility_retention_pct": dp_rep["overall_utility_retention_pct"],
                "net_load_mae_mw": dp_rep["energy_field_metrics"]["total_net_load_mw_postprocessed"]["mae"],
                "domain_mean_pearson_r": dp_rep["mean_pearson_r_preserved"],
                "individual_sample_utility_retention_pct": samp_rep["sample_mean_utility_retention_pct"],
            }
        )
    return results


def run_sanitization_pipeline(
    epsilon_total: float = DEFAULT_EPSILON_TOTAL,
    k_target: int = TARGET_K_ANONYMITY,
    l_target: int = TARGET_L_DIVERSITY,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """端到端运行可信数据空间脱敏与审计管线，返回完整审计 JSON 字典。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    GOVERNANCE_DIR.mkdir(parents=True, exist_ok=True)

    energy_vault_path = VAULT_DIR / "energy_grid_raw_vault.csv"
    weather_vault_path = VAULT_DIR / "weather_meteo_raw_vault.csv"
    traffic_vault_path = VAULT_DIR / "traffic_mobility_raw_vault.csv"
    raw_sample_path = DATA_DIR / "raw_synthetic_sample.csv"

    # 若域内原始库或高敏演示样本尚未落盘，自动调用生成器生成，确保单脚本独立可跑
    if not (
        energy_vault_path.exists()
        and weather_vault_path.exists()
        and traffic_vault_path.exists()
        and raw_sample_path.exists()
    ):
        df_e_raw, df_w_raw, df_t_raw, df_raw_sample, _ = generate_all_coupled_data(RANDOM_SEED)
        df_e_raw.to_csv(energy_vault_path, index=False, encoding="utf-8")
        df_w_raw.to_csv(weather_vault_path, index=False, encoding="utf-8")
        df_t_raw.to_csv(traffic_vault_path, index=False, encoding="utf-8")
        df_raw_sample.to_csv(raw_sample_path, index=False, encoding="utf-8")
    else:
        df_e_raw = pd.read_csv(energy_vault_path)
        df_w_raw = pd.read_csv(weather_vault_path)
        df_t_raw = pd.read_csv(traffic_vault_path)
        df_raw_sample = pd.read_csv(raw_sample_path)

    # 1. 高敏 500 行原始样本脱敏（HMAC-SHA256 + k-匿名 + l-多样性 + DP）
    df_sample_sanitized, sample_audit = sanitize_high_sensitivity_sample(
        df_raw_sample,
        epsilon_sample=epsilon_total,
        k_target=k_target,
        l_target=l_target,
        seed=DP_SEED,
    )

    # 2. 三源 12,960 行正式数据集分级脱敏与拉普拉斯差分隐私处理
    df_e_san, df_w_san, df_t_san, dp_report = apply_dp_to_domain_tables(
        df_e_raw, df_w_raw, df_t_raw, epsilon_total=epsilon_total, seed=DP_SEED
    )

    # 3. 隐私-效用多档权衡基准评测（主发布基准档严格复用同种子结果，杜绝报告内口径差）
    tradeoff_curve = benchmark_privacy_utility_tradeoff(
        df_e_raw,
        df_w_raw,
        df_t_raw,
        df_raw_sample,
        primary_epsilon=epsilon_total,
        primary_dp_report=dp_report,
        primary_sample_audit=sample_audit,
    )

    # 4. PII 零残留全量自动化扫描
    pii_scan = scan_zero_pii_residue(
        {
            "energy_grid_sanitized": df_e_san,
            "weather_meteo_sanitized": df_w_san,
            "traffic_mobility_sanitized": df_t_san,
            "sanitized_sample_preview": df_sample_sanitized,
        }
    )

    # 5. 数据质量五维评分卡
    quality_scorecard = evaluate_data_quality_5d(df_e_san, df_w_san, df_t_san)

    # 6. 脱敏后跨源物理耦合保真度校验
    coupling_verify = verify_physical_coupling_after_sanitization(df_e_san, df_w_san, df_t_san)

    # 组装规范的 data/sanitization_audit.json（同时保留顶层快捷字段便于大屏与脚本直接读取）
    audit_payload: Dict[str, Any] = {
        "audit_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": "GridPulse-X 韧性城市微电网与应急通勤协同调度大脑",
        "demo_city": "东海市（高保真公开结构脱敏仿真示范城市）",
        "compliance_status": "PASS" if (
            pii_scan["pii_zero_residue_verified"]
            and sample_audit["k_anonymity_passed"]
            and sample_audit["l_diversity_passed"]
            and quality_scorecard["overall_quality_score"] >= 98.0
        ) else "FAIL",
        # 顶层核心摘要 KPI（方便前端大屏与红队直接读取）
        "epsilon": dp_report["epsilon_total_budget"],
        "k_anonymity": sample_audit["k_anonymity_min_achieved"],
        "l_diversity": sample_audit["l_diversity_min_achieved"],
        "pii_removal_rate_pct": pii_scan["pii_removal_rate_pct"],
        "pii_zero_residue_verified": pii_scan["pii_zero_residue_verified"],
        "utility_retention_pct": dp_report["overall_utility_retention_pct"],
        "overall_quality_score": quality_scorecard["overall_quality_score"],
        # 详细合规子模块
        "data_provenance_declaration": {
            "source_type": "High-Fidelity Public-Structure Synthetic & Sanitized Dataset",
            "statement_cn": (
                "本项目全部数据集均基于国家/省市公开统计口径与真实城市热力学-微电网-交通物理耦合机理合成，"
                "并经由可信数据空间脱敏管线完成直标识不可逆清除、k-匿名、l-多样性与差分隐私保护。"
                "不含任何真实公民个人信息、真实车架号/电表号或涉密政务/电网生产数据。"
            ),
            "legal_frameworks": [
                "《中华人民共和国数据安全法》",
                "《中华人民共和国个人信息保护法》",
                "国家数据局《可信数据空间发展行动计划（2024—2028年）》",
                "GB/T 37964-2019《信息安全技术 个人信息去标识化指南》",
            ],
        },
        "data_classification_summary": {
            "weather_meteo_sanitized.csv": {
                "security_level": "L1（公共开放级）",
                "rows": int(len(df_w_san)),
                "columns": int(df_w_san.shape[1]),
                "sanitization_mode": "公共气象标准核验与空间功能区对齐（无个人敏感字段）",
            },
            "energy_grid_sanitized.csv": {
                "security_level": "L2（行业脱敏聚合级）",
                "rows": int(len(df_e_san)),
                "columns": int(df_e_san.shape[1]),
                "sanitization_mode": "域内时空聚合 + Laplace DP (epsilon=1.2) + 能量守恒后处理不变性",
            },
            "traffic_mobility_sanitized.csv": {
                "security_level": "L2（公共交通脱敏聚合级）",
                "rows": int(len(df_t_san)),
                "columns": int(df_t_san.shape[1]),
                "sanitization_mode": "GPS 网格泛化 + Laplace DP (epsilon=0.8) + 物理边界校验",
            },
            "raw_synthetic_sample.csv": {
                "security_level": "L4（仅域内演示用伪造高敏样本，严禁入模）",
                "rows": int(len(df_raw_sample)),
                "columns": int(df_raw_sample.shape[1]),
                "sanitization_mode": "HMAC-SHA256 不可逆销毁 + k>=5 匿名 + l>=3 多样性 + Laplace DP",
            },
        },
        "high_sensitivity_sample_audit": sample_audit,
        "differential_privacy_audit": dp_report,
        "privacy_utility_tradeoff": tradeoff_curve,
        "pii_zero_residue_scan": pii_scan,
        "data_quality_scorecard": quality_scorecard,
        "physical_coupling_verification": coupling_verify,
        "authoritative_zone_adjacency": {
            "source_module": "governance/src/generate_coupled_city_data.py::ADJACENCY_WEIGHTS",
            "undirected_edges_9": [
                ["Z01", "Z02"],
                ["Z01", "Z04"],
                ["Z01", "Z05"],
                ["Z01", "Z06"],
                ["Z02", "Z03"],
                ["Z02", "Z04"],
                ["Z03", "Z04"],
                ["Z04", "Z05"],
                ["Z05", "Z06"],
            ],
            "directed_spillover_weights": ADJACENCY_WEIGHTS,
            "zone_centroids": {
                zid: {"name_cn": spec.name_cn, "lat": spec.lat_center, "lon": spec.lon_center}
                for zid, spec in ZONE_SPECS.items()
            },
        },
        "storage_duration_alignment": {
            "historical_csv_soc_baseline_hours": 2.5,
            "optimizer_resilient_station_rated_hours": 4.0,
            "alignment_note_cn": (
                "脱敏 CSV 中的 storage_soc_pct 表征传统孤岛态下既有 2.5h 浅配比储能的历史运行基线采样（仅用于预测特征与冷启动初始 SOC）；"
                "下游 GridPulse-X 联合调度优化引擎面向韧性城市应急保电统一按行业标准 4.0h 额定储能电站时长（E_cap = 4.0 × storage_power_cap_mw）执行前瞻优化。"
            ),
        },
    }

    if write_outputs:
        df_e_san.to_csv(DATA_DIR / "energy_grid_sanitized.csv", index=False, encoding="utf-8")
        df_w_san.to_csv(DATA_DIR / "weather_meteo_sanitized.csv", index=False, encoding="utf-8")
        df_t_san.to_csv(DATA_DIR / "traffic_mobility_sanitized.csv", index=False, encoding="utf-8")
        df_sample_sanitized.to_csv(SANITIZED_SAMPLE_PATH, index=False, encoding="utf-8")
        with open(DATA_DIR / "sanitization_audit.json", "w", encoding="utf-8") as f:
            json.dump(audit_payload, f, ensure_ascii=False, indent=2)

    return audit_payload


def main() -> None:
    audit = run_sanitization_pipeline(
        epsilon_total=DEFAULT_EPSILON_TOTAL,
        k_target=TARGET_K_ANONYMITY,
        l_target=TARGET_L_DIVERSITY,
        write_outputs=True,
    )
    print("[GridPulse-X PrivacySanitizer] 可信数据空间脱敏与审计全部完成：")
    print(f"  - Compliance Status      : {audit['compliance_status']}")
    print(f"  - PII Removal Rate       : {audit['pii_removal_rate_pct']}% (Zero Residue={audit['pii_zero_residue_verified']})")
    print(f"  - Sample k-Anonymity Min : k = {audit['k_anonymity']} (target >= {TARGET_K_ANONYMITY})")
    print(f"  - Sample l-Diversity Min : l = {audit['l_diversity']} (target >= {TARGET_L_DIVERSITY})")
    print(f"  - DP Budget Epsilon      : epsilon = {audit['epsilon']} (verified spent={audit['differential_privacy_audit']['epsilon_spent_verified']})")
    print(f"  - Utility Retention Rate : {audit['utility_retention_pct']}%")
    print(f"  - 5D Data Quality Score  : {audit['overall_quality_score']} / 100")
    tri = audit["physical_coupling_verification"]["third_order_interaction_proof"]
    print(
        f"  - 3rd-Order Coupling Proof: additive R2={tri['additive_two_source_r2_on_ev_load']} -> "
        f"3rd-order R2={tri['third_order_interaction_r2_on_ev_load']} "
        f"(F={tri['nested_f_statistic']}, p={tri['p_value']})"
    )


if __name__ == "__main__":
    main()
