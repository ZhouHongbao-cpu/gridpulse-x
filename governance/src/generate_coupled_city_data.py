#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GridPulse-X 城市热力学-微电网-交通三源物理耦合数据生成器
====================================================================
功能说明：
1. 严格遵循 CONTRACT.md 冻结契约，面向示范城市“东海市”6 大典型功能区（Z01-Z06），
   生成 2026-06-01 00:00:00 至 2026-08-29 23:00:00（90 天 × 24 小时 = 2,160 小时，
   共 12,960 条时空观测记录）的高保真公开结构三源仿真数据。
2. 真实编码三大物理耦合机理：
   - 气象 × 能源：高温 >35°C 制冷非线性跃升、光伏板温效率折损、暴雨光伏断崖（65%-85%）与强风切机；
   - 交通 × 能源：路网拥堵与电动流推升快充站占用率、排队溢出与移动储能 V2G 调节潜力；
   - 气象 × 交通 × 能源三阶交叉（超加性乘数核心）：
     (a) 酷热高温 × 拥堵蠕行 × 电动流 -> 车载空调单位公里电耗暴涨 -> 恐慌性集中抢充与配变过载；
     (b) 暴雨内涝积水 × 拥堵绕行 × 充电孤岛化 -> 低洼桩停运、公交/急救滞留、区域净负荷与延误双爆发；
     (c) 跨功能区空间邻接溢出效应（相邻区域内涝/满载引发车流与充电负荷跨区转移）。
3. 同步生成 500 行仿真高敏原始样本 data/raw_synthetic_sample.csv（全部标识均为程序随机伪造，
   仅用于脱敏管线演示输入与合规审计，绝不进入下游模型训练）。

合规声明：
本脚本所有数据均基于公开统计规律与物理耦合模型合成，不包含任何真实个人隐私或涉密企业信息。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# =====================================================================
# 全局常量与路径配置（严格锁定随机种子以实现 100% 比特级可复现）
# =====================================================================
RANDOM_SEED = 20260601
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
VAULT_DIR = PROJECT_ROOT / "governance" / "raw_domain_vault"

START_TIME = "2026-06-01 00:00:00"
NUM_DAYS = 90
HOURS_PER_DAY = 24
TOTAL_HOURS = NUM_DAYS * HOURS_PER_DAY  # 2160


@dataclass(frozen=True)
class ZoneSpec:
    """东海市典型功能区物理与拓扑画像参数。"""

    zone_id: str
    name_cn: str
    name_en: str
    lat_center: float
    lon_center: float
    uhi_delta_c: float            # 城市热岛效应温差 (°C)
    rain_factor: float            # 局地降雨微气候系数
    drainage_cap_mm_h: float      # 排水管网承载阈值 (mm/h)
    base_load_mean_mw: float      # 基础刚性负荷均值 (MW)
    cooling_scale_mw: float       # 空调制冷装机系数 (MW)
    ev_scale: float               # 电动交通规模系数
    bus_scale: float              # 公交客流规模系数
    telecom_base_mw: float        # 5G 与算力基站基准负荷 (MW)
    pv_cap_mw: float              # 分布式光伏装机容量 (MW)
    wind_cap_mw: float            # 分布式/近郊风电装机容量 (MW)
    storage_power_cap_mw: float   # 储能额定功率上限 (MW)
    grid_capacity_mw: float       # 配变安全供电红线容量 (MW)
    v2g_potential_scale: float    # V2G 双向放电潜力系数
    congestion_base: float        # 基础路网拥堵指数
    free_flow_speed_kmh: float    # 自由流车速 (km/h)
    emergency_sensitivity: float  # 应急通道延误敏感系数


ZONE_SPECS: Dict[str, ZoneSpec] = {
    "Z01": ZoneSpec(
        zone_id="Z01",
        name_cn="中央商务核",
        name_en="CBD-Core",
        lat_center=31.2304,
        lon_center=121.4737,
        uhi_delta_c=1.8,
        rain_factor=1.02,
        drainage_cap_mm_h=28.0,
        base_load_mean_mw=50.0,
        cooling_scale_mw=26.0,
        ev_scale=1.35,
        bus_scale=1.25,
        telecom_base_mw=11.5,
        pv_cap_mw=18.0,
        wind_cap_mw=4.0,
        storage_power_cap_mw=14.0,
        grid_capacity_mw=122.0,
        v2g_potential_scale=1.05,
        congestion_base=2.6,
        free_flow_speed_kmh=46.0,
        emergency_sensitivity=1.15,
    ),
    "Z02": ZoneSpec(
        zone_id="Z02",
        name_cn="高新科创园",
        name_en="Tech-Park",
        lat_center=31.2055,
        lon_center=121.5920,
        uhi_delta_c=1.1,
        rain_factor=0.98,
        drainage_cap_mm_h=32.0,
        base_load_mean_mw=46.0,
        cooling_scale_mw=21.0,
        ev_scale=1.25,
        bus_scale=0.95,
        telecom_base_mw=18.5,
        pv_cap_mw=28.0,
        wind_cap_mw=8.0,
        storage_power_cap_mw=16.0,
        grid_capacity_mw=114.0,
        v2g_potential_scale=1.15,
        congestion_base=2.2,
        free_flow_speed_kmh=52.0,
        emergency_sensitivity=0.95,
    ),
    "Z03": ZoneSpec(
        zone_id="Z03",
        name_cn="东郊工业微网区",
        name_en="Ind-East",
        lat_center=31.2580,
        lon_center=121.6450,
        uhi_delta_c=1.5,
        rain_factor=1.00,
        drainage_cap_mm_h=30.0,
        base_load_mean_mw=66.0,
        cooling_scale_mw=17.0,
        ev_scale=0.95,
        bus_scale=0.65,
        telecom_base_mw=8.2,
        pv_cap_mw=24.0,
        wind_cap_mw=16.0,
        storage_power_cap_mw=26.0,
        grid_capacity_mw=126.0,
        v2g_potential_scale=0.80,
        congestion_base=2.0,
        free_flow_speed_kmh=56.0,
        emergency_sensitivity=0.90,
    ),
    "Z04": ZoneSpec(
        zone_id="Z04",
        name_cn="滨江生态居住区",
        name_en="Res-River",
        lat_center=31.1860,
        lon_center=121.4880,
        uhi_delta_c=-0.6,
        rain_factor=1.12,
        drainage_cap_mm_h=20.0,
        base_load_mean_mw=37.0,
        cooling_scale_mw=22.0,
        ev_scale=1.15,
        bus_scale=1.05,
        telecom_base_mw=7.5,
        pv_cap_mw=14.0,
        wind_cap_mw=10.0,
        storage_power_cap_mw=12.0,
        grid_capacity_mw=90.0,
        v2g_potential_scale=1.55,
        congestion_base=2.4,
        free_flow_speed_kmh=50.0,
        emergency_sensitivity=1.35,
    ),
    "Z05": ZoneSpec(
        zone_id="Z05",
        name_cn="综合交通枢纽站",
        name_en="Hub-South",
        lat_center=31.1540,
        lon_center=121.4250,
        uhi_delta_c=1.2,
        rain_factor=1.08,
        drainage_cap_mm_h=22.0,
        base_load_mean_mw=40.0,
        cooling_scale_mw=19.0,
        ev_scale=1.45,
        bus_scale=1.70,
        telecom_base_mw=10.8,
        pv_cap_mw=16.0,
        wind_cap_mw=6.0,
        storage_power_cap_mw=14.0,
        grid_capacity_mw=102.0,
        v2g_potential_scale=1.20,
        congestion_base=2.8,
        free_flow_speed_kmh=48.0,
        emergency_sensitivity=1.45,
    ),
    "Z06": ZoneSpec(
        zone_id="Z06",
        name_cn="西山应急医疗与民生保障区",
        name_en="Med-West",
        lat_center=31.2180,
        lon_center=121.3720,
        uhi_delta_c=-0.9,
        rain_factor=1.04,
        drainage_cap_mm_h=25.0,
        base_load_mean_mw=36.0,
        cooling_scale_mw=16.0,
        ev_scale=0.85,
        bus_scale=1.15,
        telecom_base_mw=8.8,
        pv_cap_mw=12.0,
        wind_cap_mw=10.0,
        storage_power_cap_mw=15.0,
        grid_capacity_mw=83.0,
        v2g_potential_scale=0.75,
        congestion_base=2.1,
        free_flow_speed_kmh=50.0,
        emergency_sensitivity=1.55,
    ),
}

ZONE_IDS = list(ZONE_SPECS.keys())

# 功能区邻接矩阵（定义城市主干道与配电网联络耦合关系，用于真实跨区交通/充电溢出）
ADJACENCY_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Z01": {"Z02": 0.35, "Z04": 0.35, "Z05": 0.15, "Z06": 0.15},
    "Z02": {"Z01": 0.40, "Z03": 0.40, "Z04": 0.20},
    "Z03": {"Z02": 0.65, "Z04": 0.35},
    "Z04": {"Z01": 0.35, "Z02": 0.20, "Z03": 0.15, "Z05": 0.30},
    "Z05": {"Z01": 0.25, "Z04": 0.45, "Z06": 0.30},
    "Z06": {"Z01": 0.40, "Z05": 0.60},
}


def classify_scenario(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """按 CONTRACT.md 冻结窗口生成精确情景标签。"""
    dates = timestamps.normalize()
    tags = np.full(len(timestamps), "normal", dtype=object)

    hw_mask = (dates >= pd.Timestamp("2026-07-12")) & (dates <= pd.Timestamp("2026-07-17"))
    sf_mask = (dates >= pd.Timestamp("2026-08-03")) & (dates <= pd.Timestamp("2026-08-05"))
    cp_mask = (dates >= pd.Timestamp("2026-08-20")) & (dates <= pd.Timestamp("2026-08-23"))

    tags[hw_mask] = "heatwave"
    tags[sf_mask] = "storm_flood"
    tags[cp_mask] = "compound"
    return tags


def compute_apparent_temp(temp_c: np.ndarray, humidity_pct: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """
    基于澳大利亚气象局 Steadman 湿热-风寒综合体感温度公式计算 apparent_temp_c。
    """
    vapor_pressure = (humidity_pct / 100.0) * 6.105 * np.exp((17.27 * temp_c) / (237.7 + temp_c))
    at = temp_c + 0.33 * vapor_pressure - 0.70 * wind_ms - 4.00
    # 高温高湿热指数平滑强化
    hot_humid_boost = 0.045 * np.maximum(0.0, temp_c - 32.0) * np.maximum(0.0, humidity_pct - 55.0) / 10.0
    return at + hot_humid_boost


def wind_power_curve(wind_ms: np.ndarray, rated_cap_mw: float) -> np.ndarray:
    """真实风电机组三次方功率曲线：切入 3.0 m/s，额定 11.5 m/s，切出保护 17.5 m/s。"""
    v_in = 3.0
    v_rated = 11.5
    v_out = 17.5
    out = np.zeros_like(wind_ms, dtype=float)
    ramp_mask = (wind_ms >= v_in) & (wind_ms < v_rated)
    rated_mask = (wind_ms >= v_rated) & (wind_ms <= v_out)
    # 高风切出保护带平滑过渡（避免极端单点跳变，同时体现切机断崖）
    cutout_mask = (wind_ms > v_out) & (wind_ms <= 19.0)

    out[ramp_mask] = rated_cap_mw * ((wind_ms[ramp_mask] - v_in) / (v_rated - v_in)) ** 3
    out[rated_mask] = rated_cap_mw
    out[cutout_mask] = rated_cap_mw * np.maximum(0.05, 1.0 - 0.62 * (wind_ms[cutout_mask] - v_out))
    return out


def _diurnal_profile(hours: np.ndarray, zone_id: str, is_weekend: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成各功能区符合城市运行规律的昼夜基荷、交通出行与空调使用率曲线。"""
    h = hours.astype(float)
    # 早高峰 8:30，晚高峰 18:00
    morning_peak = np.exp(-0.5 * ((h - 8.5) / 1.7) ** 2)
    evening_peak = np.exp(-0.5 * ((h - 18.2) / 2.0) ** 2)
    midday_plateau = np.exp(-0.5 * ((h - 13.5) / 3.8) ** 2)
    night_res_peak = np.exp(-0.5 * ((h - 21.0) / 2.6) ** 2) + 0.35 * np.exp(-0.5 * ((h - 7.5) / 1.8) ** 2)

    wknd_work_factor = np.where(is_weekend, 0.78, 1.0)
    wknd_leisure_factor = np.where(is_weekend, 1.12, 1.0)

    if zone_id == "Z01":  # CBD 商办
        base_shape = (0.62 + 0.58 * midday_plateau + 0.25 * evening_peak) * wknd_work_factor + np.where(is_weekend, 0.16 * evening_peak, 0.0)
        traffic_shape = (0.30 + 0.92 * morning_peak * wknd_work_factor + 1.05 * evening_peak + 0.35 * midday_plateau)
        cool_occ = 0.42 + 0.75 * midday_plateau * wknd_work_factor + 0.32 * evening_peak
    elif zone_id == "Z02":  # 科创园
        base_shape = (0.72 + 0.45 * midday_plateau + 0.22 * evening_peak) * np.where(is_weekend, 0.86, 1.0)
        traffic_shape = (0.28 + 0.88 * morning_peak * wknd_work_factor + 0.95 * evening_peak * wknd_work_factor + 0.30 * midday_plateau)
        cool_occ = 0.55 + 0.60 * midday_plateau + 0.28 * evening_peak
    elif zone_id == "Z03":  # 工业区（三班倒较平滑）
        base_shape = (0.86 + 0.24 * midday_plateau + 0.08 * morning_peak) * np.where(is_weekend, 0.92, 1.0)
        traffic_shape = (0.38 + 0.62 * morning_peak + 0.55 * evening_peak + 0.48 * midday_plateau) * np.where(is_weekend, 0.85, 1.0)
        cool_occ = 0.62 + 0.42 * midday_plateau
    elif zone_id == "Z04":  # 滨江生态居住区
        base_shape = (0.58 + 0.56 * night_res_peak + 0.18 * midday_plateau) * wknd_leisure_factor
        traffic_shape = (0.25 + 0.86 * morning_peak * wknd_work_factor + 0.98 * evening_peak + 0.24 * midday_plateau * wknd_leisure_factor)
        cool_occ = 0.48 + 0.78 * night_res_peak + 0.25 * midday_plateau * wknd_leisure_factor
    elif zone_id == "Z05":  # 综合交通枢纽
        base_shape = 0.68 + 0.44 * midday_plateau + 0.38 * evening_peak + 0.25 * morning_peak
        traffic_shape = (0.42 + 0.85 * morning_peak + 1.02 * evening_peak + 0.55 * midday_plateau) * np.where(is_weekend, 1.06, 1.0)
        cool_occ = 0.60 + 0.52 * midday_plateau + 0.40 * evening_peak
    else:  # Z06 西山医院与民生保障（24h 刚性高基荷）
        base_shape = 0.84 + 0.28 * midday_plateau + 0.12 * morning_peak
        traffic_shape = (0.35 + 0.78 * morning_peak + 0.68 * evening_peak + 0.50 * midday_plateau) * np.where(is_weekend, 0.94, 1.0)
        cool_occ = 0.78 + 0.35 * midday_plateau + 0.18 * night_res_peak

    return base_shape, traffic_shape, cool_occ


def generate_all_coupled_data(seed: int = RANDOM_SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    核心生成引擎：产出三源域内物理耦合数据（各 12,960 行）+ 500 行高敏原始演示样本 + 物理耦合校验指标。
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(START_TIME, periods=TOTAL_HOURS, freq="1h")
    scenario_tags = classify_scenario(timestamps)

    t_idx = np.arange(TOTAL_HOURS, dtype=float)
    hours = np.asarray(timestamps.hour)
    day_of_period = t_idx / 24.0
    is_weekend = np.asarray(timestamps.dayofweek >= 5)

    # =================================================================
    # 第一步：生成城市级基础气象场（季节性 + 天气系统低频波动 + 极端事件）
    # =================================================================
    # 东海市夏季气温季节曲线（6月初 25°C -> 7月下旬-8月中旬 31.5°C -> 8月底 29°C）
    seasonal_temp = 26.5 + 5.2 * np.sin(np.pi * (day_of_period + 8.0) / 105.0)
    # 缓慢天气尺度气压/温度起伏（AR(1) 过程）
    synoptic_temp = np.zeros(TOTAL_HOURS)
    for t in range(1, TOTAL_HOURS):
        synoptic_temp[t] = 0.975 * synoptic_temp[t - 1] + rng.normal(0.0, 0.38)
    synoptic_temp = np.clip(synoptic_temp, -3.2, 3.6)

    # 日循环温度（14:30 最高，05:00 最低）
    diurnal_temp = 4.6 * np.sin(2.0 * np.pi * (hours - 8.5) / 24.0)

    city_temp = seasonal_temp + synoptic_temp + diurnal_temp
    city_rain = np.zeros(TOTAL_HOURS, dtype=float)
    city_wind = 3.2 + 1.3 * np.sin(2.0 * np.pi * (hours - 11.0) / 24.0) + rng.normal(0.0, 0.55, TOTAL_HOURS)
    city_wind = np.clip(city_wind, 0.9, 8.0)
    city_cloud = np.clip(0.24 + 0.16 * np.sin(2.0 * np.pi * day_of_period / 9.5) + rng.normal(0.0, 0.08, TOTAL_HOURS), 0.05, 0.72)

    # 常规期穿插夏季真实中小尺度事件（晴热日 + 午后对流雷阵雨），确保训练集具备真实物理耦合流形
    # 1) 常规期晴热波（6月21-23、7月3-5、7月26-28）：最高温 36-38.2°C
    warm_spells = [
        ("2026-06-21 00:00:00", "2026-06-23 23:00:00", 3.4),
        ("2026-07-03 00:00:00", "2026-07-05 23:00:00", 3.8),
        ("2026-07-26 00:00:00", "2026-07-28 23:00:00", 3.5),
    ]
    for s_ts, e_ts, boost in warm_spells:
        m = (timestamps >= pd.Timestamp(s_ts)) & (timestamps <= pd.Timestamp(e_ts))
        city_temp[m] += boost
        city_wind[m] = np.clip(city_wind[m] * 0.72, 0.8, 4.5)
        city_cloud[m] *= 0.45

    # 2) 常规期夏季对流阵雨与梅雨短时强降水（训练期内覆盖 25~62 mm/h 阵雨及局部短时积水，
    #    但持续时间短、未达特大暴雨内涝 75mm/h+ 持续红警标准，仍归属 normal，确保训练集覆盖水文-交通耦合流形）
    convective_showers = [
        ("2026-06-09 15:00:00", 6, 36.0),
        ("2026-06-17 16:00:00", 7, 54.0),
        ("2026-06-28 14:00:00", 7, 60.0),
        ("2026-07-07 17:00:00", 6, 48.0),
        ("2026-07-22 15:00:00", 7, 58.0),
        ("2026-07-30 16:00:00", 6, 50.0),
        ("2026-08-11 16:00:00", 6, 42.0),
        ("2026-08-16 15:00:00", 6, 34.0),
    ]
    for start_str, dur, peak_mm in convective_showers:
        idx0 = int((pd.Timestamp(start_str) - pd.Timestamp(START_TIME)).total_seconds() // 3600)
        for k in range(dur):
            if 0 <= idx0 + k < TOTAL_HOURS:
                bell = math.sin(math.pi * (k + 0.5) / dur) ** 1.25
                city_rain[idx0 + k] = max(city_rain[idx0 + k], peak_mm * bell)
                city_cloud[idx0 + k] = max(city_cloud[idx0 + k], 0.80 + 0.16 * bell)
                city_wind[idx0 + k] += 4.5 * bell
                city_temp[idx0 + k] -= 2.6 * bell

    # 3) 极端情景一：heatwave（2026-07-12 至 2026-07-17，持续副高控制，CBD 峰值 41.5-42.6°C，静风少云）
    hw_mask = scenario_tags == "heatwave"
    hw_indices = np.where(hw_mask)[0]
    hw_progress = np.linspace(0.0, 1.0, len(hw_indices))
    hw_envelope = 0.72 + 0.28 * np.sin(np.pi * hw_progress)
    city_temp[hw_indices] = (
        32.8 + 3.4 * hw_envelope + 3.8 * np.sin(2.0 * np.pi * (hours[hw_indices] - 8.8) / 24.0)
        + rng.normal(0.0, 0.30, len(hw_indices))
    )
    city_wind[hw_indices] = np.clip(1.45 + 0.60 * np.sin(2.0 * np.pi * (hours[hw_indices] - 12.0) / 24.0) + rng.normal(0.0, 0.22, len(hw_indices)), 0.7, 3.0)
    city_cloud[hw_indices] = np.clip(0.08 + rng.normal(0.0, 0.03, len(hw_indices)), 0.03, 0.18)
    city_rain[hw_indices] = 0.0

    # 4) 极端情景二：storm_flood（2026-08-03 至 2026-08-05，台风外围+特大暴雨，区域峰值 82-94mm/h）
    sf_mask = scenario_tags == "storm_flood"
    sf_indices = np.where(sf_mask)[0]
    sf_local_h = np.arange(len(sf_indices), dtype=float)
    sf_rain_profile = (
        10.0
        + 58.0 * np.exp(-0.5 * ((sf_local_h - 17.5) / 4.2) ** 2)
        + 67.0 * np.exp(-0.5 * ((sf_local_h - 40.0) / 5.0) ** 2)
        + 44.0 * np.exp(-0.5 * ((sf_local_h - 57.5) / 4.5) ** 2)
    )
    city_rain[sf_indices] = np.clip(sf_rain_profile + rng.normal(0.0, 1.8, len(sf_indices)), 4.0, 82.0)
    city_cloud[sf_indices] = np.clip(0.86 + 0.12 * (city_rain[sf_indices] / 80.0), 0.82, 0.99)
    city_wind[sf_indices] = np.clip(8.5 + 10.2 * (city_rain[sf_indices] / 80.0) + rng.normal(0.0, 0.8, len(sf_indices)), 6.0, 19.4)
    city_temp[sf_indices] = np.clip(27.5 - 2.0 * (city_rain[sf_indices] / 80.0) + 1.4 * np.sin(2.0 * np.pi * (hours[sf_indices] - 9.0) / 24.0) + rng.normal(0.0, 0.30, len(sf_indices)), 23.0, 30.2)

    # 5) 极端情景三：compound（2026-08-20 至 2026-08-23，前 40h 酷热 40.5-41.8°C -> 突发强对流暴雨 -> 反潮恢复）
    cp_mask = scenario_tags == "compound"
    cp_indices = np.where(cp_mask)[0]
    cp_h = np.arange(len(cp_indices), dtype=float)
    heat_phase = cp_h < 40
    storm_phase = (cp_h >= 40) & (cp_h < 74)
    rebound_phase = cp_h >= 74

    cp_temp = np.zeros(len(cp_indices))
    cp_rain = np.zeros(len(cp_indices))
    cp_wind = np.zeros(len(cp_indices))
    cp_cloud = np.zeros(len(cp_indices))

    # 阶段 A：高温桑拿高负荷（08-20 00:00 ~ 08-21 15:00，叠加 UHI 峰值约 41.2-42.0°C）
    cp_temp[heat_phase] = 33.8 + 4.1 * np.sin(2.0 * np.pi * (hours[cp_indices[heat_phase]] - 8.5) / 24.0) + 0.035 * cp_h[heat_phase] + rng.normal(0.0, 0.25, heat_phase.sum())
    cp_rain[heat_phase] = 0.0
    cp_wind[heat_phase] = np.clip(1.6 + rng.normal(0.0, 0.25, heat_phase.sum()), 0.8, 2.8)
    cp_cloud[heat_phase] = np.clip(0.14 + 0.008 * cp_h[heat_phase] + rng.normal(0.0, 0.03, heat_phase.sum()), 0.06, 0.45)

    # 阶段 B：强对流飑线爆发（08-21 16:00 晚高峰突袭 ~ 08-23 01:00）
    sh = cp_h[storm_phase] - 40.0
    cp_rain_s = (
        14.0
        + 61.0 * np.exp(-0.5 * ((sh - 3.5) / 3.0) ** 2)   # 晚高峰强爆发 ~75mm/h (叠加区系数达 84mm/h)
        + 56.0 * np.exp(-0.5 * ((sh - 20.5) / 4.2) ** 2)  # 午间光伏断崖暴雨
    )
    cp_rain[storm_phase] = np.clip(cp_rain_s + rng.normal(0.0, 1.8, storm_phase.sum()), 5.0, 80.0)
    cp_temp[storm_phase] = 28.4 + 7.8 * np.exp(-sh / 6.5) + rng.normal(0.0, 0.30, storm_phase.sum())
    cp_wind[storm_phase] = np.clip(9.0 + 9.8 * (cp_rain[storm_phase] / 80.0) + rng.normal(0.0, 0.8, storm_phase.sum()), 6.5, 19.2)
    cp_cloud[storm_phase] = np.clip(0.88 + 0.10 * (cp_rain[storm_phase] / 80.0), 0.84, 0.99)

    # 阶段 C：雨止反潮高温回升（08-23 02:00 ~ 23:00）
    rh = cp_h[rebound_phase] - 74.0
    cp_rain[rebound_phase] = np.clip(10.0 * np.exp(-rh / 4.0) + rng.normal(0.0, 0.8, rebound_phase.sum()), 0.0, 14.0)
    cp_temp[rebound_phase] = 31.2 + 4.8 * np.sin(2.0 * np.pi * (hours[cp_indices[rebound_phase]] - 8.5) / 24.0) + 0.14 * rh + rng.normal(0.0, 0.3, rebound_phase.sum())
    cp_wind[rebound_phase] = np.clip(3.0 + rng.normal(0.0, 0.5, rebound_phase.sum()), 1.5, 5.5)
    cp_cloud[rebound_phase] = np.clip(0.55 - 0.015 * rh + rng.normal(0.0, 0.05, rebound_phase.sum()), 0.18, 0.70)

    city_temp[cp_indices] = cp_temp
    city_rain[cp_indices] = cp_rain
    city_wind[cp_indices] = cp_wind
    city_cloud[cp_indices] = cp_cloud

    # 太阳天顶角晴空辐射基准（东海市北纬 ~31.2° 夏季）
    solar_elevation = np.maximum(0.0, np.sin(np.pi * (hours - 5.2) / 13.8))
    clear_sky_irradiance = 975.0 * (solar_elevation ** 1.18)

    # =================================================================
    # 第二步：分功能区生成气象、水文积水、交通路网（含跨区空间溢出）
    # =================================================================
    weather_by_zone: Dict[str, Dict[str, np.ndarray]] = {}
    traffic_by_zone: Dict[str, Dict[str, np.ndarray]] = {}

    for zid in ZONE_IDS:
        spec = ZONE_SPECS[zid]
        z_temp = city_temp + spec.uhi_delta_c + rng.normal(0.0, 0.28, TOTAL_HOURS)
        z_rain = np.clip(city_rain * spec.rain_factor * (1.0 + rng.normal(0.0, 0.05, TOTAL_HOURS)), 0.0, 105.0)
        z_rain[city_rain < 0.2] = 0.0
        z_wind = np.clip(city_wind * (0.92 + 0.16 * (spec.wind_cap_mw / 16.0)) + rng.normal(0.0, 0.25, TOTAL_HOURS), 0.5, 20.5)
        z_cloud = np.clip(city_cloud + rng.normal(0.0, 0.03, TOTAL_HOURS), 0.02, 0.99)

        # 相对湿度：与降雨正相关、与午后高温适度反相关，但在热浪和复合闷热期保持高湿
        z_humidity = (
            62.0
            - 1.05 * (z_temp - 29.0)
            + 26.0 * (1.0 - np.exp(-z_rain / 16.0))
            + 10.0 * z_cloud
            + rng.normal(0.0, 2.2, TOTAL_HOURS)
        )
        # 复合灾害前段高湿闷热特征
        z_humidity[cp_indices[heat_phase]] += 13.5
        z_humidity[hw_indices] += 6.5
        z_humidity = np.clip(z_humidity, 32.0, 98.5)

        z_apparent = compute_apparent_temp(z_temp, z_humidity, z_wind)

        # 太阳辐射（暴雨与厚云导致 68%-88% 断崖衰减）
        cloud_atten = 1.0 - 0.72 * (z_cloud ** 1.55)
        rain_atten = np.exp(-z_rain / 42.0)
        z_solar = clear_sky_irradiance * np.clip(cloud_atten * (0.45 + 0.55 * rain_atten), 0.10, 1.0)
        z_solar = np.where(clear_sky_irradiance <= 1.0, 0.0, np.clip(z_solar + rng.normal(0.0, 8.0, TOTAL_HOURS), 0.0, 1020.0))

        # 气象预警等级（0=无, 1=蓝, 2=黄, 3=橙, 4=红）严格按国标高温+暴雨+大风阈值
        alert = np.zeros(TOTAL_HOURS, dtype=int)
        alert = np.maximum(alert, np.where(z_temp >= 35.0, 1, 0))
        alert = np.maximum(alert, np.where(z_temp >= 37.0, 2, 0))
        alert = np.maximum(alert, np.where(z_temp >= 39.0, 3, 0))
        alert = np.maximum(alert, np.where(z_temp >= 40.5, 4, 0))
        alert = np.maximum(alert, np.where(z_rain >= 15.0, 2, 0))
        alert = np.maximum(alert, np.where(z_rain >= 35.0, 3, 0))
        alert = np.maximum(alert, np.where(z_rain >= 60.0, 4, 0))
        alert = np.maximum(alert, np.where(z_wind >= 15.0, 3, 0))

        weather_by_zone[zid] = {
            "temp_c": z_temp,
            "apparent_temp_c": z_apparent,
            "humidity_pct": z_humidity,
            "rainfall_mm_h": z_rain,
            "wind_speed_ms": z_wind,
            "solar_irradiance_wm2": z_solar,
            "weather_alert_level": alert,
            "extreme_scenario_tag": scenario_tags,
        }

        # -------------------------------------------------------------
        # 水文积水动力学模型：累积降雨 - 排水管网能力 -> 滞后积水与缓慢退水
        # -------------------------------------------------------------
        water_depth = np.zeros(TOTAL_HOURS, dtype=float)
        for t in range(TOTAL_HOURS):
            prev_depth = water_depth[t - 1] if t > 0 else 0.0
            inflow = max(0.0, z_rain[t] - 0.55 * spec.drainage_cap_mm_h)
            drainage = 0.24 * spec.drainage_cap_mm_h + 0.18 * prev_depth
            water_depth[t] = max(0.0, prev_depth * 0.84 + inflow - 0.55 * drainage)
        # 将积水当量映射为积水受阻路段比例 [0, 0.82]（严格防负数开幂警告）
        excess_water = np.maximum(0.0, water_depth - 1.5)
        flooded_ratio = np.where(
            water_depth < 1.5,
            0.0,
            0.82 * (1.0 - np.exp(-((excess_water) / 62.0) ** 1.15)),
        )
        flooded_ratio = np.clip(flooded_ratio, 0.0, 0.82)

        # -------------------------------------------------------------
        # 区域基础交通与出行生成（含独立于天气的真实城市交通波次与突发拥堵脉冲，
        # 打破气象与交通的完全共线性，使双源各自携带不可替代的信息并涌现三阶 Synergy）
        # -------------------------------------------------------------
        _, traffic_shape, _ = _diurnal_profile(hours, zid, is_weekend)
        # 真实城市外生交通事件脉冲（如展会、高铁集中到发、桥隧临时事故/施工、早晚潮汐随机强度）
        exo_traffic_pulse = np.zeros(TOTAL_HOURS, dtype=float)
        event_centers = rng.choice(np.arange(12, TOTAL_HOURS - 12), size=48, replace=False)
        for ec in event_centers:
            amp = rng.uniform(1.2, 3.1)
            width = rng.uniform(1.4, 2.8)
            lo_i = max(0, int(ec - 6))
            hi_i = min(TOTAL_HOURS, int(ec + 7))
            idx_win = np.arange(lo_i, hi_i)
            exo_traffic_pulse[idx_win] += amp * np.exp(-0.5 * ((idx_win - ec) / width) ** 2)
        exo_traffic_pulse = np.clip(exo_traffic_pulse, 0.0, 3.6)

        # 电动车辆流量（辆/小时）：含独立出行脉冲
        ev_flow_base = 1150.0 * spec.ev_scale * traffic_shape * (1.0 + 0.16 * exo_traffic_pulse + rng.normal(0.0, 0.06, TOTAL_HOURS))
        heat_mobility_mod = 1.0 + 0.08 * np.clip((z_apparent - 35.0) / 10.0, 0.0, 1.2)
        rain_mobility_mod = 1.0 + 0.12 * np.clip(z_rain / 50.0, 0.0, 1.0) - 0.14 * (flooded_ratio ** 1.3)
        ev_flow = np.clip(ev_flow_base * heat_mobility_mod * rain_mobility_mod, 140.0, 4800.0)

        # 路网拥堵指数 TPI (1.0 ~ 10.0)：受潮汐 + 独立外生拥堵事件 + 暴雨积水共同驱动
        tpi_raw = (
            spec.congestion_base * (0.40 + 0.88 * traffic_shape)
            + 0.78 * exo_traffic_pulse
            + 1.05 * np.clip(z_rain / 38.0, 0.0, 1.6)
            + 3.65 * (flooded_ratio ** 0.85)
            + 0.45 * np.clip((z_apparent - 36.0) / 8.0, 0.0, 1.2)
            + rng.normal(0.0, 0.30, TOTAL_HOURS)
        )
        tpi_local = np.clip(tpi_raw, 1.0, 9.85)

        # 电动公交客流需求（人次/小时）：暴雨/高温避暑显著推高枢纽与医院周边公交需求
        bus_pax = (
            2600.0
            * spec.bus_scale
            * (0.35 + 0.90 * traffic_shape)
            * (1.0 + 0.22 * np.clip((z_apparent - 34.0) / 10.0, 0.0, 1.2) + 0.42 * np.clip(z_rain / 55.0, 0.0, 1.3) + 0.35 * flooded_ratio)
            * (1.0 + rng.normal(0.0, 0.04, TOTAL_HOURS))
        )
        bus_pax = np.clip(bus_pax, 220.0, 18500.0)

        traffic_by_zone[zid] = {
            "tpi_local": tpi_local,
            "ev_flow_local": ev_flow,
            "bus_pax": bus_pax,
            "flooded_road_ratio": flooded_ratio,
        }

    # =================================================================
    # 第三步：跨区空间邻接溢出（拥堵外溢 + 内涝绕行车流转移）
    # =================================================================
    for zid in ZONE_IDS:
        spec = ZONE_SPECS[zid]
        w = weather_by_zone[zid]
        tr = traffic_by_zone[zid]

        nbr_flood = np.zeros(TOTAL_HOURS)
        nbr_tpi = np.zeros(TOTAL_HOURS)
        for nb_id, weight in ADJACENCY_WEIGHTS[zid].items():
            nbr_flood += weight * traffic_by_zone[nb_id]["flooded_road_ratio"]
            nbr_tpi += weight * traffic_by_zone[nb_id]["tpi_local"]

        # 邻区积水与极度拥堵导致绕行车流外溢进入本区
        spillover_tpi = 0.26 * np.maximum(0.0, nbr_tpi - 5.2) + 1.15 * nbr_flood
        tpi = np.clip(tr["tpi_local"] + spillover_tpi, 1.0, 9.95)

        # 绕行电动流叠加（邻区积水严重时，车辆向本区转移寻路/寻桩）
        detour_ev = tr["ev_flow_local"] * (1.0 + 0.24 * nbr_flood * (1.0 - 0.45 * tr["flooded_road_ratio"]))
        ev_flow = np.clip(detour_ev, 140.0, 5200.0)

        # 平均车速（Greenshields-修正道路阻抗物理关系）
        speed_factor = 1.0 / (1.0 + 0.22 * (tpi - 1.0) ** 1.22 + 1.45 * tr["flooded_road_ratio"])
        avg_speed = np.clip(spec.free_flow_speed_kmh * speed_factor + rng.normal(0.0, 0.65, TOTAL_HOURS), 6.2, spec.free_flow_speed_kmh)

        # 应急通道延误（分钟）：由本区拥堵、本区积水、降雨能见度及邻区溢出非线性共同驱动
        # 重点强化“暴雨积水 × 拥堵”与“高温高负荷拥堵”的双重交互延误
        flood_tpi_interaction = 18.5 * (tr["flooded_road_ratio"] ** 0.95) * np.clip((tpi - 3.0) / 5.5, 0.0, 1.6)
        heat_tpi_interaction = 3.6 * np.clip((w["apparent_temp_c"] - 35.0) / 10.0, 0.0, 1.5) * np.clip((tpi - 4.5) / 4.5, 0.0, 1.4)
        emerg_delay = spec.emergency_sensitivity * (
            1.2
            + 0.42 * np.maximum(0.0, tpi - 2.0) ** 1.38
            + 6.5 * tr["flooded_road_ratio"]
            + 2.8 * nbr_flood
            + flood_tpi_interaction
            + heat_tpi_interaction
            + rng.normal(0.0, 0.35, TOTAL_HOURS)
        )
        emerg_delay = np.clip(emerg_delay, 0.8, 48.0)

        # 公共快充站占用率（%）：显式编码三阶物理交互
        # 1) 基础电动流占比；2) 高温×拥堵空调能耗倍增触发续航恐慌抢充；3) 暴雨积水导致低洼桩离线引发剩余站孤岛满载
        flow_norm = ev_flow / (1650.0 * spec.ev_scale)
        heat_stress = np.clip((w["apparent_temp_c"] - 33.5) / 11.0, 0.0, 1.5)
        cong_stress = np.clip((tpi - 3.8) / 5.2, 0.0, 1.4)
        flood_stress = tr["flooded_road_ratio"] + 0.55 * nbr_flood

        occ_linear = (
            16.0
            + 33.0 * flow_norm
            + 9.0 * cong_stress
            + 7.0 * heat_stress
            + 26.0 * (heat_stress ** 1.25) * (cong_stress ** 1.25) * (0.6 + 0.6 * flow_norm)
            + 30.0 * (flood_stress ** 1.05) * (0.5 + 0.9 * cong_stress)
            + rng.normal(0.0, 1.8, TOTAL_HOURS)
        )
        # 保留物理饱和特性，但记录潜势用于排队论计算
        charging_occ = np.clip(occ_linear, 8.0, 99.6)

        tr["road_congestion_index"] = tpi
        tr["avg_speed_kmh"] = avg_speed
        tr["ev_flow_veh_h"] = ev_flow
        tr["emergency_corridor_delay_min"] = emerg_delay
        tr["charging_station_occupancy_pct"] = charging_occ
        tr["occ_pressure_latent"] = occ_linear  # 内部潜势（不落盘，用于精确计算排队车辆）
        tr["nbr_flood"] = nbr_flood
        tr["nbr_tpi"] = nbr_tpi

    # =================================================================
    # 第四步：生成能源微网数据（严格物理守恒 + 显著三阶非线性耦合）
    # =================================================================
    energy_records = []
    weather_records = []
    traffic_records = []

    # 用于内部验证三阶耦合统计强度的汇总表
    coupling_diag_rows = []

    for zid in ZONE_IDS:
        spec = ZONE_SPECS[zid]
        w = weather_by_zone[zid]
        tr = traffic_by_zone[zid]
        base_shape, traffic_shape, cool_occ = _diurnal_profile(hours, zid, is_weekend)

        # 1. 基础刚性负荷 (MW)
        base_load = spec.base_load_mean_mw * base_shape * (1.0 + rng.normal(0.0, 0.022, TOTAL_HOURS))
        base_load = np.clip(base_load, 10.0, spec.base_load_mean_mw * 1.45)

        # 2. 空调制冷负荷 (MW)：热力学滞后（建筑热惯性 = 0.6*T_t + 0.28*T_{t-1} + 0.12*T_{t-2}）
        temp_arr = w["temp_c"]
        t_lag1 = np.roll(temp_arr, 1)
        t_lag1[0] = temp_arr[0]
        t_lag2 = np.roll(temp_arr, 2)
        t_lag2[:2] = temp_arr[0]
        thermal_temp = 0.60 * temp_arr + 0.28 * t_lag1 + 0.12 * t_lag2

        # 气象×能源核心非线性：>22°C 启动基础商业/建筑制冷，>35°C 触发二次方非线性跃升 + 潜热除湿负荷
        cdd_lin = np.maximum(0.0, thermal_temp - 21.5)
        cdd_nonlin = np.maximum(0.0, thermal_temp - 34.5) ** 1.80
        latent_humid = 1.0 + 0.22 * np.clip((w["humidity_pct"] - 55.0) / 40.0, 0.0, 1.2)
        cooling_load = (
            spec.cooling_scale_mw
            * cool_occ
            * latent_humid
            * (0.045 * cdd_lin + 0.072 * cdd_nonlin)
            + rng.normal(0.0, 0.30, TOTAL_HOURS)
        )
        cooling_load = np.clip(cooling_load, 2.0, spec.cooling_scale_mw * 2.55)

        # 3. 电动汽车与公交充电负荷 (MW)：显式分解一阶 + 二阶 + 决定性三阶交叉项！
        tpi = tr["road_congestion_index"]
        ev_flow = tr["ev_flow_veh_h"]
        bus_pax = tr["bus_pax"]
        flooded = tr["flooded_road_ratio"]
        nbr_flood = tr["nbr_flood"]
        apparent = w["apparent_temp_c"]

        flow_ratio = ev_flow / 1400.0
        bus_ratio = bus_pax / 4500.0

        # 一阶基础充电负荷（含独立交通流驱动）
        ev_first_order = (3.4 + 4.8 * flow_ratio + 1.5 * bus_ratio) * (0.76 + 0.44 * np.exp(-0.5 * ((hours - 19.5) / 3.8) ** 2))

        # 二阶交通×能源项（外生拥堵脉冲推高快充负荷，使单源交通预测具备明确正增益）
        ev_traffic_2nd = 1.45 * np.maximum(0.0, tpi - 3.6) * (0.55 + 0.45 * flow_ratio)

        # 二阶气象×能源项（纯高温/纯降雨对电池温控的小幅基础影响）
        ev_weather_2nd = 0.20 * np.maximum(0.0, apparent - 33.0) + 0.04 * np.minimum(w["rainfall_mm_h"], 40.0)

        # ★ 三阶气象×交通×能源交叉项 A：酷热高温 × 严重拥堵 × 电动流 -> 车载空调电耗暴涨引发恐慌性抢充 ★
        heat_excess = np.maximum(0.0, apparent - 33.2) / 7.2
        jam_excess = np.maximum(0.0, tpi - 3.6) / 4.0
        tri_heat_jam_ev = 13.8 * spec.ev_scale * (heat_excess ** 1.32) * (jam_excess ** 1.32) * (0.55 + 0.55 * flow_ratio)

        # ★ 三阶气象×交通×能源交叉项 B：暴雨内涝积水 × 拥堵绕行 × 充电孤岛化叠加爆发 ★
        flood_excess = flooded + 0.45 * nbr_flood
        tri_flood_island_ev = 10.5 * (0.5 * spec.ev_scale + 0.5 * spec.bus_scale) * (flood_excess ** 1.05) * (0.35 + 1.05 * jam_excess) * (0.55 + 0.45 * bus_ratio)

        # 叠加微网充电负荷（保证无奇异负值且不触及生硬截断）
        ev_charging_load = (
            ev_first_order
            + ev_traffic_2nd
            + ev_weather_2nd
            + tri_heat_jam_ev
            + tri_flood_island_ev
            + rng.normal(0.0, 0.28, TOTAL_HOURS)
        )
        ev_charging_load = np.clip(ev_charging_load, 1.2, 46.0)

        # 4. 5G 基站与边缘算力负荷 (MW)：含高温散热 + 极端滞留通信爆发三阶项
        comm_traffic_factor = 0.78 + 0.34 * traffic_shape
        # 高温导致基站机房制冷能耗上升；暴雨/高温叠加拥堵导致滞留旅客高频导航/应急通信
        telecom_tri_surge = (
            0.14 * spec.telecom_base_mw * (heat_excess ** 1.2) * (jam_excess ** 1.1)
            + 0.28 * spec.telecom_base_mw * (flood_excess ** 0.95) * (0.4 + 0.8 * jam_excess)
        )
        telecom_5g_load = (
            spec.telecom_base_mw * comm_traffic_factor * (1.0 + 0.011 * np.maximum(0.0, temp_arr - 28.0))
            + telecom_tri_surge
            + rng.normal(0.0, 0.16, TOTAL_HOURS)
        )
        telecom_5g_load = np.clip(telecom_5g_load, spec.telecom_base_mw * 0.62, spec.telecom_base_mw * 1.95)

        # 5. 分布式光伏发电出力 (MW)：辐射 × 高温效率折损（热浪板温 >65°C 显著降效）
        t_cell = temp_arr + 0.028 * w["solar_irradiance_wm2"]
        pv_temp_eff = np.clip(1.0 - 0.0046 * np.maximum(0.0, t_cell - 25.0), 0.74, 1.0)
        pv_gen = spec.pv_cap_mw * (w["solar_irradiance_wm2"] / 1000.0) * pv_temp_eff * 0.94
        pv_gen = np.where(w["solar_irradiance_wm2"] <= 2.0, 0.0, np.clip(pv_gen + rng.normal(0.0, 0.12, TOTAL_HOURS), 0.0, spec.pv_cap_mw))

        # 6. 分布式/近郊风电出力 (MW)：含切入/额定/强风切出保护曲线
        wind_gen = wind_power_curve(w["wind_speed_ms"], spec.wind_cap_mw)
        wind_gen = np.clip(wind_gen + rng.normal(0.0, 0.10, TOTAL_HOURS), 0.0, spec.wind_cap_mw)

        # 7. 严格物理守恒：总毛负荷 & 总净负荷
        total_gross_load = base_load + cooling_load + ev_charging_load + telecom_5g_load
        total_net_load = total_gross_load - pv_gen - wind_gen

        # 8. 基线储能自然演化 SOC (%)（孤岛模式按固定分时电价盲充盲放：夜间 01-06 慢充、午晚峰 13-21 放，遇极端突变常提前耗尽）
        soc = np.zeros(TOTAL_HOURS, dtype=float)
        soc[0] = 62.0
        storage_energy_mwh = spec.storage_power_cap_mw * 2.5  # 2.5h 额定储能时长
        for t in range(1, TOTAL_HOURS):
            hr = hours[t]
            if 1 <= hr <= 6:
                delta_mw = 0.42 * spec.storage_power_cap_mw
            elif 13 <= hr <= 21:
                load_ratio = total_net_load[t] / spec.grid_capacity_mw
                discharge_frac = 0.28 if load_ratio < 0.88 else 0.72
                delta_mw = -discharge_frac * spec.storage_power_cap_mw
            elif 10 <= hr <= 12 and pv_gen[t] > 0.45 * spec.pv_cap_mw:
                delta_mw = 0.25 * spec.storage_power_cap_mw
            else:
                delta_mw = 0.0
            new_soc = soc[t - 1] + (delta_mw / storage_energy_mwh) * 100.0 + rng.normal(0.0, 0.4)
            soc[t] = float(np.clip(new_soc, 15.0, 92.0))

        # 9. 快充站实时排队等候车辆数 (辆)：排队论非线性拥塞模型
        occ_latent = tr["occ_pressure_latent"]
        queue_excess = np.maximum(0.0, occ_latent - 62.0)
        ev_queue = (
            0.35 * np.maximum(0.0, occ_latent - 42.0)
            + 0.048 * (queue_excess ** 1.92)
            + 12.0 * (flood_excess ** 1.1) * (0.5 + jam_excess)
            + rng.normal(0.0, 0.9, TOTAL_HOURS)
        )
        ev_queue = np.clip(np.round(ev_queue), 0.0, 120.0)

        # 10. 5G 基站可平移/潮汐休眠弹性负荷 (MW)
        # 在非极端语音呼救高峰可提供 20%-30% 弹性，Z06 医院保障区保守留余度（14%-20%）
        shift_ratio = 0.17 if zid == "Z06" else 0.27
        telecom_shiftable = telecom_5g_load * shift_ratio * (1.0 - 0.18 * np.clip(flood_excess, 0.0, 1.0))
        telecom_shiftable = np.clip(telecom_shiftable, 0.6, telecom_5g_load * 0.34)

        # 11. 可调度 V2G 双向放电/柔性引导潜力 (MW)
        # 停泊电动车群与可调度车流共同构成 V2G 潜力；居住区夜间大，商务/科创白天停泊大，枢纽全天稳定
        if zid == "Z04":
            park_factor = 0.55 + 0.75 * np.exp(-0.5 * ((hours - 21.5) / 4.0) ** 2)
        elif zid in ("Z01", "Z02"):
            park_factor = 0.45 + 0.70 * np.exp(-0.5 * ((hours - 13.5) / 4.2) ** 2) + 0.25 * np.exp(-0.5 * ((hours - 19.0) / 2.5) ** 2)
        else:
            park_factor = 0.60 + 0.38 * traffic_shape

        v2g_avail = (
            6.8 * spec.v2g_potential_scale * park_factor * (0.65 + 0.45 * flow_ratio)
            * (1.0 - 0.18 * flooded)  # 本区重度积水会轻微降低停泊接桩率，需跨区联动解锁
            + rng.normal(0.0, 0.25, TOTAL_HOURS)
        )
        v2g_avail = np.clip(v2g_avail, 1.5, 24.0)

        # 组装三源 DataFrame 片段
        ts_str = timestamps.strftime("%Y-%m-%d %H:%M:%S")
        z_col = np.full(TOTAL_HOURS, zid, dtype=object)

        energy_records.append(
            pd.DataFrame(
                {
                    "timestamp": ts_str,
                    "zone_id": z_col,
                    "base_load_mw": np.round(base_load, 3),
                    "cooling_load_mw": np.round(cooling_load, 3),
                    "ev_charging_load_mw": np.round(ev_charging_load, 3),
                    "telecom_5g_load_mw": np.round(telecom_5g_load, 3),
                    "pv_generation_mw": np.round(pv_gen, 3),
                    "wind_generation_mw": np.round(wind_gen, 3),
                    "storage_soc_pct": np.round(soc, 2),
                    "storage_power_cap_mw": np.full(TOTAL_HOURS, spec.storage_power_cap_mw),
                    "grid_capacity_mw": np.full(TOTAL_HOURS, spec.grid_capacity_mw),
                    "total_gross_load_mw": np.round(total_gross_load, 3),
                    "total_net_load_mw": np.round(total_net_load, 3),
                    "ev_queue_vehicles": ev_queue.astype(int),
                    "telecom_shiftable_mw": np.round(telecom_shiftable, 3),
                    "v2g_available_mw": np.round(v2g_avail, 3),
                }
            )
        )

        weather_records.append(
            pd.DataFrame(
                {
                    "timestamp": ts_str,
                    "zone_id": z_col,
                    "temp_c": np.round(w["temp_c"], 2),
                    "apparent_temp_c": np.round(w["apparent_temp_c"], 2),
                    "humidity_pct": np.round(w["humidity_pct"], 2),
                    "rainfall_mm_h": np.round(w["rainfall_mm_h"], 2),
                    "wind_speed_ms": np.round(w["wind_speed_ms"], 2),
                    "solar_irradiance_wm2": np.round(w["solar_irradiance_wm2"], 2),
                    "weather_alert_level": w["weather_alert_level"].astype(int),
                    "extreme_scenario_tag": w["extreme_scenario_tag"],
                }
            )
        )

        traffic_records.append(
            pd.DataFrame(
                {
                    "timestamp": ts_str,
                    "zone_id": z_col,
                    "road_congestion_index": np.round(tr["road_congestion_index"], 3),
                    "avg_speed_kmh": np.round(tr["avg_speed_kmh"], 2),
                    "ev_flow_veh_h": np.round(tr["ev_flow_veh_h"], 1),
                    "transit_bus_demand_pax_h": np.round(tr["bus_pax"], 1),
                    "flooded_road_ratio": np.round(tr["flooded_road_ratio"], 4),
                    "emergency_corridor_delay_min": np.round(tr["emergency_corridor_delay_min"], 2),
                    "charging_station_occupancy_pct": np.round(tr["charging_station_occupancy_pct"], 2),
                }
            )
        )

        coupling_diag_rows.append(
            pd.DataFrame(
                {
                    "scenario": scenario_tags,
                    "zone_id": z_col,
                    "tri_ev_mw": tri_heat_jam_ev + tri_flood_island_ev,
                    "tri_telecom_mw": telecom_tri_surge,
                    "ev_total_mw": ev_charging_load,
                    "net_load_mw": total_net_load,
                    "grid_cap_mw": spec.grid_capacity_mw,
                }
            )
        )

    # 统一按 (timestamp, zone_id) 升序排序，确保三表逐行对齐（共 12,960 行）
    df_energy = pd.concat(energy_records, ignore_index=True).sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    df_weather = pd.concat(weather_records, ignore_index=True).sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    df_traffic = pd.concat(traffic_records, ignore_index=True).sort_values(["timestamp", "zone_id"]).reset_index(drop=True)

    # 严格保证物理守恒在舍入后无误差漂移
    df_energy["total_gross_load_mw"] = np.round(
        df_energy["base_load_mw"]
        + df_energy["cooling_load_mw"]
        + df_energy["ev_charging_load_mw"]
        + df_energy["telecom_5g_load_mw"],
        3,
    )
    df_energy["total_net_load_mw"] = np.round(
        df_energy["total_gross_load_mw"]
        - df_energy["pv_generation_mw"]
        - df_energy["wind_generation_mw"],
        3,
    )

    # =================================================================
    # 第五步：生成 500 行仿真高敏原始样本（用于脱敏管线演示与合规测试）
    # =================================================================
    df_raw_sample = generate_raw_synthetic_sample(df_weather, df_traffic, rng=np.random.default_rng(seed + 99))

    # =================================================================
    # 第六步：物理耦合强度与过载风险自检诊断
    # =================================================================
    df_diag = pd.concat(coupling_diag_rows, ignore_index=True)
    diag_summary = {}
    for sc in ["normal", "heatwave", "storm_flood", "compound"]:
        sub = df_diag[df_diag["scenario"] == sc]
        overload_rate = float((sub["net_load_mw"] > sub["grid_cap_mw"]).mean() * 100.0)
        tri_share_ev = float((sub["tri_ev_mw"].sum() / max(sub["ev_total_mw"].sum(), 1e-6)) * 100.0)
        diag_summary[sc] = {
            "rows": int(len(sub)),
            "mean_tri_ev_mw": round(float(sub["tri_ev_mw"].mean()), 3),
            "max_tri_ev_mw": round(float(sub["tri_ev_mw"].max()), 3),
            "tri_share_of_ev_load_pct": round(tri_share_ev, 2),
            "mean_tri_telecom_mw": round(float(sub["tri_telecom_mw"].mean()), 3),
            "overload_zone_hours": int((sub["net_load_mw"] > sub["grid_cap_mw"]).sum()),
            "overload_rate_pct": round(overload_rate, 2),
        }

    return df_energy, df_weather, df_traffic, df_raw_sample, diag_summary


def generate_raw_synthetic_sample(
    df_weather: pd.DataFrame,
    df_traffic: pd.DataFrame,
    n_rows: int = 500,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """
    生成 500 行程序伪造的高敏个体级原始样本（data/raw_synthetic_sample.csv）。
    包含直接标识符（L4）、准标识符（L3）与敏感业务属性，仅用于验证脱敏管线的
    HMAC-SHA256 清除、k-匿名（k>=5）、l-多样性（l>=3）和差分隐私保护能力。
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED + 99)

    # 聚焦覆盖 4 个代表性日期（含常规与极端情景），使准标识时间分桶自然聚集且贴近真实充电/出行日志
    sample_dates = [
        "2026-06-15",
        "2026-07-15",  # heatwave
        "2026-08-04",  # storm_flood
        "2026-08-21",  # compound
    ]
    time_windows = ["08", "12", "18", "20"]  # 早/午/晚高峰与夜间补电
    vehicle_cats = ["Private_EV", "E_Taxi", "E_Bus", "E_Logistics"]
    trip_purposes = ["Commute", "Commercial", "Medical_Emergency", "Logistics", "Leisure"]
    tariff_tiers = ["Peak_Critical", "Valley_V2G", "Flat_Commercial", "Emergency_Priority"]

    # 为便于真实匹配当天区域气象与拥堵状态，先建索引字典
    w_idx = df_weather.set_index(["timestamp", "zone_id"])
    t_idx = df_traffic.set_index(["timestamp", "zone_id"])

    rows = []
    for i in range(n_rows):
        zid = ZONE_IDS[i % len(ZONE_IDS)]
        spec = ZONE_SPECS[zid]
        day_str = sample_dates[(i // len(ZONE_IDS)) % len(sample_dates)]
        hr_str = time_windows[int(rng.integers(0, len(time_windows)))]
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        exact_ts = f"{day_str} {hr_str}:{minute:02d}:{second:02d}"
        hour_ts = f"{day_str} {hr_str}:00:00"

        w_row = w_idx.loc[(hour_ts, zid)]
        t_row = t_idx.loc[(hour_ts, zid)]

        # 伪造直接标识符（全为虚构格式，不含任何真实公民或车辆信息）
        sim_user_id = f"SIM_USR_{100001 + i:06d}"
        sim_phone_raw = f"1990000{1000 + i:04d}"
        sim_vin = f"LSIM2026{zid}{100000 + i:06d}"
        sim_meter_no = f"MTR-DH-{zid}-{500001 + i:06d}"

        # 伪造高精度 GPS（中心坐标 ±0.015° 随机散布）
        gps_lat = round(spec.lat_center + float(rng.normal(0.0, 0.008)), 6)
        gps_lon = round(spec.lon_center + float(rng.normal(0.0, 0.009)), 6)

        v_cat = vehicle_cats[int(rng.integers(0, len(vehicle_cats)))]
        # 保证敏感业务属性具有充足的真实分布多样性
        purpose = trip_purposes[(i + int(rng.integers(0, 3))) % len(trip_purposes)]
        tariff = tariff_tiers[(i + int(rng.integers(0, 2))) % len(tariff_tiers)]

        # 单次充电电量与出行耗时受当日气象与拥堵耦合驱动
        temp_c = float(w_row["temp_c"])
        tpi = float(t_row["road_congestion_index"])
        flooded = float(t_row["flooded_road_ratio"])

        base_kwh = 58.0 if v_cat == "E_Bus" else (42.0 if v_cat == "E_Logistics" else 28.0)
        charging_kwh = round(
            float(
                np.clip(
                    base_kwh
                    + 0.65 * max(0.0, temp_c - 30.0)
                    + 1.35 * max(0.0, tpi - 4.0)
                    + rng.normal(0.0, 5.5),
                    8.5,
                    95.0,
                )
            ),
            2,
        )
        trip_duration_min = round(
            float(
                np.clip(
                    16.0
                    + 3.6 * tpi
                    + 28.0 * flooded
                    + rng.normal(0.0, 4.2),
                    8.0,
                    110.0,
                )
            ),
            1,
        )
        arrival_soc = round(float(np.clip(48.0 - 0.55 * max(0.0, temp_c - 28.0) - 2.1 * tpi + rng.normal(0.0, 6.0), 8.0, 72.0)), 1)

        rows.append(
            {
                "sim_user_id": sim_user_id,
                "sim_phone_raw": sim_phone_raw,
                "sim_vehicle_vin": sim_vin,
                "sim_meter_no": sim_meter_no,
                "sim_gps_lat": gps_lat,
                "sim_gps_lon": gps_lon,
                "timestamp": exact_ts,
                "zone_id": zid,
                "vehicle_category": v_cat,
                "trip_purpose_class": purpose,
                "tariff_tier": tariff,
                "charging_kwh": charging_kwh,
                "trip_duration_min": trip_duration_min,
                "battery_soc_arrival_pct": arrival_soc,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    df_energy, df_weather, df_traffic, df_raw_sample, diag_summary = generate_all_coupled_data(RANDOM_SEED)

    # 域内原始三源数据落盘至受控安全域目录（模拟“原始数据不出域”）
    df_energy.to_csv(VAULT_DIR / "energy_grid_raw_vault.csv", index=False, encoding="utf-8")
    df_weather.to_csv(VAULT_DIR / "weather_meteo_raw_vault.csv", index=False, encoding="utf-8")
    df_traffic.to_csv(VAULT_DIR / "traffic_mobility_raw_vault.csv", index=False, encoding="utf-8")

    # 500 行仿真高敏样本落盘至 data/raw_synthetic_sample.csv（脱敏管线演示输入）
    df_raw_sample.to_csv(DATA_DIR / "raw_synthetic_sample.csv", index=False, encoding="utf-8")

    # 保存物理耦合生成诊断报告至域内目录
    with open(VAULT_DIR / "physical_coupling_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": RANDOM_SEED,
                "total_rows_per_source": len(df_energy),
                "raw_sample_rows": len(df_raw_sample),
                "scenario_coupling_diagnostics": diag_summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("[GridPulse-X DataGen] 三源域内物理耦合仿真数据生成完成：")
    print(f"  - Energy Raw Vault : {len(df_energy)} rows, {df_energy.shape[1]} cols")
    print(f"  - Weather Raw Vault: {len(df_weather)} rows, {df_weather.shape[1]} cols")
    print(f"  - Traffic Raw Vault: {len(df_traffic)} rows, {df_traffic.shape[1]} cols")
    print(f"  - Raw Sample Demo  : {len(df_raw_sample)} rows -> {DATA_DIR / 'raw_synthetic_sample.csv'}")
    print("  - 情景三阶耦合与配变过载诊断：")
    for sc, info in diag_summary.items():
        print(
            f"    [{sc:11s}] rows={info['rows']:5d} | mean_tri_ev={info['mean_tri_ev_mw']:5.2f} MW "
            f"(占比 {info['tri_share_of_ev_load_pct']:5.2f}%) | overload_zone_hours={info['overload_zone_hours']:4d} "
            f"({info['overload_rate_pct']:5.2f}%)"
        )


if __name__ == "__main__":
    main()
