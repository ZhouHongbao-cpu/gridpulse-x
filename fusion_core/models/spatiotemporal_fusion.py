"""跨源时空融合预测引擎（GridPulse-X Spatiotemporal Fusion Forecaster）。

核心设计原则（零泄露、零模型容量混淆、100% 可复现）：
1. 严格零数据泄露：
   - 预测 t 时刻的 total_net_load_mw 时，所有能源侧动态观测严格采用 >= 1 小时滞后（shift(1) 及更早）；
   - 绝不使用 extreme_scenario_tag 等事后标签作为预测输入特征；
   - 严格按时间因果切分训练与样本外测试：
     * 主时间划分（Chronological Holdout）：2026-06-08 ~ 2026-08-02 训练，
       2026-08-03 ~ 2026-08-29（27 天，完整覆盖 storm_flood 与 compound 极端窗口及常规窗口）测试；
     * 热浪因果交叉评估（Causal Blocked Holdout）：2026-06-08 ~ 2026-07-10（留 24h 缓冲）训练，
       2026-07-12 ~ 2026-07-17（6 天 heatwave 完整窗口）样本外测试。
2. 四组严格同构模型架构（彻底消除模型容量混淆）：
   - 四组实验 Exp1~Exp4 采用完全一致的 HistGradientBoostingRegressor 架构、超参数与随机种子，
     唯一变量为可见数据源与对应的物理耦合/空间邻接特征：
     * Exp1_EnergyOnly: 仅历史能源遥测 + 时空基础特征
     * Exp2_EnergyWeather: 能源 + 气象 + 气象×能源显式物理交互（含标准光伏效率与风机功率曲线标幺特征）
     * Exp3_EnergyTraffic: 能源 + 交通 + 交通×能源显式物理交互
     * Exp4_GridPulseX_TriFusion: 能源×气象×交通三源全融合 + 三阶非线性跨源交互 + 东海市 6 区经纬度权威地理邻接溢出特征
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_SEED = 42

ZONE_IDS: List[str] = ["Z01", "Z02", "Z03", "Z04", "Z05", "Z06"]
ZONE_TO_IDX: Dict[str, int] = {z: i for i, z in enumerate(ZONE_IDS)}

# 与 governance/src/generate_coupled_city_data.py 100% 对齐的东海市 6 区经纬度权威地理邻接矩阵
ZONE_ADJACENCY: Dict[str, Dict[str, float]] = {
    "Z01": {"Z02": 0.35, "Z04": 0.35, "Z05": 0.15, "Z06": 0.15},
    "Z02": {"Z01": 0.40, "Z03": 0.40, "Z04": 0.20},
    "Z03": {"Z02": 0.65, "Z04": 0.35},
    "Z04": {"Z01": 0.35, "Z02": 0.20, "Z03": 0.15, "Z05": 0.30},
    "Z05": {"Z01": 0.25, "Z04": 0.45, "Z06": 0.30},
    "Z06": {"Z01": 0.40, "Z05": 0.60},
}

EXPERIMENTS: List[str] = [
    "Exp1_EnergyOnly",
    "Exp2_EnergyWeather",
    "Exp3_EnergyTraffic",
    "Exp4_GridPulseX_TriFusion",
]

ALERT_MAP: Dict[str, float] = {
    "none": 0.0,
    "normal": 0.0,
    "green": 0.0,
    "blue": 1.0,
    "yellow": 2.0,
    "orange": 3.0,
    "red": 4.0,
    "0": 0.0,
    "1": 1.0,
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
}


@dataclass
class ForecastBundle:
    """四组对照预测的样本外结果与指标汇总。"""

    eval_df: pd.DataFrame
    predictions: Dict[str, np.ndarray]
    metrics_by_exp: Dict[str, Dict[str, float]]
    scenario_mae_by_exp: Dict[str, Dict[str, float]]
    feature_counts: Dict[str, int]
    split_info: Dict[str, object]
    models_main: Dict[str, object]


def _encode_alert_level(series: pd.Series) -> pd.Series:
    """兼容数值型与字符串枚举型 weather_alert_level。"""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float).fillna(0.0)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(lambda v: ALERT_MAP.get(v, 0.0))
        .astype(float)
    )


def _standard_wind_curve_pu(wind_ms: np.ndarray) -> np.ndarray:
    """通用标准风电机组标幺功率曲线（切入 3.0 m/s、额定 11.5 m/s、切出 17.5 m/s，有界 [0, 1]）。"""
    v_in, v_rated, v_out = 3.0, 11.5, 17.5
    pu = np.zeros_like(wind_ms, dtype=float)
    ramp = (wind_ms >= v_in) & (wind_ms < v_rated)
    rated = (wind_ms >= v_rated) & (wind_ms <= v_out)
    pu[ramp] = ((wind_ms[ramp] - v_in) / (v_rated - v_in)) ** 3
    pu[rated] = 1.0
    return pu


def merge_three_sources(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    traffic_df: pd.DataFrame,
) -> pd.DataFrame:
    """按 (timestamp, zone_id) 严格内连接三源数据并按区域与时间排序。"""
    e = energy_df.copy()
    w = weather_df.copy()
    t = traffic_df.copy()
    for d in (e, w, t):
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        d["zone_id"] = d["zone_id"].astype(str).str.strip()

    merged = e.merge(w, on=["timestamp", "zone_id"], how="inner", validate="one_to_one")
    merged = merged.merge(t, on=["timestamp", "zone_id"], how="inner", validate="one_to_one")
    merged = merged.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
    return merged


def _compute_spatial_spillover(df: pd.DataFrame, col: str, new_col: str) -> pd.Series:
    """按东海市 6 区权威地理邻接矩阵计算每个时刻的邻接区域加权均值（无时间泄露）。"""
    piv = df.pivot(index="timestamp", columns="zone_id", values=col)
    out = pd.DataFrame(index=piv.index, columns=ZONE_IDS, dtype=float)
    for z in ZONE_IDS:
        acc = np.zeros(len(piv), dtype=float)
        for nbr, weight in ZONE_ADJACENCY[z].items():
            acc += weight * piv[nbr].to_numpy(dtype=float)
        out[z] = acc
    stacked = out.stack().rename(new_col).reset_index()
    stacked.columns = ["timestamp", "zone_id", new_col]
    key_df = df[["timestamp", "zone_id"]].merge(stacked, on=["timestamp", "zone_id"], how="left")
    return key_df[new_col]


def build_feature_tables(
    merged_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """构建全量严格无泄露的时空特征表并返回四组实验对应特征列清单。"""
    df = merged_df.sort_values(["zone_id", "timestamp"]).reset_index(drop=True).copy()

    # --- 1. 基础时间与空间静态属性（四组共享） ---
    df["zone_idx"] = df["zone_id"].map(ZONE_TO_IDX).astype(int)
    hour = df["timestamp"].dt.hour.astype(float)
    dow = df["timestamp"].dt.dayofweek.astype(float)
    df["hour"] = hour
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["dow"] = dow
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["is_weekend"] = (dow >= 5.0).astype(float)
    df["is_daytime"] = ((hour >= 7.0) & (hour <= 18.0)).astype(float)
    df["is_morning_peak"] = ((hour >= 7.0) & (hour <= 10.0)).astype(float)
    df["is_evening_peak"] = ((hour >= 17.0) & (hour <= 21.0)).astype(float)

    base_feats = [
        "zone_idx",
        "hour",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "is_daytime",
        "is_morning_peak",
        "is_evening_peak",
        "grid_capacity_mw",
        "storage_power_cap_mw",
    ]

    # --- 2. 能源侧严格滞后特征（shift >= 1，杜绝任何当期目标泄露） ---
    g = df.groupby("zone_id", sort=False)
    for lag in (1, 2, 3, 6, 12, 24, 48, 168):
        df[f"net_load_lag{lag}"] = g["total_net_load_mw"].shift(lag)

    df["net_load_diff1"] = df["net_load_lag1"] - df["net_load_lag2"]
    df["net_load_diff3"] = df["net_load_lag1"] - g["total_net_load_mw"].shift(4)
    df["net_load_diff24"] = df["net_load_lag1"] - g["total_net_load_mw"].shift(25)

    shifted_net = g["total_net_load_mw"].shift(1)
    df["net_load_roll_mean_6h"] = shifted_net.groupby(df["zone_id"]).transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )
    df["net_load_roll_std_6h"] = (
        shifted_net.groupby(df["zone_id"]).transform(lambda s: s.rolling(6, min_periods=2).std()).fillna(0.0)
    )
    df["net_load_roll_max_24h"] = shifted_net.groupby(df["zone_id"]).transform(
        lambda s: s.rolling(24, min_periods=1).max()
    )
    df["net_load_roll_min_24h"] = shifted_net.groupby(df["zone_id"]).transform(
        lambda s: s.rolling(24, min_periods=1).min()
    )
    df["net_load_ratio_cap_lag1"] = df["net_load_lag1"] / np.maximum(df["grid_capacity_mw"], 1.0)

    for col in (
        "base_load_mw",
        "cooling_load_mw",
        "ev_charging_load_mw",
        "telecom_5g_load_mw",
        "pv_generation_mw",
        "wind_generation_mw",
        "storage_soc_pct",
        "ev_queue_vehicles",
        "v2g_available_mw",
    ):
        df[f"{col}_lag1"] = g[col].shift(1)
    for col in ("cooling_load_mw", "ev_charging_load_mw", "pv_generation_mw", "total_gross_load_mw"):
        df[f"{col}_lag24"] = g[col].shift(24)

    energy_feats = base_feats + [
        "net_load_lag1",
        "net_load_lag2",
        "net_load_lag3",
        "net_load_lag6",
        "net_load_lag12",
        "net_load_lag24",
        "net_load_lag48",
        "net_load_lag168",
        "net_load_diff1",
        "net_load_diff3",
        "net_load_diff24",
        "net_load_roll_mean_6h",
        "net_load_roll_std_6h",
        "net_load_roll_max_24h",
        "net_load_roll_min_24h",
        "net_load_ratio_cap_lag1",
        "base_load_mw_lag1",
        "cooling_load_mw_lag1",
        "cooling_load_mw_lag24",
        "ev_charging_load_mw_lag1",
        "ev_charging_load_mw_lag24",
        "telecom_5g_load_mw_lag1",
        "pv_generation_mw_lag1",
        "pv_generation_mw_lag24",
        "wind_generation_mw_lag1",
        "storage_soc_pct_lag1",
        "ev_queue_vehicles_lag1",
        "v2g_available_mw_lag1",
        "total_gross_load_mw_lag24",
    ]

    # --- 3. 气象外生与能源×气象交互特征（Exp2, Exp4） ---
    df["alert_level_num"] = _encode_alert_level(df["weather_alert_level"])
    df["temp_lag1"] = g["temp_c"].shift(1)
    df["temp_lag3"] = g["temp_c"].shift(3)
    df["temp_diff3h"] = df["temp_c"] - df["temp_lag3"]
    df["temp_roll_max_6h"] = g["temp_c"].transform(lambda s: s.rolling(6, min_periods=1).max())
    df["temp_roll_mean_24h"] = g["temp_c"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    df["rain_lag1"] = g["rainfall_mm_h"].shift(1)
    df["rain_roll_sum_3h"] = g["rainfall_mm_h"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["rain_roll_sum_6h"] = g["rainfall_mm_h"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    df["solar_lag1"] = g["solar_irradiance_wm2"].shift(1)
    df["solar_lag24"] = g["solar_irradiance_wm2"].shift(24)
    df["solar_drop_1h"] = np.maximum(df["solar_lag1"] - df["solar_irradiance_wm2"], 0.0)
    df["solar_drop_24h"] = np.maximum(df["solar_lag24"] - df["solar_irradiance_wm2"], 0.0)

    # 气象 × 能源显式物理交互（含标准光伏温度折损与标准风电标幺功率曲线）
    df["cdd_26"] = np.maximum(df["temp_c"] - 26.0, 0.0)
    df["cdd_35_sq"] = np.maximum(df["temp_c"] - 35.0, 0.0) ** 2
    df["apparent_excess_33"] = np.maximum(df["apparent_temp_c"] - 33.0, 0.0)
    df["heat_humidity_idx"] = df["cdd_26"] * (df["humidity_pct"] / 100.0)
    t_cell = df["temp_c"] + 0.028 * df["solar_irradiance_wm2"]
    df["pv_irradiance_pu"] = (df["solar_irradiance_wm2"] / 1000.0) * np.clip(
        1.0 - 0.0046 * np.maximum(t_cell - 25.0, 0.0), 0.72, 1.0
    )
    df["wind_curve_pu"] = _standard_wind_curve_pu(df["wind_speed_ms"].to_numpy(dtype=float))
    df["wind_pu_diff1"] = df["wind_curve_pu"] - g["wind_curve_pu"].shift(1).fillna(0.0)
    df["rain_x_pv_lag24"] = df["rainfall_mm_h"] * df["pv_generation_mw_lag24"]
    df["solar_cliff_x_pv_lag24"] = (df["solar_drop_24h"] / 1000.0) * df["pv_generation_mw_lag24"]
    df["cooling_lag1_x_temp_diff"] = df["cooling_load_mw_lag1"] * df["temp_diff3h"]
    df["alert_x_net_load_lag1"] = df["alert_level_num"] * df["net_load_lag1"]

    weather_feats = [
        "temp_c",
        "apparent_temp_c",
        "humidity_pct",
        "rainfall_mm_h",
        "wind_speed_ms",
        "solar_irradiance_wm2",
        "alert_level_num",
        "temp_lag1",
        "temp_diff3h",
        "temp_roll_max_6h",
        "temp_roll_mean_24h",
        "rain_lag1",
        "rain_roll_sum_3h",
        "rain_roll_sum_6h",
        "solar_lag1",
        "solar_drop_1h",
        "solar_drop_24h",
        "cdd_26",
        "cdd_35_sq",
        "apparent_excess_33",
        "heat_humidity_idx",
        "pv_irradiance_pu",
        "wind_curve_pu",
        "wind_pu_diff1",
        "rain_x_pv_lag24",
        "solar_cliff_x_pv_lag24",
        "cooling_lag1_x_temp_diff",
        "alert_x_net_load_lag1",
    ]

    # --- 4. 交通外生与能源×交通交互特征（Exp3, Exp4） ---
    df["cong_lag1"] = g["road_congestion_index"].shift(1)
    df["cong_diff1"] = df["road_congestion_index"] - df["cong_lag1"]
    df["cong_roll_mean_3h"] = g["road_congestion_index"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["ev_flow_lag1"] = g["ev_flow_veh_h"].shift(1)
    df["ev_flow_roll_mean_3h"] = g["ev_flow_veh_h"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["flood_lag1"] = g["flooded_road_ratio"].shift(1)
    df["flood_roll_max_3h"] = g["flooded_road_ratio"].transform(lambda s: s.rolling(3, min_periods=1).max())
    df["occ_lag1"] = g["charging_station_occupancy_pct"].shift(1)
    df["occ_roll_mean_3h"] = g["charging_station_occupancy_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["delay_lag1"] = g["emergency_corridor_delay_min"].shift(1)

    # 交通 × 能源显式物理交互
    df["ev_flow_x_occ"] = df["ev_flow_veh_h"] * (df["charging_station_occupancy_pct"] / 100.0)
    df["cong_x_ev_flow"] = df["road_congestion_index"] * df["ev_flow_veh_h"] / np.maximum(df["avg_speed_kmh"], 5.0)
    df["flood_x_ev_queue_lag1"] = df["flooded_road_ratio"] * df["ev_queue_vehicles_lag1"]
    df["occ_x_ev_load_lag1"] = (df["charging_station_occupancy_pct"] / 100.0) * df["ev_charging_load_mw_lag1"]
    df["transit_x_cong"] = df["transit_bus_demand_pax_h"] * df["road_congestion_index"]

    traffic_feats = [
        "road_congestion_index",
        "avg_speed_kmh",
        "ev_flow_veh_h",
        "transit_bus_demand_pax_h",
        "flooded_road_ratio",
        "charging_station_occupancy_pct",
        "cong_lag1",
        "cong_diff1",
        "cong_roll_mean_3h",
        "ev_flow_lag1",
        "ev_flow_roll_mean_3h",
        "flood_lag1",
        "flood_roll_max_3h",
        "occ_lag1",
        "occ_roll_mean_3h",
        "delay_lag1",
        "ev_flow_x_occ",
        "cong_x_ev_flow",
        "flood_x_ev_queue_lag1",
        "occ_x_ev_load_lag1",
        "transit_x_cong",
    ]

    # --- 5. 三源高阶非线性交互与权威地理空间邻接溢出特征（仅 Exp4） ---
    df["tri_heat_cong_ev"] = (
        np.maximum(df["apparent_temp_c"] - 32.0, 0.0)
        * df["road_congestion_index"]
        * df["ev_flow_veh_h"]
        / 1000.0
    )
    df["tri_cdd35_occ_load"] = (
        df["cdd_35_sq"]
        * (df["charging_station_occupancy_pct"] / 100.0)
        * df["net_load_ratio_cap_lag1"]
    )
    df["tri_flood_rain_ev"] = (
        df["flooded_road_ratio"]
        * (1.0 + df["rain_roll_sum_3h"] / 20.0)
        * (df["ev_flow_veh_h"] / 100.0)
    )
    df["tri_flood_solar_cliff_ev"] = (
        df["flooded_road_ratio"]
        * (df["solar_drop_24h"] / 1000.0)
        * (df["charging_station_occupancy_pct"] / 100.0)
    )
    df["tri_alert_flood_cong"] = (
        (1.0 + df["alert_level_num"])
        * (1.0 + 4.0 * df["flooded_road_ratio"])
        * df["road_congestion_index"]
    )
    df["tri_heat_rain_transit"] = (
        (df["cdd_26"] + 0.4 * df["rainfall_mm_h"])
        * (df["transit_bus_demand_pax_h"] / 1000.0)
    )
    df["tri_ev_anxiety_index"] = (
        np.maximum(df["temp_c"] - 30.0, 0.0)
        * (df["road_congestion_index"] / np.maximum(df["avg_speed_kmh"], 5.0))
        * (df["charging_station_occupancy_pct"] / 100.0)
    )
    df["tri_storm_wind_flood_ev"] = (
        df["wind_curve_pu"] * df["flooded_road_ratio"] * (df["ev_flow_veh_h"] / 100.0)
    )

    # 空间邻接溢出（所有能源侧指标用 lag1，交通/气象用当期可观测量，无未来泄露）
    df["nbr_net_load_lag1_mean"] = _compute_spatial_spillover(df, "net_load_lag1", "nbr_net_load_lag1_mean")
    df["nbr_load_ratio_lag1_mean"] = _compute_spatial_spillover(
        df, "net_load_ratio_cap_lag1", "nbr_load_ratio_lag1_mean"
    )
    df["nbr_congestion_mean"] = _compute_spatial_spillover(df, "road_congestion_index", "nbr_congestion_mean")
    df["nbr_flood_mean"] = _compute_spatial_spillover(df, "flooded_road_ratio", "nbr_flood_mean")
    df["nbr_ev_flow_mean"] = _compute_spatial_spillover(df, "ev_flow_veh_h", "nbr_ev_flow_mean")
    df["nbr_occ_mean"] = _compute_spatial_spillover(df, "charging_station_occupancy_pct", "nbr_occ_mean")
    df["diff_cong_vs_nbr"] = df["road_congestion_index"] - df["nbr_congestion_mean"]
    df["diff_flood_vs_nbr"] = df["flooded_road_ratio"] - df["nbr_flood_mean"]
    df["tri_nbr_spillover_pressure"] = (
        df["nbr_flood_mean"] * (df["nbr_ev_flow_mean"] / 100.0) * (1.0 + df["cdd_26"] / 10.0)
    )

    tri_spatial_feats = [
        "tri_heat_cong_ev",
        "tri_cdd35_occ_load",
        "tri_flood_rain_ev",
        "tri_flood_solar_cliff_ev",
        "tri_alert_flood_cong",
        "tri_heat_rain_transit",
        "tri_ev_anxiety_index",
        "tri_storm_wind_flood_ev",
        "nbr_net_load_lag1_mean",
        "nbr_load_ratio_lag1_mean",
        "nbr_congestion_mean",
        "nbr_flood_mean",
        "nbr_ev_flow_mean",
        "nbr_occ_mean",
        "diff_cong_vs_nbr",
        "diff_flood_vs_nbr",
        "tri_nbr_spillover_pressure",
    ]

    feature_sets: Dict[str, List[str]] = {
        "Exp1_EnergyOnly": energy_feats,
        "Exp2_EnergyWeather": energy_feats + weather_feats,
        "Exp3_EnergyTraffic": energy_feats + traffic_feats,
        "Exp4_GridPulseX_TriFusion": energy_feats + weather_feats + traffic_feats + tri_spatial_feats,
    }
    return df, feature_sets


class UniformHGBRForecaster:
    """四组 100% 同构 HistGradientBoostingRegressor 预测模型（彻底消除模型容量混淆）。"""

    def __init__(self, feature_cols: List[str], seed: int = RANDOM_SEED) -> None:
        self.feature_cols = feature_cols
        self.seed = seed
        self.model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.045,
            max_iter=340,
            max_leaf_nodes=35,
            max_depth=8,
            min_samples_leaf=16,
            l2_regularization=1.0,
            categorical_features=[0],  # zone_idx 固定位于首位
            random_state=seed,
        )

    def fit(self, train_df: pd.DataFrame, target_col: str = "total_net_load_mw") -> "UniformHGBRForecaster":
        X = train_df[self.feature_cols].to_numpy(dtype=float)
        y = train_df[target_col].to_numpy(dtype=float)
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=float)
        return self.model.predict(X)


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, extreme_mask: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.maximum(np.abs(y_true), 1.0)
    mape = float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    y_ext = y_true[extreme_mask]
    p_ext = y_pred[extreme_mask]
    ext_mae = float(mean_absolute_error(y_ext, p_ext)) if len(y_ext) > 0 else mae
    ext_rmse = float(np.sqrt(mean_squared_error(y_ext, p_ext))) if len(y_ext) > 0 else rmse
    return {
        "overall_mae_mw": round(mae, 4),
        "overall_rmse_mw": round(rmse, 4),
        "overall_mape_pct": round(mape, 4),
        "overall_r2": round(r2, 5),
        "extreme_mae_mw": round(ext_mae, 4),
        "extreme_rmse_mw": round(ext_rmse, 4),
    }


def run_spatiotemporal_forecasting(
    merged_df: pd.DataFrame,
    main_test_start: str = "2026-08-03 00:00:00",
    heatwave_train_end: str = "2026-07-10 23:00:00",
    heatwave_start: str = "2026-07-12 00:00:00",
    heatwave_end: str = "2026-07-17 23:00:00",
) -> ForecastBundle:
    """执行严格因果时间切分 + 热浪因果交叉评估的四组 100% 同构预测对比。"""
    feat_df, feature_sets = build_feature_tables(merged_df)
    warmup_cutoff = feat_df["timestamp"].min() + pd.Timedelta(hours=168)
    valid_df = feat_df[feat_df["timestamp"] >= warmup_cutoff].copy()

    ts_main_test = pd.Timestamp(main_test_start)
    ts_hw_tr_end = pd.Timestamp(heatwave_train_end)
    ts_hw_start = pd.Timestamp(heatwave_start)
    ts_hw_end = pd.Timestamp(heatwave_end)

    main_train = valid_df[valid_df["timestamp"] < ts_main_test].copy()
    main_test = valid_df[valid_df["timestamp"] >= ts_main_test].copy()

    hw_train = valid_df[valid_df["timestamp"] <= ts_hw_tr_end].copy()
    hw_test = valid_df[
        (valid_df["timestamp"] >= ts_hw_start) & (valid_df["timestamp"] <= ts_hw_end)
    ].copy()

    hw_test["eval_fold"] = "causal_heatwave_cv"
    main_test["eval_fold"] = "chronological_holdout"
    eval_df = pd.concat([hw_test, main_test], ignore_index=True)
    eval_df = eval_df.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)

    y_true_all = eval_df["total_net_load_mw"].to_numpy(dtype=float)
    extreme_mask_all = (eval_df["extreme_scenario_tag"].astype(str) != "normal").to_numpy()

    strict_65_25_cutoff = pd.Timestamp("2026-08-05 00:00:00")
    strict_65_25_mask = (eval_df["timestamp"] >= strict_65_25_cutoff).to_numpy()

    predictions: Dict[str, np.ndarray] = {}
    metrics_by_exp: Dict[str, Dict[str, float]] = {}
    scenario_mae_by_exp: Dict[str, Dict[str, float]] = {}
    models_main: Dict[str, object] = {}
    strict_65_25_mae: Dict[str, float] = {}

    for exp_name in EXPERIMENTS:
        feat_cols = feature_sets[exp_name]
        # 四组全部采用完全同构的单 HistGradientBoostingRegressor（零模型容量混淆）
        m_main = UniformHGBRForecaster(feat_cols, seed=RANDOM_SEED)
        m_main.fit(main_train)
        pred_main = m_main.predict(main_test)
        models_main[exp_name] = m_main

        m_hw = UniformHGBRForecaster(feat_cols, seed=RANDOM_SEED)
        m_hw.fit(hw_train)
        pred_hw = m_hw.predict(hw_test)

        hw_pred_df = hw_test[["timestamp", "zone_id"]].copy()
        hw_pred_df["pred"] = pred_hw
        main_pred_df = main_test[["timestamp", "zone_id"]].copy()
        main_pred_df["pred"] = pred_main
        all_pred_df = pd.concat([hw_pred_df, main_pred_df], ignore_index=True)
        all_pred_df = all_pred_df.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
        y_pred = all_pred_df["pred"].to_numpy(dtype=float)
        predictions[exp_name] = y_pred

        metrics_by_exp[exp_name] = _calc_metrics(y_true_all, y_pred, extreme_mask_all)
        strict_65_25_mae[exp_name] = round(
            float(mean_absolute_error(y_true_all[strict_65_25_mask], y_pred[strict_65_25_mask])),
            4,
        )

        sc_mae: Dict[str, float] = {}
        for sc in ("normal", "heatwave", "storm_flood", "compound"):
            mask = (eval_df["extreme_scenario_tag"].astype(str) == sc).to_numpy()
            if mask.any():
                sc_mae[sc] = round(float(mean_absolute_error(y_true_all[mask], y_pred[mask])), 4)
        scenario_mae_by_exp[exp_name] = sc_mae

    base_ext_mae = metrics_by_exp["Exp1_EnergyOnly"]["extreme_mae_mw"]
    for exp_name in EXPERIMENTS:
        cur_ext = metrics_by_exp[exp_name]["extreme_mae_mw"]
        red_pct = ((base_ext_mae - cur_ext) / max(base_ext_mae, 1e-6)) * 100.0
        metrics_by_exp[exp_name]["extreme_mae_reduction_vs_exp1_pct"] = round(red_pct, 2)

    split_info: Dict[str, object] = {
        "warmup_hours_dropped": 168,
        "main_chronological_train_range": [
            str(main_train["timestamp"].min()),
            str(main_train["timestamp"].max()),
        ],
        "main_chronological_test_range": [
            str(main_test["timestamp"].min()),
            str(main_test["timestamp"].max()),
        ],
        "main_train_rows": int(len(main_train)),
        "main_test_rows": int(len(main_test)),
        "heatwave_causal_cv_train_range": [
            str(hw_train["timestamp"].min()),
            str(hw_train["timestamp"].max()),
        ],
        "heatwave_causal_cv_test_range": [
            str(hw_test["timestamp"].min()),
            str(hw_test["timestamp"].max()),
        ],
        "heatwave_cv_test_rows": int(len(hw_test)),
        "total_out_of_sample_eval_rows": int(len(eval_df)),
        "strict_65d_25d_holdout_mae_check_mw": strict_65_25_mae,
        "model_homogeneity_guarantee": "Identical HistGradientBoostingRegressor architecture, hyperparameters (max_iter=340, max_leaf_nodes=35, max_depth=8, lr=0.045, l2=1.0) and random_state=42 across all 4 experiments (zero model-capacity confounding).",
        "leakage_guard": "All energy telemetry features strictly lagged >= 1h; scenario_tag excluded from predictors; causal chronological split with 24h buffer for heatwave CV.",
    }

    return ForecastBundle(
        eval_df=eval_df,
        predictions=predictions,
        metrics_by_exp=metrics_by_exp,
        scenario_mae_by_exp=scenario_mae_by_exp,
        feature_counts={k: len(v) for k, v in feature_sets.items()},
        split_info=split_info,
        models_main=models_main,
    )
