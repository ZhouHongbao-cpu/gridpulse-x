#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GridPulse-X 数据治理与可信数据空间自动化单元测试套件
====================================================================
验证维度：
1. 三源正式 CSV 与 500 行高敏原始样本的契约一致性、行数（12,960 / 500）、0 NaN / 0 Inf；
2. 能量物理守恒、极端天气窗口与三阶物理耦合统计显著性；
3. 直接标识符 HMAC-SHA256 不可逆性及对外输出 PII 清除率 100%（零残留）；
4. 准标识时空泛化实测 k-匿名（k >= 5）与 l-多样性（l >= 3），含极端小样本自适应泛化兜底测试；
5. 拉普拉斯差分隐私真实加噪（防假脱敏）、预算超限熔断与多档 epsilon 效用单调权衡曲线；
6. 审计报告 JSON、治理规范文档与数据血缘矢量图 SVG 的合法性与完整性。
"""

from __future__ import annotations

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "governance" / "src"
DATA_DIR = PROJECT_ROOT / "data"
GOV_DIR = PROJECT_ROOT / "governance"
VAULT_DIR = GOV_DIR / "raw_domain_vault"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from privacy_sanitizer import (  # noqa: E402
    DEFAULT_EPSILON_TOTAL,
    ENERGY_CONTRACT_COLS,
    FORBIDDEN_PII_COLUMNS,
    SANITIZED_SAMPLE_PATH,
    TARGET_K_ANONYMITY,
    TARGET_L_DIVERSITY,
    TRAFFIC_CONTRACT_COLS,
    WEATHER_CONTRACT_COLS,
    PrivacyBudgetAccountant,
    hmac_sha256_tokenize,
    run_sanitization_pipeline,
    sanitize_high_sensitivity_sample,
    scan_zero_pii_residue,
)


class TestGridPulseDataGovernance(unittest.TestCase):
    """覆盖数据契约、隐私脱敏、差分隐私与治理资产完整性的端到端单元测试。"""

    @classmethod
    def setUpClass(cls) -> None:
        # 若关键输出缺失则先触发一次完整管线，保证测试独立可运行
        required = [
            DATA_DIR / "energy_grid_sanitized.csv",
            DATA_DIR / "weather_meteo_sanitized.csv",
            DATA_DIR / "traffic_mobility_sanitized.csv",
            DATA_DIR / "raw_synthetic_sample.csv",
            DATA_DIR / "sanitization_audit.json",
            SANITIZED_SAMPLE_PATH,
        ]
        if not all(p.exists() for p in required):
            run_sanitization_pipeline(write_outputs=True)

        cls.df_e = pd.read_csv(DATA_DIR / "energy_grid_sanitized.csv")
        cls.df_w = pd.read_csv(DATA_DIR / "weather_meteo_sanitized.csv")
        cls.df_t = pd.read_csv(DATA_DIR / "traffic_mobility_sanitized.csv")
        cls.df_raw_sample = pd.read_csv(DATA_DIR / "raw_synthetic_sample.csv")
        cls.df_san_sample = pd.read_csv(SANITIZED_SAMPLE_PATH)
        with open(DATA_DIR / "sanitization_audit.json", "r", encoding="utf-8") as f:
            cls.audit = json.load(f)

    # -----------------------------------------------------------------
    # 1. 数据契约、规模与完整性校验
    # -----------------------------------------------------------------
    def test_01_contract_schema_and_exact_row_counts(self) -> None:
        self.assertEqual(len(self.df_e), 12960, "能源表行数必须精确为 12,960 (6区 × 2,160h)")
        self.assertEqual(len(self.df_w), 12960, "气象表行数必须精确为 12,960 (6区 × 2,160h)")
        self.assertEqual(len(self.df_t), 12960, "交通表行数必须精确为 12,960 (6区 × 2,160h)")
        self.assertEqual(len(self.df_raw_sample), 500, "高敏原始演示样本行数必须精确为 500")
        self.assertEqual(len(self.df_san_sample), 500, "脱敏预览样本行数必须精确为 500")

        self.assertEqual(list(self.df_e.columns), ENERGY_CONTRACT_COLS)
        self.assertEqual(list(self.df_w.columns), WEATHER_CONTRACT_COLS)
        self.assertEqual(list(self.df_t.columns), TRAFFIC_CONTRACT_COLS)

    def test_02_zero_nan_inf_and_key_alignment(self) -> None:
        for name, df in [("energy", self.df_e), ("weather", self.df_w), ("traffic", self.df_t)]:
            self.assertEqual(int(df.isna().sum().sum()), 0, f"{name} 存在 NaN 缺失值")
            num_vals = df.select_dtypes(include=[np.number]).to_numpy()
            self.assertEqual(int(np.isinf(num_vals).sum()), 0, f"{name} 存在 Inf 异常值")
            self.assertEqual(int(df.duplicated(subset=["timestamp", "zone_id"]).sum()), 0, f"{name} 主键重复")
            self.assertEqual(sorted(df["zone_id"].unique().tolist()), ["Z01", "Z02", "Z03", "Z04", "Z05", "Z06"])

        self.assertTrue((self.df_e["timestamp"] == self.df_w["timestamp"]).all())
        self.assertTrue((self.df_e["zone_id"] == self.df_w["zone_id"]).all())
        self.assertTrue((self.df_e["timestamp"] == self.df_t["timestamp"]).all())
        self.assertTrue((self.df_e["zone_id"] == self.df_t["zone_id"]).all())

    # -----------------------------------------------------------------
    # 2. 物理守恒、合理区间与极端情景物理耦合验证
    # -----------------------------------------------------------------
    def test_03_energy_conservation_and_physical_bounds(self) -> None:
        gross_recalc = (
            self.df_e["base_load_mw"]
            + self.df_e["cooling_load_mw"]
            + self.df_e["ev_charging_load_mw"]
            + self.df_e["telecom_5g_load_mw"]
        )
        net_recalc = self.df_e["total_gross_load_mw"] - self.df_e["pv_generation_mw"] - self.df_e["wind_generation_mw"]

        self.assertLess(float(np.max(np.abs(self.df_e["total_gross_load_mw"] - gross_recalc))), 0.005)
        self.assertLess(float(np.max(np.abs(self.df_e["total_net_load_mw"] - net_recalc))), 0.005)
        self.assertTrue((self.df_e["storage_soc_pct"].between(0, 100)).all())
        self.assertTrue((self.df_w["humidity_pct"].between(0, 100)).all())
        self.assertTrue((self.df_w["rainfall_mm_h"] >= 0).all())
        self.assertTrue((self.df_t["road_congestion_index"].between(1.0, 10.0)).all())
        self.assertTrue((self.df_t["flooded_road_ratio"].between(0.0, 1.0)).all())
        self.assertTrue((self.df_t["charging_station_occupancy_pct"].between(0.0, 100.0)).all())

    def test_04_extreme_scenarios_and_third_order_coupling(self) -> None:
        tags = set(self.df_w["extreme_scenario_tag"].unique())
        self.assertEqual(tags, {"normal", "heatwave", "storm_flood", "compound"})

        hw_max_temp = float(self.df_w.loc[self.df_w["extreme_scenario_tag"] == "heatwave", "temp_c"].max())
        sf_max_rain = float(self.df_w.loc[self.df_w["extreme_scenario_tag"] == "storm_flood", "rainfall_mm_h"].max())
        self.assertGreaterEqual(hw_max_temp, 40.5, "heatwave 最高温必须达到 40.5°C+")
        self.assertLessEqual(hw_max_temp, 44.5, "heatwave 最高温应符合东部沿海城市气象常识")
        self.assertGreaterEqual(sf_max_rain, 75.0, "storm_flood 峰值雨强必须达到 75mm/h+")

        coupling = self.audit["physical_coupling_verification"]
        pv_drop = coupling["weather_energy_coupling"]["pv_storm_cliff_drop_pct"]
        self.assertTrue(65.0 <= pv_drop <= 85.0, f"暴雨光伏断崖应位于 65%-85%，实测 {pv_drop}%")
        self.assertTrue(coupling["third_order_interaction_proof"]["statistically_significant_at_0_001"])
        self.assertGreater(coupling["third_order_interaction_proof"]["nested_f_statistic"], 100.0)

    # -----------------------------------------------------------------
    # 3. 直标识 HMAC-SHA256 清除与 PII 零残留 100% 校验
    # -----------------------------------------------------------------
    def test_05_hmac_irreversibility_and_zero_pii_residue(self) -> None:
        raw_val = "SIM_USR_100001|LSIM2026Z01100000"
        t1 = hmac_sha256_tokenize(raw_val, b"secret-key-A")
        t2 = hmac_sha256_tokenize(raw_val, b"secret-key-A")
        t3 = hmac_sha256_tokenize(raw_val, b"secret-key-B")

        self.assertEqual(t1, t2, "同密钥同原值 HMAC 摘要必须确定一致")
        self.assertNotEqual(t1, t3, "不同盐值密钥必须生成完全不同的摘要")
        self.assertNotIn("100001", t1)
        self.assertNotIn("LSIM", t1)

        scan = scan_zero_pii_residue(
            {
                "energy": self.df_e,
                "weather": self.df_w,
                "traffic": self.df_t,
                "sample_sanitized": self.df_san_sample,
            }
        )
        self.assertTrue(scan["pii_zero_residue_verified"])
        self.assertEqual(scan["pii_removal_rate_pct"], 100.0)
        self.assertEqual(scan["total_pii_hits_across_outputs"], 0)
        for df in (self.df_e, self.df_w, self.df_t, self.df_san_sample):
            overlap = set(c.lower() for c in df.columns) & FORBIDDEN_PII_COLUMNS
            self.assertEqual(len(overlap), 0, f"检测到非法 PII 列残留: {overlap}")

    # -----------------------------------------------------------------
    # 4. k-匿名 (k >= 5) 与 l-多样性 (l >= 3) 实测与边界测试
    # -----------------------------------------------------------------
    def test_06_k_anonymity_and_l_diversity_guarantees(self) -> None:
        san_df, report = sanitize_high_sensitivity_sample(
            self.df_raw_sample,
            epsilon_sample=DEFAULT_EPSILON_TOTAL,
            k_target=TARGET_K_ANONYMITY,
            l_target=TARGET_L_DIVERSITY,
        )
        self.assertTrue(report["k_anonymity_passed"])
        self.assertTrue(report["l_diversity_passed"])
        self.assertGreaterEqual(report["k_anonymity_min_achieved"], 5)
        self.assertGreaterEqual(report["l_diversity_min_achieved"], 3)
        self.assertEqual(report["pii_removal_rate_pct"], 100.0)

        # 独立按等价类复验 k 和 l（杜绝只信报告字段不验真实数据）
        qi_cols = ["zone_id", "time_slot_bucket", "vehicle_macro_class"]
        grp = san_df.groupby(qi_cols)
        self.assertGreaterEqual(int(grp.size().min()), 5)
        self.assertGreaterEqual(int(grp["trip_purpose_class"].nunique().min()), 3)
        self.assertGreaterEqual(int(grp["tariff_tier"].nunique().min()), 3)

        # 边界压力测试：仅取 90 行子集，验证自适应向上泛化兜底依然保障 k>=5 且 l>=3
        small_df = self.df_raw_sample.iloc[:90].copy()
        _, small_rep = sanitize_high_sensitivity_sample(small_df, k_target=5, l_target=3)
        self.assertGreaterEqual(small_rep["k_anonymity_min_achieved"], 5)
        self.assertGreaterEqual(small_rep["l_diversity_min_achieved"], 3)

    # -----------------------------------------------------------------
    # 5. 差分隐私真实加噪、预算会计硬熔断与隐私-效用单调性
    # -----------------------------------------------------------------
    def test_07_dp_budget_accountant_and_real_noise_injection(self) -> None:
        acc = PrivacyBudgetAccountant(max_epsilon=2.0)
        acc.allocate("test", "f1", 0.1, 1.2)
        acc.allocate("test", "f2", 0.1, 0.8)
        self.assertAlmostEqual(acc.spent_epsilon, 2.0, places=6)
        with self.assertRaises(ValueError):
            acc.allocate("test", "f3", 0.1, 0.05)

        # 核验正式脱敏数据相对域内原始数据确实注入了非零拉普拉斯噪声（防假脱敏）
        vault_e_path = VAULT_DIR / "energy_grid_raw_vault.csv"
        if vault_e_path.exists():
            df_e_raw = pd.read_csv(vault_e_path)
            diff_ev = np.abs(self.df_e["ev_charging_load_mw"].to_numpy() - df_e_raw["ev_charging_load_mw"].to_numpy())
            self.assertGreater(float(diff_ev.mean()), 0.05, "脱敏前后差异过小，疑似未真实注入拉普拉斯噪声")
            self.assertLess(float(diff_ev.mean()), 1.0, "拉普拉斯噪声过大导致信号失真")

        # 校验隐私-效用权衡曲线随 epsilon 增大严格单调提升效用保留率，且 ε=2.0 主发布档内外 100% 一致
        curve = self.audit["privacy_utility_tradeoff"]
        self.assertEqual([c["epsilon"] for c in curve], [0.5, 1.0, 2.0, 5.0])
        retentions = [c["domain_aggregate_utility_retention_pct"] for c in curve]
        self.assertTrue(all(retentions[i] < retentions[i + 1] for i in range(len(retentions) - 1)))
        self.assertGreaterEqual(self.audit["utility_retention_pct"], 85.0)

        primary_row = next(c for c in curve if abs(c["epsilon"] - DEFAULT_EPSILON_TOTAL) < 1e-9)
        self.assertEqual(primary_row["domain_aggregate_utility_retention_pct"], self.audit["utility_retention_pct"])
        self.assertEqual(
            primary_row["net_load_mae_mw"],
            self.audit["differential_privacy_audit"]["energy_field_metrics"]["total_net_load_mw_postprocessed"]["mae"],
        )
        self.assertEqual(
            primary_row["domain_mean_pearson_r"],
            self.audit["differential_privacy_audit"]["mean_pearson_r_preserved"],
        )
        self.assertEqual(
            primary_row["individual_sample_utility_retention_pct"],
            self.audit["high_sensitivity_sample_audit"]["sample_mean_utility_retention_pct"],
        )

        # 验证源码零硬编码盐值字面量，且默认不传 secret_key 时使用高熵随机密钥（两次运行令牌互异）
        src_text = (SRC_DIR / "privacy_sanitizer.py").read_text(encoding="utf-8")
        self.assertNotIn("EphemeralSalt-2026", src_text, "源码中禁止存在硬编码 fallback 盐值字面量")
        self.assertIn("secrets.token_bytes(32)", src_text)
        san_a, _ = sanitize_high_sensitivity_sample(self.df_raw_sample.iloc[:60].copy(), seed=101, secret_key=None)
        san_b, _ = sanitize_high_sensitivity_sample(self.df_raw_sample.iloc[:60].copy(), seed=101, secret_key=None)
        self.assertNotEqual(
            san_a["anon_record_token"].iloc[0],
            san_b["anon_record_token"].iloc[0],
            "默认随机盐值未生效，两次独立运行生成了相同令牌",
        )

    # -----------------------------------------------------------------
    # 6. 审计 JSON、治理规范与矢量血缘 SVG 合法性
    # -----------------------------------------------------------------
    def test_08_governance_artifacts_and_svg_validity(self) -> None:
        self.assertEqual(self.audit["compliance_status"], "PASS")
        self.assertEqual(self.audit["overall_quality_score"], 100.0)
        self.assertEqual(self.audit["epsilon"], 2.0)
        self.assertIn("authoritative_zone_adjacency", self.audit)
        edges = {tuple(sorted(e)) for e in self.audit["authoritative_zone_adjacency"]["undirected_edges_9"]}
        self.assertEqual(len(edges), 9)
        self.assertIn(("Z01", "Z06"), edges)
        self.assertNotIn(("Z02", "Z06"), edges)
        self.assertEqual(self.audit["storage_duration_alignment"]["optimizer_resilient_station_rated_hours"], 4.0)

        spec_path = GOV_DIR / "data_governance_spec.md"
        self.assertTrue(spec_path.exists())
        spec_text = spec_path.read_text(encoding="utf-8")
        for kw in ["数据安全法", "个人信息保护法", "可信数据空间", "原始数据不出域", "L1", "L4", "96.88%", "微聚合", "4.0h", "Z01-Z06"]:
            self.assertIn(kw, spec_text, f"治理文档缺少关键合规要素: {kw}")

        svg_path = GOV_DIR / "data_lineage_topology.svg"
        self.assertTrue(svg_path.exists())
        tree = ET.parse(svg_path)
        root = tree.getroot()
        self.assertTrue(root.tag.endswith("svg"))
        svg_text = svg_path.read_text(encoding="utf-8")
        for kw in ["HMAC-SHA256", "k_min = 11", "ε=2.0", "原始数据不出域", "微电网"]:
            self.assertIn(kw, svg_text, f"数据血缘 SVG 缺少关键节点描述: {kw}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
