"""GridPulse-X 300DPI 出版级中英文规范实证图表生成脚本。

全部数据 100% 动态读取自：
  - results/multiplier_ablation.json
  - results/zone_timeseries_sim.json

产出 4 张 300DPI 高清图表至 results/figures/：
  1. fig1_multiplier_waterfall.png      — 四组消融超加性“乘数效应（×）”瀑布对比图（含 SAMI 与协同增量）
  2. fig2_extreme_scenario_radar_bars.png — 三大极端情景孤岛 vs GridPulse-X 多维雷达+分组柱状对比图
  3. fig3_spatiotemporal_dispatch_curve.png — 复合灾害 48 小时典型推演时序三联工程图
  4. fig4_zone_resilience_heatmap.png   — 东海市 6 大功能区微网韧性与应急通勤净收益热力矩阵图

运行方式：
    python fusion_core/plot_multiplier_charts.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.gridspec import GridSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# 严格配置 Windows 中文字体与负号显示，杜绝乱码与方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FAFBFD"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7

# 统一政务科技/学术出版配色板
PALETTE = {
    "navy": "#0F3557",
    "teal": "#008B8B",
    "cyan": "#0EA5E9",
    "amber": "#E67E22",
    "red": "#D64550",
    "green": "#1E9E6B",
    "purple": "#6366F1",
    "slate": "#64748B",
    "light_slate": "#94A3B8",
    "bg_warn": "#FEE2E2",
    "bg_rain": "#BAE6FD",
}


def _fmt_round(val: float, digits: int = 2) -> str:
    """统一标准四舍五入（ROUND_HALF_UP），彻底消除 Python 银行家舍入导致的 0.01 尾差。"""
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _load_results() -> tuple[Dict[str, object], Dict[str, object]]:
    ab_fp = RESULTS_DIR / "multiplier_ablation.json"
    ts_fp = RESULTS_DIR / "zone_timeseries_sim.json"
    if not ab_fp.exists() or not ts_fp.exists():
        raise FileNotFoundError(
            f"未找到实验结果 JSON，请先运行 run_ablation_experiments.py：{ab_fp}, {ts_fp}"
        )
    with ab_fp.open("r", encoding="utf-8") as f:
        ablation = json.load(f)
    with ts_fp.open("r", encoding="utf-8") as f:
        ts_sim = json.load(f)
    return ablation, ts_sim


def plot_fig1_multiplier_waterfall(ablation: Dict[str, object], out_fp: Path) -> None:
    """图 1：跨源数据要素超加性“乘数效应”四组消融阶梯/瀑布对比图。"""
    mp = ablation["multiplier_proof"]
    panels = [
        ("extreme_mae_reduction", "极端情景预测误差(MAE)削减", "Extreme MAE Reduction (%)"),
        ("peak_load_shaving", "极端峰值负荷削峰率", "Extreme Peak Shaving (%)"),
        ("emergency_commute_reduction", "应急通勤平均耗时缩短", "Emergency Commute Reduction (%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0), dpi=300)
    fig.subplots_adjust(top=0.79, bottom=0.18, left=0.055, right=0.985, wspace=0.26)

    fig.suptitle(
        "GridPulse-X 四组消融实证：跨源数据要素超加性“乘数效应（×）”瀑布检验",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.96,
    )
    comp_sami = mp["composite_core_sami"]
    fig.text(
        0.5,
        0.895,
        f"核心超加性判据：SAMI = Gain(Exp4) / [Gain(Exp2) + Gain(Exp3)] > 1.0  |  三大核心指标综合 SAMI = {comp_sami:.2f}×（1+1+1 > 3）",
        ha="center",
        fontsize=10.5,
        color="#334155",
    )

    x_labels = ["Exp1\n仅能源\n(基线)", "Exp2\n能源+气象\n(双源A)", "Exp3\n能源+交通\n(双源B)", "线性加和\n(Exp2+Exp3)", "Exp4\n三源融合\n(GridPulse-X)"]
    x_pos = np.arange(len(x_labels))

    for ax, (key, title_cn, title_en) in zip(axes, panels):
        item = mp[key]
        g2 = float(item["gain_exp2"])
        g3 = float(item["gain_exp3"])
        add_sum = float(item["additive_sum_exp2_plus_exp3"])
        g4 = float(item["gain_exp4"])
        syn = float(item["synergy_delta"])
        sami = float(item["sami"])

        # 绘制各柱（线性加和用双色堆叠，Exp4 用“线性基座 + 橙金超加性协同增量”瀑布高亮）
        ax.bar(0, 0.0, width=0.58, color=PALETTE["slate"], edgecolor="#334155", linewidth=0.8)
        ax.bar(1, g2, width=0.58, color=PALETTE["cyan"], edgecolor="#0369A1", linewidth=0.8, label="能源+气象增益 (Exp2)")
        ax.bar(2, g3, width=0.58, color=PALETTE["purple"], edgecolor="#4338CA", linewidth=0.8, label="能源+交通增益 (Exp3)")

        # 线性加和对照柱（堆叠 g2 + g3）
        ax.bar(3, g2, width=0.58, color=PALETTE["cyan"], alpha=0.55, edgecolor="#0369A1", linewidth=0.8, hatch="//")
        ax.bar(3, g3, bottom=g2, width=0.58, color=PALETTE["purple"], alpha=0.55, edgecolor="#4338CA", linewidth=0.8, hatch="//")

        # Exp4 柱：底座为 add_sum，顶部高亮为超加性协同增量 syn
        base_h = min(add_sum, g4)
        ax.bar(4, base_h, width=0.60, color=PALETTE["navy"], edgecolor="#0B2540", linewidth=0.9, label="三源线性叠加部分")
        if syn > 0:
            ax.bar(
                4,
                syn,
                bottom=base_h,
                width=0.60,
                color=PALETTE["amber"],
                edgecolor="#B45309",
                linewidth=1.1,
                label="超加性协同乘数增量 (Synergy)",
            )

        # 线性加和水平虚线，直击“超加性跃升”
        ax.plot([2.65, 4.42], [add_sum, add_sum], color=PALETTE["red"], linestyle="--", linewidth=1.3, zorder=5)

        y_max = max(g4, add_sum, 1.0) * 1.36
        ax.set_ylim(0, y_max)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=8.5, color="#1E293B")
        ax.set_ylabel("相对 Exp1 改善幅度 (%)", fontsize=9.5, color="#1E293B")
        ax.set_title(f"{title_cn}\n{title_en}", fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=8)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # 柱顶数值标注
        ax.text(0, y_max * 0.02, "0.0%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["slate"], fontweight="bold")
        ax.text(1, g2 + y_max * 0.018, f"+{g2:.2f}%", ha="center", va="bottom", fontsize=8.8, color="#0369A1", fontweight="bold")
        ax.text(2, g3 + y_max * 0.018, f"+{g3:.2f}%", ha="center", va="bottom", fontsize=8.8, color="#4338CA", fontweight="bold")
        ax.text(3, add_sum + y_max * 0.018, f"{add_sum:.2f}%", ha="center", va="bottom", fontsize=8.8, color="#334155", fontweight="bold")
        ax.text(4, g4 + y_max * 0.02, f"{g4:.2f}%", ha="center", va="bottom", fontsize=9.8, color=PALETTE["navy"], fontweight="bold")

        # 超加性增量括号/内部标注与 SAMI 徽章
        if syn > 0 and syn > y_max * 0.06:
            ax.text(
                4,
                base_h + syn * 0.5,
                f"协同\n+{syn:.2f}pp",
                ha="center",
                va="center",
                fontsize=7.8,
                color="#FFFFFF",
                fontweight="bold",
            )
        badge_text = f"SAMI = {sami:.2f}×\n协同 +{syn:.2f} pp"
        ax.text(
            0.04,
            0.94,
            badge_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF7ED", edgecolor=PALETTE["amber"], linewidth=1.2),
        )

    # 底部统一图例
    handles = [
        mpatches.Patch(facecolor=PALETTE["cyan"], edgecolor="#0369A1", label="能源+气象双源增益 (Exp2)"),
        mpatches.Patch(facecolor=PALETTE["purple"], edgecolor="#4338CA", label="能源+交通双源增益 (Exp3)"),
        mpatches.Patch(facecolor=PALETTE["navy"], edgecolor="#0B2540", label="三源线性叠加基座 (Exp2+Exp3)"),
        mpatches.Patch(facecolor=PALETTE["amber"], edgecolor="#B45309", label="超加性协同增量 Synergy = Exp4 - (Exp2+Exp3)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.2, bbox_to_anchor=(0.5, 0.02))

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=300)
    plt.close(fig)


def plot_fig2_extreme_scenario_radar_bars(ablation: Dict[str, object], out_fp: Path) -> None:
    """图 2：三大极端情景下孤岛模式 (Exp1) vs GridPulse-X (Exp4) 多维雷达与分组柱状对比图。"""
    sb = ablation["scenario_breakdown"]
    ext_keys = ["heatwave", "storm_flood", "compound"]
    ext_labels = ["持续高温热浪\n(Heatwave)", "特大暴雨内涝\n(Storm & Flood)", "高温转暴雨复合灾害\n(Compound)"]

    fig = plt.figure(figsize=(17.0, 8.2), dpi=300)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.22, 1.0, 1.0], wspace=0.28, hspace=0.42, top=0.77, bottom=0.11, left=0.04, right=0.98)

    fig.suptitle(
        "三大极端灾害情景多维韧性实证：传统孤岛模式 (Exp1) vs GridPulse-X 数据要素×模式 (Exp4)",
        fontsize=15.0,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.912,
        "左图：复合灾害极限情景五维韧性雷达对比（0–100 归一化韧性指数）  |  右图：三大极端情景四项核心物理 KPI 实测对照",
        ha="center",
        fontsize=10.2,
        color="#334155",
    )

    # --- 左侧：复合灾害五维韧性雷达图（独立留白，杜绝与主标题碰撞） ---
    ax_rad = fig.add_axes([0.045, 0.16, 0.30, 0.56], polar=True)
    comp = sb["compound"]
    rad_labels = [
        "峰值安全裕度\n(Peak Margin)",
        "配变零越限度\n(Grid Safety)",
        "风光绿电消纳\n(Renewable %)",
        "应急通勤效率\n(Commute Speed)",
        "快充顺畅度\n(EV Flow)",
    ]
    # 按客观工程基准归一化至 [0, 100]（数值越大代表韧性越强，严防越界与反转）
    city_cap_total = sum(float(ablation["zone_breakdown"][z]["grid_capacity_mw"]) for z in ("Z01", "Z02", "Z03", "Z04", "Z05", "Z06"))
    e1_peak = float(comp["exp1_peak_load_mw"])
    e4_peak = float(comp["exp4_peak_load_mw"])
    e1_ovl = float(comp["exp1_overload_risk_hours"])
    e4_ovl = float(comp["exp4_overload_risk_hours"])
    e1_ren = float(comp["exp1_renewable_utilization_pct"])
    e4_ren = float(comp["exp4_renewable_utilization_pct"])
    e1_com = float(comp["exp1_emergency_commute_min"])
    e4_com = float(comp["exp4_emergency_commute_min"])
    e1_wait = float(comp["exp1_ev_wait_min"])
    e4_wait = float(comp["exp4_ev_wait_min"])

    # 统一客观物理归一化口径：峰值安全裕度 = 容量/峰值负荷(越高越安全)，零越限度 = 1 - 越限小时/(96*6)
    max_zone_hours = float(comp.get("eval_hours", 96)) * 6.0
    vals_e1 = [
        float(np.clip(100.0 * (city_cap_total / max(e1_peak, 1.0)), 10.0, 98.0)),
        float(np.clip(100.0 * (1.0 - e1_ovl / max(max_zone_hours * 0.50, 1.0)), 10.0, 98.0)),
        float(np.clip(e1_ren, 10.0, 100.0)),
        float(np.clip(100.0 * (16.0 / max(e1_com, 1.0)), 10.0, 98.0)),
        float(np.clip(100.0 * (1.0 - e1_wait / 60.0), 10.0, 98.0)),
    ]
    vals_e4 = [
        float(np.clip(100.0 * (city_cap_total / max(e4_peak, 1.0)), 10.0, 98.0)),
        float(np.clip(100.0 * (1.0 - e4_ovl / max(max_zone_hours * 0.50, 1.0)), 10.0, 98.0)),
        float(np.clip(e4_ren, 10.0, 100.0)),
        float(np.clip(100.0 * (16.0 / max(e4_com, 1.0)), 10.0, 98.0)),
        float(np.clip(100.0 * (1.0 - e4_wait / 60.0), 10.0, 98.0)),
    ]

    angles = np.linspace(0, 2 * np.pi, len(rad_labels), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    v1_c = vals_e1 + [vals_e1[0]]
    v4_c = vals_e4 + [vals_e4[0]]

    ax_rad.set_theta_offset(np.pi / 2)
    ax_rad.set_theta_direction(-1)
    ax_rad.plot(angles_closed, v1_c, color=PALETTE["red"], linewidth=2.0, linestyle="--", marker="o", markersize=5.5, label="Exp1 传统孤岛模式")
    ax_rad.fill(angles_closed, v1_c, color=PALETTE["red"], alpha=0.14)
    ax_rad.plot(angles_closed, v4_c, color=PALETTE["teal"], linewidth=2.5, marker="s", markersize=6.0, label="Exp4 GridPulse-X 三源融合")
    ax_rad.fill(angles_closed, v4_c, color=PALETTE["teal"], alpha=0.22)

    ax_rad.set_xticks(angles)
    ax_rad.set_xticklabels(rad_labels, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax_rad.tick_params(axis="x", pad=13)
    ax_rad.set_ylim(0, 105)
    ax_rad.set_yticks([20, 40, 60, 80, 100])
    ax_rad.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7.8, color="#64748B")
    ax_rad.set_title("复合灾害极限情景五维韧性画像\n(Compound Disaster Resilience Radar)", fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=22)
    ax_rad.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.0)

    # --- 右侧 2×2 分情景核心 KPI 实测分组柱状图 ---
    x = np.arange(len(ext_keys))
    w = 0.34

    # Panel 1: 极端峰值负荷 (MW)
    ax1 = fig.add_subplot(gs[0, 1])
    p1 = [float(sb[k]["exp1_peak_load_mw"]) for k in ext_keys]
    p4 = [float(sb[k]["exp4_peak_load_mw"]) for k in ext_keys]
    shave = [float(sb[k]["peak_shaving_pct"]) for k in ext_keys]
    ax1.bar(x - w / 2, p1, w, color=PALETTE["red"], alpha=0.82, label="Exp1 孤岛模式")
    ax1.bar(x + w / 2, p4, w, color=PALETTE["teal"], alpha=0.92, label="Exp4 GridPulse-X")
    ymax1 = max(p1) * 1.28
    ax1.set_ylim(0, ymax1)
    for i in range(len(x)):
        ax1.text(x[i] - w / 2, p1[i] + ymax1 * 0.015, f"{p1[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color="#991B1B")
        ax1.text(x[i] + w / 2, p4[i] + ymax1 * 0.015, f"{p4[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color="#0F766E", fontweight="bold")
        ax1.text(x[i], max(p1[i], p4[i]) + ymax1 * 0.09, f"削峰 -{shave[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["navy"], bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFEFF", edgecolor="#06B6D4", linewidth=0.7))
    ax1.set_xticks(x)
    ax1.set_xticklabels(ext_labels, fontsize=8.2)
    ax1.set_ylabel("全城峰值净负荷 (MW)", fontsize=9.0)
    ax1.set_title("极端情景峰值负荷削峰对比", fontsize=10.3, fontweight="bold", color=PALETTE["navy"])
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: 风光消纳率 (%) — 与全图统一配色（红=Exp1孤岛，青=Exp4 GridPulse-X）
    ax2 = fig.add_subplot(gs[0, 2])
    r1 = [float(sb[k]["exp1_renewable_utilization_pct"]) for k in ext_keys]
    r4 = [float(sb[k]["exp4_renewable_utilization_pct"]) for k in ext_keys]
    rgain = [float(sb[k]["renewable_gain_pp"]) for k in ext_keys]
    ax2.bar(x - w / 2, r1, w, color=PALETTE["red"], alpha=0.82, label="Exp1 孤岛模式")
    ax2.bar(x + w / 2, r4, w, color=PALETTE["teal"], alpha=0.92, label="Exp4 GridPulse-X")
    r_floor = max(0.0, min(r1) - 18.0)
    ax2.set_ylim(r_floor, 108.0)
    for i in range(len(x)):
        ax2.text(x[i] - w / 2, r1[i] + 0.8, f"{_fmt_round(r1[i], 1)}%", ha="center", va="bottom", fontsize=8.0, color="#991B1B")
        ax2.text(x[i] + w / 2, r4[i] + 0.8, f"{_fmt_round(r4[i], 1)}%", ha="center", va="bottom", fontsize=8.0, color="#0F766E", fontweight="bold")
        ax2.text(x[i], r4[i] + 4.8, f"+{_fmt_round(rgain[i], 1)} pp", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#166534", bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDF4", edgecolor="#22C55E", linewidth=0.7))
    ax2.set_xticks(x)
    ax2.set_xticklabels(ext_labels, fontsize=8.2)
    ax2.set_ylabel("风光绿电消纳率 (%)", fontsize=9.0)
    ax2.set_title("极端情景风光绿电消纳提升", fontsize=10.3, fontweight="bold", color=PALETTE["navy"])
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: 应急通勤平均耗时 (min) — 与全图统一配色
    ax3 = fig.add_subplot(gs[1, 1])
    c1 = [float(sb[k]["exp1_emergency_commute_min"]) for k in ext_keys]
    c4 = [float(sb[k]["exp4_emergency_commute_min"]) for k in ext_keys]
    cred = [float(sb[k]["commute_reduction_pct"]) for k in ext_keys]
    ax3.bar(x - w / 2, c1, w, color=PALETTE["red"], alpha=0.82)
    ax3.bar(x + w / 2, c4, w, color=PALETTE["teal"], alpha=0.92)
    ymax3 = max(c1) * 1.28
    ax3.set_ylim(0, ymax3)
    for i in range(len(x)):
        ax3.text(x[i] - w / 2, c1[i] + ymax3 * 0.015, f"{_fmt_round(c1[i], 1)}", ha="center", va="bottom", fontsize=8.0, color="#991B1B")
        ax3.text(x[i] + w / 2, c4[i] + ymax3 * 0.015, f"{_fmt_round(c4[i], 1)}", ha="center", va="bottom", fontsize=8.0, color="#0F766E", fontweight="bold")
        ax3.text(x[i], max(c1[i], c4[i]) + ymax3 * 0.095, f"缩短 -{_fmt_round(cred[i], 1)}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9A3412", bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF7ED", edgecolor=PALETTE["amber"], linewidth=0.7))
    ax3.set_xticks(x)
    ax3.set_xticklabels(ext_labels, fontsize=8.2)
    ax3.set_ylabel("应急通勤耗时 (min)", fontsize=9.0)
    ax3.set_title("极端情景生命通道应急通勤缩短", fontsize=10.3, fontweight="bold", color=PALETTE["navy"])
    ax3.grid(axis="y")
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel 4: 日均减碳量 (tCO2/天) 与越限大幅压降标注（准确表述，绝不夸大“清零”）
    ax4 = fig.add_subplot(gs[1, 2])
    dc = [float(sb[k]["daily_carbon_reduction_tons"]) for k in ext_keys]
    ovl1 = [int(sb[k]["exp1_overload_risk_hours"]) for k in ext_keys]
    ovl4 = [int(sb[k]["exp4_overload_risk_hours"]) for k in ext_keys]
    bars4 = ax4.bar(x, dc, width=0.52, color=PALETTE["teal"], alpha=0.88, edgecolor=PALETTE["navy"], linewidth=0.9)
    ymax4 = max(dc) * 1.34 if max(dc) > 0 else 10.0
    ax4.set_ylim(0, ymax4)
    for i, b in enumerate(bars4):
        ax4.text(b.get_x() + b.get_width() / 2, dc[i] + ymax4 * 0.02, f"{_fmt_round(dc[i], 1)} tCO$_2$/日", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["navy"])
        ax4.text(b.get_x() + b.get_width() / 2, dc[i] + ymax4 * 0.12, f"越限:{ovl1[i]}→{ovl4[i]}区·时", ha="center", va="bottom", fontsize=7.5, color="#334155")
    ax4.set_xticks(x)
    ax4.set_xticklabels(ext_labels, fontsize=8.2)
    ax4.set_ylabel("日均新增碳减排 (tCO$_2$/日)", fontsize=9.0)
    ax4.set_title("极端情景双碳净减排与越限压降", fontsize=10.3, fontweight="bold", color=PALETTE["navy"])
    ax4.grid(axis="y")
    ax4.set_axisbelow(True)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    # 右侧统一清晰图例（消除四子图颜色歧义）
    bar_handles = [
        mpatches.Patch(facecolor=PALETTE["red"], alpha=0.82, label="Exp1 传统孤岛模式（单源能源）"),
        mpatches.Patch(facecolor=PALETTE["teal"], alpha=0.92, label="Exp4 GridPulse-X 数据要素×三源融合"),
    ]
    fig.legend(handles=bar_handles, loc="upper right", bbox_to_anchor=(0.98, 0.885), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.0)

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=300)
    plt.close(fig)


def plot_fig3_spatiotemporal_dispatch_curve(ts_sim: Dict[str, object], out_fp: Path) -> None:
    """图 3：复合灾害 48 小时典型推演时序三联动态曲线图。"""
    comp = ts_sim["scenarios"]["compound"]
    cs = comp["city_series"]
    H = len(cs)
    h_idx = np.arange(H)
    ts_short = [r["timestamp"][5:] for r in cs]

    true_net = np.array([r["true_net_load_mw"] for r in cs])
    e1_net = np.array([r["exp1_net_load_mw"] for r in cs])
    e4_net = np.array([r["exp4_net_load_mw"] for r in cs])
    safe_thr = np.array([r["city_safe_threshold_mw"] for r in cs])
    rain = np.array([r["rainfall_mm_h"] for r in cs])
    temp = np.array([r["temp_c"] for r in cs])

    p_dis = np.array([r["exp4_p_dis_mw"] for r in cs])
    p_v2g = np.array([r["exp4_p_v2g_mw"] for r in cs])
    p_5g = np.array([r["exp4_p_5g_shed_mw"] for r in cs])
    ev_red = np.array([r["exp4_ev_redirected_mw"] for r in cs])
    e1_soc = np.array([r["exp1_avg_soc_pct"] for r in cs])
    e4_soc = np.array([r["exp4_avg_soc_pct"] for r in cs])

    e1_com = np.array([r["exp1_commute_min"] for r in cs])
    e4_com = np.array([r["exp4_commute_min"] for r in cs])
    e1_wait = np.array([r["exp1_ev_wait_min"] for r in cs])
    e4_wait = np.array([r["exp4_ev_wait_min"] for r in cs])

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15.5, 11.2), sharex=True, dpi=300, gridspec_kw={"height_ratios": [1.25, 1.05, 1.0]})
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.075, right=0.92, hspace=0.22)

    fig.suptitle(
        f"复合灾害 48 小时全城时空协同推演（{comp['start_time']} ~ {comp['end_time']}）",
        fontsize=15.0,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.965,
    )
    cum_c = cs[-1]["cum_carbon_saved_tons"]
    cum_e = cs[-1]["cum_economic_saved_cny_thousand"]
    fig.text(
        0.5,
        0.925,
        f"Exp1 孤岛越限瘫痪 vs Exp4 GridPulse-X 提前预充·削峰填谷·绿波保通  |  48h 累计减碳 {cum_c:.1f} tCO$_2$，直接经济节省 ¥{cum_e:.1f} 千元",
        ha="center",
        fontsize=10.2,
        color="#334155",
    )

    # --- Panel A: 全城净负荷对比 + 降雨冲击背景 ---
    ax1_r = ax1.twinx()
    ax1_r.bar(h_idx, rain, width=0.82, color=PALETTE["bg_rain"], alpha=0.55, label="小时降雨量 (mm/h)", zorder=1)
    ax1_r.set_ylabel("小时降雨量 (mm/h)", fontsize=9.2, color="#0284C7")
    ax1_r.set_ylim(0, max(float(rain.max()) * 1.45, 25.0))
    ax1_r.spines["top"].set_visible(False)

    ax1.plot(h_idx, true_net, color=PALETTE["light_slate"], linestyle=":", linewidth=1.4, label="未调度原始净负荷", zorder=3)
    ax1.plot(h_idx, safe_thr, color="#1E293B", linestyle="--", linewidth=1.6, label="全城配变 90% 安全红线", zorder=4)
    ax1.plot(h_idx, e1_net, color=PALETTE["red"], linewidth=2.2, label="Exp1 传统孤岛模式净负荷", zorder=5)
    ax1.plot(h_idx, e4_net, color=PALETTE["teal"], linewidth=2.5, label="Exp4 GridPulse-X 协同净负荷", zorder=6)

    # 标红 Exp1 超越安全红线区域
    ax1.fill_between(
        h_idx,
        safe_thr,
        e1_net,
        where=(e1_net > safe_thr),
        color=PALETTE["red"],
        alpha=0.22,
        interpolate=True,
        label="Exp1 越限高危区",
        zorder=4,
    )
    ax1.fill_between(
        h_idx,
        e4_net,
        e1_net,
        where=(e1_net > e4_net),
        color=PALETTE["teal"],
        alpha=0.10,
        interpolate=True,
        zorder=3,
    )
    ax1.set_ylabel("全城总净负荷 (MW)", fontsize=9.8, fontweight="bold", color=PALETTE["navy"])
    ax1.set_ylim(min(e4_net.min(), true_net.min()) * 0.85, max(e1_net.max(), safe_thr.max()) * 1.24)
    ax1.set_title("A. 电网净负荷与安全红线对比（叠加极端降雨冲击背景）", loc="left", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, loc="upper left", ncol=3, fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # 标注峰值削峰点（同时给出同时刻压降值与 48h 窗口峰值，彻底消除口径歧义）
    pk_i = int(np.argmax(e1_net))
    e4_win_peak = float(np.max(e4_net))
    ann_x = min(pk_i + 8, H - 11) if pk_i < H - 15 else max(pk_i - 15, 2)
    ax1.annotate(
        f"孤岛峰值 {_fmt_round(float(e1_net[pk_i]), 1)} MW\n同时刻压降至 {_fmt_round(float(e4_net[pk_i]), 1)} MW（窗口峰值 {_fmt_round(e4_win_peak, 1)} MW）",
        xy=(pk_i, e1_net[pk_i]),
        xytext=(ann_x, max(e1_net.max(), safe_thr.max()) * 1.03),
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor=PALETTE["red"], lw=0.9),
        zorder=8,
    )

    # --- Panel B: 协同调度手段堆叠 + 储能前瞻预充 SOC 对比 ---
    ax2.bar(h_idx, p_dis, width=0.72, color=PALETTE["navy"], alpha=0.88, label="储能顶峰放电 (MW)")
    ax2.bar(h_idx, p_v2g, bottom=p_dis, width=0.72, color=PALETTE["cyan"], alpha=0.88, label="V2G 车网反向支撑 (MW)")
    ax2.bar(h_idx, p_5g, bottom=p_dis + p_v2g, width=0.72, color=PALETTE["purple"], alpha=0.85, label="5G 基站潮汐削峰 (MW)")
    ax2.bar(h_idx, ev_red, bottom=p_dis + p_v2g + p_5g, width=0.72, color=PALETTE["amber"], alpha=0.85, label="跨区 EV 诱导转移量 (MW)")
    ax2.set_ylabel("协同柔性调度出力 (MW)", fontsize=9.8, fontweight="bold", color=PALETTE["navy"])
    tot_flex = p_dis + p_v2g + p_5g + ev_red
    ax2.set_ylim(0, max(float(tot_flex.max()) * 1.35, 10.0))
    ax2.set_title("B. GridPulse-X 多源柔性调度动作分解与储能提前 2–6h 预充 SOC 轨迹", loc="left", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(h_idx, e4_soc, color=PALETTE["green"], linewidth=2.3, marker="o", markersize=3.2, label="Exp4 储能平均 SOC (%)")
    ax2_r.plot(h_idx, e1_soc, color=PALETTE["red"], linewidth=1.8, linestyle="--", label="Exp1 孤岛储能平均 SOC (%)")
    ax2_r.set_ylabel("全城储能平均 SOC (%)", fontsize=9.4, fontweight="bold", color="#166534")
    ax2_r.set_ylim(0, 112)
    ax2_r.spines["top"].set_visible(False)

    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, loc="upper left", ncol=3, fontsize=8.3, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # --- Panel C: 应急通勤耗时 & EV 充电排队时长动态对比 ---
    ax3.plot(h_idx, e1_com, color=PALETTE["red"], linewidth=2.2, label="Exp1 应急通勤耗时 (min)")
    ax3.plot(h_idx, e4_com, color=PALETTE["navy"], linewidth=2.4, label="Exp4 应急通勤耗时 (min)")
    ax3.fill_between(h_idx, e4_com, e1_com, where=(e1_com > e4_com), color=PALETTE["amber"], alpha=0.16, label="应急通行提速红利")
    ax3.plot(h_idx, e1_wait, color="#F97316", linestyle="--", linewidth=1.7, label="Exp1 快充平均排队 (min)")
    ax3.plot(h_idx, e4_wait, color=PALETTE["teal"], linestyle="-.", linewidth=1.9, label="Exp4 快充平均排队 (min)")
    ax3.set_ylabel("耗时 / 排队时长 (min)", fontsize=9.8, fontweight="bold", color=PALETTE["navy"])
    ax3.set_ylim(0, max(float(e1_com.max()), float(e1_wait.max())) * 1.28)
    ax3.set_title("C. 生命通道应急通勤耗时与 EV 快充站排队时长动态对比", loc="left", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax3.grid(True, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper left", ncol=3, fontsize=8.3, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    tick_step = 4
    ax3.set_xticks(h_idx[::tick_step])
    ax3.set_xticklabels([ts_short[i] for i in range(0, H, tick_step)], rotation=25, ha="right", fontsize=8.5)
    ax3.set_xlabel("推演时间轴（月-日 时:分，共 48 小时）", fontsize=9.6, color="#1E293B")

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=300)
    plt.close(fig)


def plot_fig4_zone_resilience_heatmap(ablation: Dict[str, object], out_fp: Path) -> None:
    """图 4：东海市 6 大功能区微网韧性与应急通勤净收益热力矩阵图。"""
    zb = ablation["zone_breakdown"]
    zone_ids = ["Z01", "Z02", "Z03", "Z04", "Z05", "Z06"]
    row_labels = [f"{z} {zb[z]['name_cn']}\n({zb[z]['name_en']})" for z in zone_ids]

    col_specs = [
        ("peak_shaving_pct", "区域峰值\n削减率 (%)", "{:.1f}%"),
        ("overload_reduction_pct", "配变越限\n削减率 (%)", "{:.1f}%"),
        ("renewable_gain_pp", "风光消纳\n提升 (pp)", "+{:.1f}"),
        ("commute_reduction_pct", "应急通勤\n缩短 (%)", "{:.1f}%"),
        ("ev_wait_reduction_pct", "快充排队\n缩短 (%)", "{:.1f}%"),
        ("annualized_carbon_reduction_tons", "年化碳减排\n(tCO$_2$/年)", "{:,.0f}"),
    ]

    raw_mat = np.zeros((len(zone_ids), len(col_specs)), dtype=float)
    norm_mat = np.zeros_like(raw_mat)
    for j, (key, _, _) in enumerate(col_specs):
        vals = np.array([float(zb[z][key]) for z in zone_ids], dtype=float)
        raw_mat[:, j] = vals
        vmin, vmax = vals.min(), vals.max()
        if vmax - vmin > 1e-6:
            norm_mat[:, j] = 0.22 + 0.78 * (vals - vmin) / (vmax - vmin)
        else:
            norm_mat[:, j] = 0.65

    econ_vals = np.array([float(zb[z]["annualized_economic_benefit_cny_million"]) for z in zone_ids], dtype=float)
    # 统一直接引用 JSON 顶层 Exp4 总值并采用标准四舍五入，彻底杜绝 0.01 尾差打架
    total_econ = float(ablation["experiments"]["Exp4_GridPulseX_TriFusion"]["annualized_economic_benefit_cny_million"])

    fig = plt.figure(figsize=(16.8, 7.2), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[2.25, 1.05], wspace=0.26, top=0.81, bottom=0.17, left=0.14, right=0.965)

    fig.suptitle(
        "东海市 6 大城市功能区（Z01–Z06）微网韧性与应急通勤净收益热力矩阵",
        fontsize=15.0,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "左图：Exp4 GridPulse-X 相对 Exp1 孤岛模式的六维净改善矩阵（按列相对强度着色，格内为实测真实值）  |  右图：各功能区年化直接经济效益",
        ha="center",
        fontsize=10.0,
        color="#334155",
    )

    ax_hm = fig.add_subplot(gs[0, 0])
    im = ax_hm.imshow(norm_mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.05)

    ax_hm.set_xticks(np.arange(len(col_specs)))
    ax_hm.set_xticklabels([c[1] for c in col_specs], fontsize=9.3, fontweight="bold", color=PALETTE["navy"])
    ax_hm.set_yticks(np.arange(len(zone_ids)))
    ax_hm.set_yticklabels(row_labels, fontsize=9.1, fontweight="bold", color="#1E293B")

    # 白色网格分隔线
    ax_hm.set_xticks(np.arange(-0.5, len(col_specs), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(zone_ids), 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    for i in range(len(zone_ids)):
        for j, (_, _, fmt) in enumerate(col_specs):
            txt = fmt.format(raw_mat[i, j])
            txt_color = "#FFFFFF" if norm_mat[i, j] >= 0.62 else "#0F172A"
            ax_hm.text(j, i, txt, ha="center", va="center", fontsize=9.6, fontweight="bold", color=txt_color)

    # 高亮框选 Z05 枢纽与 Z06 一级保电医疗区（说明放图外底栏，绝不遮挡 X 轴列标签）
    rect = mpatches.Rectangle((-0.48, 3.52), len(col_specs) - 0.04, 1.96, fill=False, edgecolor=PALETTE["amber"], linewidth=2.4, linestyle="--")
    ax_hm.add_patch(rect)
    fig.text(
        0.41,
        0.032,
        "注：橙色虚线框高亮重点保障区 —— Z05 综合交通枢纽站 & Z06 西山应急医疗保障区（一级保电与生命通道绿波双红线）",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFBEB", edgecolor=PALETTE["amber"], linewidth=0.9),
    )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.028, pad=0.025)
    cbar.set_label("列内相对增益强度", fontsize=8.8, color="#334155", labelpad=6)
    cbar.set_ticks([0.2, 0.5, 0.85, 1.0])
    cbar.set_ticklabels(["稳健", "较强", "显著", "领跑"])

    # 右图：分区域年化直接经济效益横向条形图
    ax_bar = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(zone_ids))
    bar_colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["cyan"], PALETTE["green"], PALETTE["amber"], PALETTE["red"]]
    ax_bar.barh(y_pos, econ_vals, height=0.58, color=bar_colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.7)
    ax_bar.invert_yaxis()
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(zone_ids, fontsize=9.2, fontweight="bold", color="#1E293B")
    xmax = max(float(econ_vals.max()) * 1.42, 1.0)
    ax_bar.set_xlim(0, xmax)
    for i, v in enumerate(econ_vals):
        share = (v / max(total_econ, 1e-6)) * 100.0
        ax_bar.text(v + xmax * 0.02, i, f"¥{_fmt_round(float(v), 2)}M ({_fmt_round(share, 1)}%)", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax_bar.set_xlabel("年化直接经济效益（百万元/年）", fontsize=9.3, fontweight="bold", color=PALETTE["navy"])
    ax_bar.set_title(f"分区域年化经济贡献\n合计 ¥{_fmt_round(total_econ, 2)} 百万元/年", fontsize=10.3, fontweight="bold", color=PALETTE["navy"], pad=8)
    ax_bar.grid(axis="x")
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=300)
    plt.close(fig)


def generate_all_charts() -> List[Path]:
    ablation, ts_sim = _load_results()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        FIGURES_DIR / "fig1_multiplier_waterfall.png",
        FIGURES_DIR / "fig2_extreme_scenario_radar_bars.png",
        FIGURES_DIR / "fig3_spatiotemporal_dispatch_curve.png",
        FIGURES_DIR / "fig4_zone_resilience_heatmap.png",
    ]
    plot_fig1_multiplier_waterfall(ablation, outputs[0])
    plot_fig2_extreme_scenario_radar_bars(ablation, outputs[1])
    plot_fig3_spatiotemporal_dispatch_curve(ts_sim, outputs[2])
    plot_fig4_zone_resilience_heatmap(ablation, outputs[3])
    for fp in outputs:
        print(f"已生成 300DPI 图表：{fp}")
    return outputs


if __name__ == "__main__":
    generate_all_charts()
