/* ==========================================================================
   GridPulse-X 深空蓝交互式城市孪生调度沙盘核心引擎 (app.js)
   特性：
   1. 双模零报错数据引擎：http:// 模式优先请求 /api/dashboard-data；
      file:// 离线双击模式直接读取 window.GRIDPULSE_DATA_BUNDLE（0 CORS，0 失败请求）。
   2. 严禁硬编码虚假指标：100% 实时绑定 multiplier_ablation.json、
      zone_timeseries_sim.json 与 sanitization_audit.json。
   3. 东海市 6 大功能区 SVG + Canvas 混合拓扑沙盘（精确映射 ZONE_ADJACENCY 9 条通道）、
      动态热力光晕、暴雨积水涟漪、V2G/5G/EV 跨区流光粒子。
   4. 左右分屏实时对比（Exp1 Silo vs Exp4 数据要素×）+ 48h 可交互曲线 + 四组消融 SAMI 阶梯图
      + 原生 <dialog> 可信数据空间溯源面板与区域 48h 详情弹窗。
   ========================================================================== */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  /* 东海市 6 大功能区空间几何配置（viewBox 820x440，零碰撞布局） */
  
  const SCENARIO_EN = {
    normal: "Normal Summer Grid",
    heatwave: "Sustained Heatwave (40°C+)",
    storm_flood: "Extreme Storm & Urban Flood",
    compound: "Compound Heatwave + Storm Crisis"
  };
  const SCENARIO_DESC_EN = {
    normal: "Baseline summer grid & traffic coupling — verifying zero-penalty steady-state efficiency",
    heatwave: "Multi-day 40°C+ heatwave surging HVAC & EV fast-charge loads with PV thermal derating",
    storm_flood: "75+ mm/h cloudburst slashing PV 73.8% while road flooding triggers EV panic charging",
    compound: "Extreme back-to-back heatwave & convective storm stress-testing 6h look-ahead MPC"
  };
  const ZONE_FULL_EN = {
    Z01: "CBD Commercial Core",
    Z02: "High-Tech & 5G Innovation Park",
    Z03: "East Industrial Microgrid",
    Z04: "Riverside Residential & V2G Zone",
    Z05: "South Intermodal Transit Hub",
    Z06: "WestHill Medical & Lifeline Zone"
  };
  const TIER_DESC_EN = {
    energy_grid_sanitized: "L2 Industry Aggregate · ε=1.2 Laplace DP + Physics Conservation",
    weather_meteo_sanitized: "L1 Public Open Meteorology · Zero Personal PII",
    traffic_mobility_sanitized: "L2 Mobility Aggregate · ε=0.8 Laplace DP + Grid Generalization",
    raw_synthetic_sample: "L4 Vault Sandbox Only · Never Enters ML Modeling"
  };

  const ZONE_LAYOUT = {
    Z06: {
      id: "Z06",
      shortName: "WestHill Med",
      role: "Tier-1 Medical Lifeline Grid",
      cx: 122,
      cy: 102,
      poly: "36,46 206,42 214,148 168,166 42,158",
    },
    Z02: {
      id: "Z02",
      shortName: "Tech Park",
      role: "5G Clusters · Rooftop PV",
      cx: 412,
      cy: 74,
      poly: "316,24 508,24 516,120 322,124",
    },
    Z03: {
      id: "Z03",
      shortName: "East Ind. Grid",
      role: "Industrial BESS · Freight",
      cx: 696,
      cy: 128,
      poly: "604,68 788,68 796,192 612,188",
    },
    Z01: {
      id: "Z01",
      shortName: "CBD Core",
      role: "HVAC Peak · Fast-Charge Hub",
      cx: 380,
      cy: 196,
      poly: "290,148 472,148 476,240 294,244",
    },
    Z04: {
      id: "Z04",
      shortName: "River Resid.",
      role: "V2G Fleet · River Bridges",
      cx: 174,
      cy: 356,
      poly: "78,306 272,312 268,412 82,408",
    },
    Z05: {
      id: "Z05",
      shortName: "South Transit",
      role: "E-Bus & Rail Intermodal Hub",
      cx: 548,
      cy: 366,
      poly: "454,316 648,322 642,418 456,416",
    },
  };

  /* 东海市耦合干道视觉样式元数据（无向边按字典序键索引；实际连边动态读取 zone_timeseries_sim.json 的 metadata.zone_adjacency） */
  const CORRIDOR_META = {
    "Z01-Z02": { label: "Tech Axis", crossRiver: false, ctrl: null },
    "Z01-Z04": { label: "Donghai Bridge", crossRiver: true, ctrl: { x: 278, y: 274 }, showTag: true },
    "Z01-Z05": { label: "River Tunnel", crossRiver: true, ctrl: { x: 468, y: 278 }, showTag: true },
    "Z01-Z06": { label: "Lifeline Feeder", crossRiver: false, ctrl: { x: 252, y: 146 } },
    "Z02-Z03": { label: "Ind. Energy Link", crossRiver: false, ctrl: null },
    "Z02-Z04": { label: "Tech-River Link", crossRiver: true, ctrl: { x: 258, y: 204 } },
    "Z02-Z06": { label: "NW Tie-Line", crossRiver: false, ctrl: null },
    "Z03-Z04": { label: "East River Link", crossRiver: true, ctrl: { x: 486, y: 294 } },
    "Z03-Z05": { label: "East Freight", crossRiver: true, ctrl: { x: 652, y: 266 } },
    "Z04-Z05": { label: "River-Hub Express", crossRiver: false, ctrl: null },
    "Z04-Z06": { label: "EMS Rescue Line", crossRiver: true, ctrl: { x: 118, y: 235 } },
    "Z05-Z06": { label: "Greenwave Corridor", crossRiver: true, ctrl: { x: 224, y: 256 } },
  };

  /* 默认兜底权威邻接边（与上游数据加载后由 metadata.zone_adjacency 自动覆盖同步） */
  const DEFAULT_CORRIDOR_KEYS = [
    "Z01-Z02",
    "Z01-Z04",
    "Z01-Z05",
    "Z01-Z06",
    "Z02-Z03",
    "Z02-Z04",
    "Z03-Z04",
    "Z04-Z05",
    "Z05-Z06",
  ];

  function buildCorridorListFromAdjacency(adjMap) {
    const seen = new Set();
    const list = [];
    const addPair = (u, v) => {
      if (!ZONE_LAYOUT[u] || !ZONE_LAYOUT[v] || u === v) return;
      const [a, b] = u < v ? [u, v] : [v, u];
      const key = `${a}-${b}`;
      if (seen.has(key)) return;
      seen.add(key);
      const meta = CORRIDOR_META[key] || { label: `${a}↔${b}`, crossRiver: false, ctrl: null };
      list.push({ from: a, to: b, key, ...meta });
    };

    if (adjMap && typeof adjMap === "object" && Object.keys(adjMap).length > 0) {
      Object.entries(adjMap).forEach(([u, nbrs]) => {
        if (nbrs && typeof nbrs === "object") {
          Object.entries(nbrs).forEach(([v, w]) => {
            if (Number(w) > 0) addPair(u, v);
          });
        }
      });
    }
    if (list.length === 0) {
      DEFAULT_CORRIDOR_KEYS.forEach((k) => {
        const [a, b] = k.split("-");
        addPair(a, b);
      });
    }
    return list;
  }

  const ZONE_ORDER = ["Z01", "Z02", "Z03", "Z04", "Z05", "Z06"];
  const SPEED_STEPS = [1, 2, 4];

  const state = {
    payload: null,
    dataOrigin: "loading",
    corridors: buildCorridorListFromAdjacency(null),
    scenario: "compound",
    hourIdx: 24,
    mapMode: "exp4", // "exp4" | "exp1"
    selectedZone: "Z06",
    tsMetric: "load", // "load" | "commute" | "renewable" | "carbon"
    samiMetric: "extreme_mae_reduction",
    isPlaying: false,
    speedIndex: 0,
    playTimer: null,
    particles: [],
    rainDrops: [],
    animFrameId: null,
    lastFrameTime: 0,
    tsHitCache: null,
  };

  /* ==================== 工具函数 ==================== */
  const $ = (id) => document.getElementById(id);

  function fmtNum(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const num = Number(val);
    const factor = Math.pow(10, digits);
    const rounded = Math.round((num + Math.sign(num) * 1e-9) * factor) / factor;
    return rounded.toFixed(digits);
  }

  function fmtInt(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Math.round(Number(val)).toLocaleString("zh-CN");
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function quadPoint(p0, ctrl, p1, t) {
    if (!ctrl) {
      return {
        x: p0.x + (p1.x - p0.x) * t,
        y: p0.y + (p1.y - p0.y) * t,
      };
    }
    const mt = 1 - t;
    return {
      x: mt * mt * p0.x + 2 * mt * t * ctrl.x + t * t * p1.x,
      y: mt * mt * p0.y + 2 * mt * t * ctrl.y + t * t * p1.y,
    };
  }

  function isInsideAnyZoneCard(pt) {
    for (const zid of ZONE_ORDER) {
      const cfg = ZONE_LAYOUT[zid];
      if (Math.abs(pt.x - cfg.cx) <= 78 && Math.abs(pt.y - cfg.cy) <= 41) {
        return true;
      }
    }
    return false;
  }

  function loadColorForRatio(ratioPct, isOverload) {
    if (isOverload || ratioPct >= 90) {
      return { stroke: "#f43f5e", fill: "rgba(244, 63, 94, 0.24)", text: "#fecdd3", level: "crit" };
    }
    if (ratioPct >= 75) {
      return { stroke: "#fbbf24", fill: "rgba(251, 191, 36, 0.18)", text: "#fde68a", level: "warn" };
    }
    return { stroke: "#22d3ee", fill: "rgba(14, 165, 233, 0.16)", text: "#a7f3d0", level: "safe" };
  }

  function isRealDataReady() {
    return Boolean(
      state.payload &&
        state.payload.ablation &&
        state.payload.timeseries &&
        state.payload.timeseries.scenarios &&
        state.payload.sanitization
    );
  }

  function getCurrentScenarioData() {
    if (!isRealDataReady()) return null;
    const scs = state.payload.timeseries.scenarios;
    return scs[state.scenario] || scs.compound || scs.normal || Object.values(scs)[0] || null;
  }

  function pickHighlightHour(scData) {
    if (!scData || !Array.isArray(scData.city_series) || scData.city_series.length === 0) return 0;
    let bestIdx = Math.min(18, scData.city_series.length - 1);
    let bestScore = -1e9;
    scData.city_series.forEach((row, idx) => {
      const ovlGap = (row.exp1_overload_zones - row.exp4_overload_zones) * 45;
      const loadGap = row.exp1_net_load_mw - row.exp4_net_load_mw;
      const commGap = (row.exp1_commute_min - row.exp4_commute_min) * 3.5;
      const rainBonus = Math.min(row.rainfall_mm_h || 0, 60) * 0.4;
      const score = ovlGap + loadGap + commGap + rainBonus;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }

  /* ==================== 双模真数据加载（0 CORS 保障） ==================== */
  async function loadDashboardData() {
    const isFileProtocol = window.location.protocol === "file:";

    if (!isFileProtocol) {
      try {
        const resp = await fetch("/api/dashboard-data", { cache: "no-store" });
        if (resp.ok) {
          const json = await resp.json();
          if (json && typeof json === "object") {
            state.payload = json;
            state.dataOrigin = "api";
            return;
          }
        }
      } catch (_err) {
        // 回退到离线数据束，不向控制台抛错
      }
    }

    if (window.GRIDPULSE_DATA_BUNDLE && typeof window.GRIDPULSE_DATA_BUNDLE === "object") {
      state.payload = window.GRIDPULSE_DATA_BUNDLE;
      state.dataOrigin = isFileProtocol ? "offline_bundle" : "fallback_bundle";
    } else {
      state.payload = {
        data_mode: "awaiting_upstream",
        sources_status: {
          multiplier_ablation: false,
          zone_timeseries_sim: false,
          sanitization_audit: false,
        },
        ablation: null,
        timeseries: null,
        sanitization: null,
      };
      state.dataOrigin = "missing";
    }
  }

  /* ==================== 初始化 SVG 城市拓扑骨架 ==================== */
  function buildCitySvgScaffold() {
    const corridorsLayer = $("corridorsLayer");
    const zonesLayer = $("zonesLayer");
    corridorsLayer.innerHTML = "";
    zonesLayer.innerHTML = "";

    // 1. 绘制严格对齐 metadata.zone_adjacency 的能源-交通耦合走廊与跨江桥隧
    state.corridors.forEach((c, idx) => {
      const a = ZONE_LAYOUT[c.from];
      const b = ZONE_LAYOUT[c.to];
      const g = document.createElementNS(SVG_NS, "g");
      g.setAttribute("data-corridor-idx", String(idx));
      g.setAttribute("data-corridor-key", c.key);

      const d = c.ctrl
        ? `M ${a.cx} ${a.cy} Q ${c.ctrl.x} ${c.ctrl.y} ${b.cx} ${b.cy}`
        : `M ${a.cx} ${a.cy} L ${b.cx} ${b.cy}`;

      // 外发光底线
      const basePath = document.createElementNS(SVG_NS, "path");
      basePath.setAttribute("d", d);
      basePath.setAttribute("fill", "none");
      basePath.setAttribute("stroke", c.crossRiver ? "rgba(56, 189, 248, 0.34)" : "rgba(56, 189, 248, 0.22)");
      basePath.setAttribute("stroke-width", c.crossRiver ? "5.0" : "3.0");
      basePath.setAttribute("stroke-linecap", "round");
      basePath.classList.add("corridor-base");

      // 中心能源脉络虚线
      const corePath = document.createElementNS(SVG_NS, "path");
      corePath.setAttribute("d", d);
      corePath.setAttribute("fill", "none");
      corePath.setAttribute("stroke", c.crossRiver ? "rgba(125, 211, 252, 0.72)" : "rgba(56, 189, 248, 0.52)");
      corePath.setAttribute("stroke-width", "1.4");
      corePath.setAttribute("stroke-dasharray", c.crossRiver ? "7 5" : "4 5");
      corePath.classList.add("corridor-core");

      g.appendChild(basePath);
      g.appendChild(corePath);

      // 仅对关键跨江桥隧显示精巧标签，避免文字过密
      if (c.showTag) {
        const mid = quadPoint({ x: a.cx, y: a.cy }, c.ctrl, { x: b.cx, y: b.cy }, 0.52);
        const pill = document.createElementNS(SVG_NS, "rect");
        pill.setAttribute("x", String(mid.x - 35));
        pill.setAttribute("y", String(mid.y - 9));
        pill.setAttribute("width", "70");
        pill.setAttribute("height", "16");
        pill.setAttribute("rx", "8");
        pill.setAttribute("fill", "rgba(4, 14, 32, 0.86)");
        pill.setAttribute("stroke", "rgba(56, 189, 248, 0.42)");
        pill.setAttribute("stroke-width", "0.8");

        const txt = document.createElementNS(SVG_NS, "text");
        txt.setAttribute("x", String(mid.x));
        txt.setAttribute("y", String(mid.y + 2.5));
        txt.setAttribute("text-anchor", "middle");
        txt.classList.add("bridge-tag");
        txt.textContent = c.label;

        g.appendChild(pill);
        g.appendChild(txt);
      }

      corridorsLayer.appendChild(g);
    });

    // 2. 绘制 6 大功能区多边形热力块 + 遥测信息卡片
    ZONE_ORDER.forEach((zid) => {
      const cfg = ZONE_LAYOUT[zid];
      const g = document.createElementNS(SVG_NS, "g");
      g.setAttribute("id", `zoneNode_${zid}`);
      g.setAttribute("data-zone", zid);
      g.setAttribute("role", "button");
      g.setAttribute("tabindex", "0");
      g.setAttribute("aria-label", `${zid} ${cfg.shortName} — click for 48h telemetry`);
      g.classList.add("zone-node");

      // 功能区多边形热力底盘
      const poly = document.createElementNS(SVG_NS, "polygon");
      poly.setAttribute("points", cfg.poly);
      poly.setAttribute("fill", "rgba(14, 165, 233, 0.14)");
      poly.setAttribute("stroke", "rgba(56, 189, 248, 0.42)");
      poly.setAttribute("stroke-width", "1.4");
      poly.classList.add("zone-poly");

      // 积水内涝警示外框环（环绕卡片外沿，不穿文字）
      const cardW = 148;
      const cardH = 74;
      const cardX = cfg.cx - cardW / 2;
      const cardY = cfg.cy - cardH / 2;

      const floodRing = document.createElementNS(SVG_NS, "rect");
      floodRing.setAttribute("x", String(cardX - 8));
      floodRing.setAttribute("y", String(cardY - 8));
      floodRing.setAttribute("width", String(cardW + 16));
      floodRing.setAttribute("height", String(cardH + 16));
      floodRing.setAttribute("rx", "14");
      floodRing.setAttribute("fill", "rgba(56, 189, 248, 0.08)");
      floodRing.setAttribute("stroke", "#38bdf8");
      floodRing.setAttribute("stroke-width", "1.4");
      floodRing.setAttribute("stroke-dasharray", "6 4");
      floodRing.setAttribute("opacity", "0");
      floodRing.classList.add("zone-flood-ring");

      // 选中高亮外框

      const selRect = document.createElementNS(SVG_NS, "rect");
      selRect.setAttribute("x", String(cardX - 4));
      selRect.setAttribute("y", String(cardY - 4));
      selRect.setAttribute("width", String(cardW + 8));
      selRect.setAttribute("height", String(cardH + 8));
      selRect.setAttribute("rx", "12");
      selRect.setAttribute("fill", "none");
      selRect.setAttribute("stroke", "#22d3ee");
      selRect.setAttribute("stroke-width", "2");
      selRect.setAttribute("filter", "url(#neonGlowCyan)");
      selRect.classList.add("zone-ring-select");

      // 区域遥测主卡片
      const card = document.createElementNS(SVG_NS, "rect");
      card.setAttribute("x", String(cardX));
      card.setAttribute("y", String(cardY));
      card.setAttribute("width", String(cardW));
      card.setAttribute("height", String(cardH));
      card.setAttribute("rx", "9");
      card.setAttribute("fill", "rgba(5, 16, 36, 0.88)");
      card.setAttribute("stroke", "rgba(56, 189, 248, 0.50)");
      card.setAttribute("stroke-width", "1.4");
      card.classList.add("zone-card-bg");

      // 区号徽标 + 名称
      const idText = document.createElementNS(SVG_NS, "text");
      idText.setAttribute("x", String(cardX + 9));
      idText.setAttribute("y", String(cardY + 17));
      idText.classList.add("zone-card-id");
      idText.textContent = zid;

      const nameText = document.createElementNS(SVG_NS, "text");
      nameText.setAttribute("x", String(cardX + 36));
      nameText.setAttribute("y", String(cardY + 17));
      nameText.classList.add("zone-card-title");
      nameText.textContent = cfg.shortName;

      // 实时状态小圆点
      const statusDot = document.createElementNS(SVG_NS, "circle");
      statusDot.setAttribute("cx", String(cardX + cardW - 12));
      statusDot.setAttribute("cy", String(cardY + 13));
      statusDot.setAttribute("r", "4.5");
      statusDot.setAttribute("fill", "#34d399");
      statusDot.classList.add("zone-status-dot");

      // 负荷 + 负载率主行
      const loadText = document.createElementNS(SVG_NS, "text");
      loadText.setAttribute("x", String(cardX + 9));
      loadText.setAttribute("y", String(cardY + 37));
      loadText.classList.add("zone-card-metric");
      loadText.textContent = "-- MW · --%";

      // 负载进度条背景与填充
      const barBg = document.createElementNS(SVG_NS, "rect");
      barBg.setAttribute("x", String(cardX + 9));
      barBg.setAttribute("y", String(cardY + 44));
      barBg.setAttribute("width", String(cardW - 18));
      barBg.setAttribute("height", "5");
      barBg.setAttribute("rx", "2.5");
      barBg.setAttribute("fill", "rgba(148, 163, 184, 0.20)");

      const barFill = document.createElementNS(SVG_NS, "rect");
      barFill.setAttribute("x", String(cardX + 9));
      barFill.setAttribute("y", String(cardY + 44));
      barFill.setAttribute("width", "40");
      barFill.setAttribute("height", "5");
      barFill.setAttribute("rx", "2.5");
      barFill.setAttribute("fill", "#22d3ee");
      barFill.classList.add("zone-bar-fill");

      // 底部副遥测（通勤 / V2G / 5G / 积水）
      const subText = document.createElementNS(SVG_NS, "text");
      subText.setAttribute("x", String(cardX + 9));
      subText.setAttribute("y", String(cardY + 64));
      subText.classList.add("zone-card-sub");
      subText.textContent = "ETA --m · SOC --%";

      g.appendChild(poly);
      g.appendChild(floodRing);
      g.appendChild(selRect);
      g.appendChild(card);
      g.appendChild(idText);
      g.appendChild(nameText);
      g.appendChild(statusDot);
      g.appendChild(loadText);
      g.appendChild(barBg);
      g.appendChild(barFill);
      g.appendChild(subText);

      const handleSelect = () => {
        state.selectedZone = zid;
        renderAll();
      };
      g.addEventListener("click", handleSelect);
      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          handleSelect();
        }
      });

      zonesLayer.appendChild(g);
    });
  }

  /* ==================== 粒子与气候效果 Canvas ==================== */
  function initParticles() {
    state.particles = [];
    state.corridors.forEach((c, idx) => {
      for (let i = 0; i < 4; i++) {
        state.particles.push({
          corridorIdx: idx,
          t: Math.random(),
          speed: 0.14 + Math.random() * 0.14,
          kind: i % 2 === 0 ? "energy" : "mobility",
          dir: 1,
        });
      }
    });
    state.rainDrops = [];
    for (let i = 0; i < 72; i++) {
      state.rainDrops.push({
        x: Math.random() * 820,
        y: Math.random() * 440,
        len: 8 + Math.random() * 10,
        vy: 240 + Math.random() * 160,
      });
    }
  }

  function startAnimationLoop() {
    const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      drawFlowOverlay(0);
      return;
    }
    const tick = (now) => {
      const dt = state.lastFrameTime ? Math.min((now - state.lastFrameTime) / 1000, 0.06) : 0.016;
      state.lastFrameTime = now;
      drawFlowOverlay(dt);
      state.animFrameId = window.requestAnimationFrame(tick);
    };
    state.animFrameId = window.requestAnimationFrame(tick);
  }

  function drawFlowOverlay(dt) {
    const canvas = $("flowCanvas");
    const frame = $("twinCanvasFrame");
    if (!canvas || !frame) return;

    const rect = frame.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    // 匹配 SVG preserveAspectRatio="xMidYMid meet" 的坐标映射
    const scale = Math.min(rect.width / 820, rect.height / 440);
    const offsetX = (rect.width - 820 * scale) / 2;
    const offsetY = (rect.height - 440 * scale) / 2;
    const toPx = (pt) => ({ x: offsetX + pt.x * scale, y: offsetY + pt.y * scale });

    const scData = getCurrentScenarioData();
    const h = scData ? clamp(state.hourIdx, 0, scData.city_series.length - 1) : 0;
    const cityRow = scData ? scData.city_series[h] : null;
    const isExp4 = state.mapMode === "exp4";

    // 1. 气候微氛围（热浪暖晕 / 暴雨斜雨丝）
    if (cityRow) {
      if (cityRow.temp_c >= 36) {
        const heatAlpha = clamp((cityRow.temp_c - 35) / 12, 0.04, 0.16);
        const grad = ctx.createRadialGradient(
          rect.width * 0.5,
          rect.height * 0.35,
          20,
          rect.width * 0.5,
          rect.height * 0.45,
          rect.width * 0.62
        );
        grad.addColorStop(0, `rgba(251, 146, 60, ${heatAlpha})`);
        grad.addColorStop(1, "rgba(251, 146, 60, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, rect.width, rect.height);
      }

      if (cityRow.rainfall_mm_h >= 4) {
        const dropCount = Math.min(state.rainDrops.length, Math.round(16 + cityRow.rainfall_mm_h * 0.85));
        ctx.strokeStyle = "rgba(125, 211, 252, 0.28)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        for (let i = 0; i < dropCount; i++) {
          const d = state.rainDrops[i];
          d.y += d.vy * dt;
          d.x -= d.vy * 0.22 * dt;
          if (d.y > 440) {
            d.y = -12;
            d.x = Math.random() * 880;
          }
          if (d.x < -20) d.x += 860;
          const p = toPx({ x: d.x, y: d.y });
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p.x - d.len * 0.22 * scale, p.y + d.len * scale);
        }
        ctx.stroke();
      }
    }

    // 2. 沿动态耦合通道发射能源/V2G 与 EV分流/绿波流光粒子
    state.particles.forEach((p) => {
      const c = state.corridors[p.corridorIdx];
      if (!c) return;
      const zA = scData && scData.zones[c.from] ? scData.zones[c.from][h] : null;
      const zB = scData && scData.zones[c.to] ? scData.zones[c.to][h] : null;

      let dir = 1;
      let color = isExp4 ? "#22d3ee" : "#f59e0b";
      let speedMul = isExp4 ? 1.15 : 0.65;
      let radius = 2.6;

      if (isExp4 && zA && zB) {
        if (p.kind === "mobility") {
          color = "#34d399";
          // 按真实 EV 跨区净流入方向决定流动方向
          const diffEv = (zB.exp4_ev_net_flow_mw || 0) - (zA.exp4_ev_net_flow_mw || 0);
          dir = diffEv >= 0 ? 1 : -1;
          speedMul = 1.1 + Math.min(Math.abs(diffEv) * 0.12, 0.9);
        } else {
          // 电力/V2G 支援从低负载或高 V2G 区流向高负载区
          const supportA = (zA.exp4_p_v2g_mw || 0) + (zA.exp4_p_dis_mw || 0);
          const supportB = (zB.exp4_p_v2g_mw || 0) + (zB.exp4_p_dis_mw || 0);
          dir = supportA >= supportB ? 1 : -1;
          color = "#22d3ee";
          radius = supportA + supportB > 8 ? 3.2 : 2.5;
        }
      } else if (!isExp4 && zA && zB) {
        const congested = (zA.exp1_overload || zB.exp1_overload);
        color = congested ? "#fb7185" : "#f59e0b";
        speedMul = congested ? 0.35 : 0.6;
        radius = congested ? 3.0 : 2.2;
      }

      p.t += dt * p.speed * speedMul * dir;
      if (p.t > 1) p.t -= 1;
      if (p.t < 0) p.t += 1;

      const a = ZONE_LAYOUT[c.from];
      const b = ZONE_LAYOUT[c.to];
      const pt = quadPoint({ x: a.cx, y: a.cy }, c.ctrl, { x: b.cx, y: b.cy }, p.t);
      if (isInsideAnyZoneCard(pt)) return;
      const tailT = clamp(p.t - 0.055 * dir, 0, 1);
      const ptTail = quadPoint({ x: a.cx, y: a.cy }, c.ctrl, { x: b.cx, y: b.cy }, tailT);
      if (isInsideAnyZoneCard(ptTail)) return;

      const sPt = toPx(pt);
      const sTail = toPx(ptTail);

      // 流光尾迹
      const grad = ctx.createLinearGradient(sTail.x, sTail.y, sPt.x, sPt.y);
      grad.addColorStop(0, "rgba(34, 211, 238, 0)");
      grad.addColorStop(1, color);
      ctx.strokeStyle = grad;
      ctx.lineWidth = radius * 1.15;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(sTail.x, sTail.y);
      ctx.lineTo(sPt.x, sPt.y);
      ctx.stroke();

      // 粒子光核
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(sPt.x, sPt.y, radius * 0.58, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  /* ==================== 核心渲染：全屏数据绑定 ==================== */
  function renderAll() {
    renderHeaderAndTrust();

    const banner = $("awaitingBanner");
    if (!isRealDataReady()) {
      banner.hidden = false;
      const st = (state.payload && state.payload.sources_status) || {};
      $("awaitingDetail").textContent =
        `Upstream telemetry: ablation=${st.multiplier_ablation ? "OK" : "WAIT"}, timeseries=${st.zone_timeseries_sim ? "OK" : "WAIT"}, audit=${st.sanitization_audit ? "OK" : "WAIT"}.`;
      return;
    }
    banner.hidden = true;

    const scData = getCurrentScenarioData();
    if (!scData) return;
    state.hourIdx = clamp(state.hourIdx, 0, scData.city_series.length - 1);

    renderTimelineAndMeteo(scData);
    renderCityMapAndZones(scData);
    renderZoneQuickStrip(scData);
    renderZoneInspector(scData);
    renderSplitComparison(scData);
    renderTimeseriesChart(scData);
    renderSamiChartAndTable();
    renderTrustModalContent();
  }

  function renderHeaderAndTrust() {
    const modeTag = $("dataModeTag");
    if (state.dataOrigin === "api") {
      modeTag.textContent = "Live API Telemetry";
    } else if (state.dataOrigin === "offline_bundle") {
      modeTag.textContent = "Verified Static Bundle";
    } else if (state.dataOrigin === "fallback_bundle") {
      modeTag.textContent = "Live Verified Bundle";
    } else {
      modeTag.textContent = "Awaiting Data";
    }

    const san = state.payload && state.payload.sanitization;
    if (san) {
      $("hdrComplianceStatus").textContent = `AUDIT ${san.compliance_status || "PASS"}`;
      $("hdrEpsilon").textContent = `ε = ${fmtNum(san.epsilon, 1)}`;
      $("hdrKAnon").textContent = `k = ${san.k_anonymity} (l=${san.l_diversity})`;
      $("hdrPii").textContent = `0 PII (${fmtNum(san.pii_removal_rate_pct, 0)}%)`;

      const decl = san.data_provenance_declaration && san.data_provenance_declaration.statement_cn;
      if (decl) {
        // Keep English compliance notice from HTML
      }
    }

    // 同步情景按钮激活态
    document.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.scenario === state.scenario);
    });
    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.mapMode === state.mapMode);
    });
  }

  function renderTimelineAndMeteo(scData) {
    const h = state.hourIdx;
    const row = scData.city_series[h];
    const slider = $("timeSlider");
    slider.max = String(scData.city_series.length - 1);
    slider.value = String(h);

    $("clockTimestamp").textContent = row.timestamp;
    $("clockHourBadge").textContent = `T+${String(h).padStart(2, "0")}h / ${scData.city_series.length}h`;
    $("scenarioDescLine").textContent = `${scData.label_cn} · ${scData.description_cn}`;

    const tempEl = $("meteoTemp");
    const rainEl = $("meteoRain");
    const solarEl = $("meteoSolar");
    tempEl.textContent = `Temp ${fmtNum(row.temp_c, 1)}°C`;
    rainEl.textContent = `Rain ${fmtNum(row.rainfall_mm_h, 1)} mm/h`;
    solarEl.textContent = `Solar ${fmtNum(row.solar_irradiance_wm2, 0)} W/m²`;

    tempEl.classList.toggle("is-alert", row.temp_c >= 36);
    rainEl.classList.toggle("is-alert", row.rainfall_mm_h >= 20);
  }

  function renderCityMapAndZones(scData) {
    const h = state.hourIdx;
    const isExp4 = state.mapMode === "exp4";
    const cityRow = scData.city_series[h];
    const ovlZones = isExp4 ? cityRow.exp4_overload_zones : cityRow.exp1_overload_zones;

    $("mapViewBadge").textContent = isExp4 ? "View: Tri-Fusion Exp4" : "View: Silo Mode Exp1";
    const chip = $("mapLiveStatusChip");
    if (ovlZones > 0) {
      chip.textContent = `${isExp4 ? "Tri-Fusion" : "Silo Mode"}: ${ovlZones} Zone(s) Overloaded`;
      chip.classList.add("is-danger");
    } else {
      chip.textContent = `${isExp4 ? "GridPulse-X Shield" : "Silo Mode"}: All 6 Zones Safe`;
      chip.classList.remove("is-danger");
    }

    ZONE_ORDER.forEach((zid) => {
      const zRow = scData.zones[zid][h];
      const node = $(`zoneNode_${zid}`);
      if (!node || !zRow) return;

      const loadMw = isExp4 ? zRow.exp4_net_load_mw : zRow.exp1_net_load_mw;
      const ratioPct = isExp4 ? zRow.exp4_load_ratio_pct : zRow.exp1_load_ratio_pct;
      const isOvl = isExp4 ? zRow.exp4_overload : zRow.exp1_overload;
      const commute = isExp4 ? zRow.exp4_commute_min : zRow.exp1_commute_min;
      const soc = isExp4 ? zRow.exp4_soc_pct : zRow.exp1_soc_pct;
      const flood = zRow.flooded_road_ratio || 0;
      const palette = loadColorForRatio(ratioPct, isOvl);

      node.classList.toggle("is-selected", state.selectedZone === zid);

      const poly = node.querySelector(".zone-poly");
      poly.setAttribute("fill", palette.fill);
      poly.setAttribute("stroke", palette.stroke);
      poly.classList.toggle("pulse-overload", Boolean(isOvl));

      const cardBg = node.querySelector(".zone-card-bg");
      cardBg.setAttribute("stroke", isOvl ? "#f43f5e" : palette.stroke);
      cardBg.setAttribute("stroke-width", isOvl ? "2.0" : "1.3");

      const statusDot = node.querySelector(".zone-status-dot");
      statusDot.setAttribute("fill", palette.stroke);

      const floodRing = node.querySelector(".zone-flood-ring");
      floodRing.setAttribute("opacity", flood >= 0.04 ? String(clamp(0.35 + flood * 1.4, 0.35, 0.92)) : "0");

      const loadText = node.querySelector(".zone-card-metric");
      loadText.textContent = `${fmtNum(loadMw, 1)} MW · ${fmtNum(ratioPct, 0)}%`;
      loadText.setAttribute("fill", palette.text);

      const barFill = node.querySelector(".zone-bar-fill");
      const maxBarW = 130;
      barFill.setAttribute("width", String(clamp((ratioPct / 105) * maxBarW, 6, maxBarW)));
      barFill.setAttribute("fill", palette.stroke);

      const subText = node.querySelector(".zone-card-sub");
      if (flood >= 0.05) {
        subText.textContent = `Flood ${fmtNum(flood * 100, 0)}% · ETA ${fmtNum(commute, 1)}m`;
      } else if (isExp4 && (zRow.exp4_p_v2g_mw > 0.3 || zRow.exp4_p_5g_shed_mw > 0.3)) {
        subText.textContent = `V2G ${fmtNum(zRow.exp4_p_v2g_mw, 1)} · 5G-${fmtNum(zRow.exp4_p_5g_shed_mw, 1)}MW`;
      } else {
        subText.textContent = `ETA ${fmtNum(commute, 1)}m · SOC ${fmtNum(soc, 0)}%`;
      }
    });
  }

  function renderZoneQuickStrip(scData) {
    const strip = $("zoneQuickStrip");
    const h = state.hourIdx;
    const isExp4 = state.mapMode === "exp4";
    strip.innerHTML = "";

    ZONE_ORDER.forEach((zid) => {
      const cfg = ZONE_LAYOUT[zid];
      const zRow = scData.zones[zid][h];
      const ratio = isExp4 ? zRow.exp4_load_ratio_pct : zRow.exp1_load_ratio_pct;
      const isOvl = isExp4 ? zRow.exp4_overload : zRow.exp1_overload;
      const col = loadColorForRatio(ratio, isOvl);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `zone-pill-btn${state.selectedZone === zid ? " is-selected" : ""}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(state.selectedZone === zid));
      btn.innerHTML =
        `<span class="zp-top"><span style="color:${col.stroke}">${zid}</span><span style="color:${col.text}">${fmtNum(ratio, 0)}%</span></span>` +
        `<span class="zp-name">${cfg.shortName}</span>`;
      btn.addEventListener("click", () => {
        state.selectedZone = zid;
        renderAll();
      });
      strip.appendChild(btn);
    });
  }

  function renderZoneInspector(scData) {
    const zid = state.selectedZone;
    const h = state.hourIdx;
    const cfg = ZONE_LAYOUT[zid];
    const zRow = scData.zones[zid][h];
    const zMeta = (state.payload.ablation.zone_breakdown || {})[zid];

    $("insZoneId").textContent = zid;
    $("insZoneName").textContent = zMeta ? zMeta.name_cn : cfg.shortName;
    $("insZoneRole").textContent = cfg.role;

    const loadDiff = zRow.exp1_net_load_mw - zRow.exp4_net_load_mw;
    $("insLoadCompare").textContent = `${fmtNum(zRow.exp1_net_load_mw, 1)} → ${fmtNum(zRow.exp4_net_load_mw, 1)} MW`;
    $("insLoadRatio").textContent =
      `Ratio ${fmtNum(zRow.exp1_load_ratio_pct, 1)}% → ${fmtNum(zRow.exp4_load_ratio_pct, 1)}%` + (loadDiff >= 0 ? ` (-${fmtNum(loadDiff, 1)} MW)` : ` (Pre-chg +${fmtNum(-loadDiff, 1)} MW)`);

    const commSave = zRow.exp1_commute_min - zRow.exp4_commute_min;
    $("insCommuteCompare").textContent = `${fmtNum(zRow.exp1_commute_min, 1)} → ${fmtNum(zRow.exp4_commute_min, 1)} min`;
    $("insCongestion").textContent =
      `Cong ${fmtNum(zRow.exp1_congestion, 1)}→${fmtNum(zRow.exp4_congestion, 1)} · Flood ${fmtNum(zRow.flooded_road_ratio * 100, 1)}%` + (commSave > 0.2 ? ` · -${fmtNum(commSave, 1)}m` : "");

    const storNet = zRow.exp4_p_dis_mw - zRow.exp4_p_chg_mw;
    const storTag = storNet >= 0 ? `Dis ${fmtNum(storNet, 1)}` : `Chg ${fmtNum(-storNet, 1)}`;
    $("insFlexPower").textContent = `BESS ${storTag} · V2G ${fmtNum(zRow.exp4_p_v2g_mw, 1)} · 5G ${fmtNum(zRow.exp4_p_5g_shed_mw, 1)} MW`;
    $("insSocWait").textContent =
      `SOC ${fmtNum(zRow.exp4_soc_pct, 1)}% · EV Wait ${fmtNum(zRow.exp1_ev_wait_min, 1)}→${fmtNum(zRow.exp4_ev_wait_min, 1)}m`;

    $("insZoneImpact").textContent = `-${fmtNum(zRow.cum_carbon_saved_tons, 1)} tCO₂ · $${fmtNum(zRow.cum_economic_saved_cny_thousand / 7.2, 1)}k`;

    let hint = "Tri-source convex MPC tracking steady optimum";
    if (zRow.exp4_p_chg_mw > 1.0) {
      hint = `Proactive pre-crisis BESS charging +${fmtNum(zRow.exp4_p_chg_mw, 1)} MW`;
    } else if (zRow.exp4_ev_net_flow_mw < -0.5) {
      hint = `Rerouting ${fmtNum(-zRow.exp4_ev_net_flow_mw, 1)} MW EV load to safe adjacent zones`;
    } else if (zRow.exp4_ev_net_flow_mw > 0.5) {
      hint = `Absorbing +${fmtNum(zRow.exp4_ev_net_flow_mw, 1)} MW redirected EV demand with clean PV`;
    } else if (zRow.exp4_p_v2g_mw > 0.5 || zRow.exp4_p_5g_shed_mw > 0.5) {
      hint = `Joint V2G + 5G tidal peak shaving protecting substation margin`;
    }
    $("insDispatchHint").textContent = hint;
  }

  function renderSplitComparison(scData) {
    const h = state.hourIdx;
    const row = scData.city_series[h];
    const ablation = state.payload.ablation;
    const mp = ablation.multiplier_proof;
    const exp4Global = ablation.experiments.Exp4_GridPulseX_TriFusion;
    const scSummary = (ablation.scenario_breakdown || {})[state.scenario] || {};

    // 顶部 SAMI 金色勋章
    $("samiHeadlineVal").textContent = `${fmtNum(mp.composite_core_sami, 2)}×`;
    $("samiMedal").title =
      `Core SAMI = ${fmtNum(mp.composite_core_sami, 4)} (MAE ${fmtNum(mp.extreme_mae_reduction.sami, 2)}×, Peak Shave ${fmtNum(mp.peak_load_shaving.sami, 2)}×, Commute ${fmtNum(mp.emergency_commute_reduction.sami, 2)}×)`;

    // 左屏 Exp1 Silo
    const cap = row.city_grid_capacity_mw || 500;
    const safeLine = row.city_safe_threshold_mw || cap * 0.9;
    $("exp1LoadVal").textContent = fmtNum(row.exp1_net_load_mw, 1);
    $("exp1LoadBar").style.width = `${clamp((row.exp1_net_load_mw / cap) * 100, 4, 100)}%`;
    $("exp1PeakFoot").textContent = `Peak ${fmtNum(scSummary.exp1_peak_load_mw, 1)} MW · Cap ${fmtNum(cap, 0)} MW`;
    $("exp1RenVal").textContent = `${fmtNum(row.exp1_ren_util_pct, 1)}%`;
    $("exp1CommuteVal").textContent = `${fmtNum(row.exp1_commute_min, 1)} min`;
    $("exp1EvWaitVal").textContent = `${fmtNum(row.exp1_ev_wait_min, 1)} min`;
    $("exp1SocVal").textContent = `${fmtNum(row.exp1_avg_soc_pct, 1)}%`;
    $("exp1ScenarioOverload").textContent = `${scSummary.exp1_overload_risk_hours ?? "--"} zone-hrs`;

    const lamp1 = $("exp1OverloadLamp");
    if (row.exp1_overload_zones > 0) {
      lamp1.textContent = `${row.exp1_overload_zones} Overloaded`;
      lamp1.className = "overload-lamp lamp-danger";
    } else {
      lamp1.textContent = "Nominal";
      lamp1.className = "overload-lamp lamp-safe";
    }

    // 右屏 Exp4 数据要素×
    const loadDiff = row.exp1_net_load_mw - row.exp4_net_load_mw;
    const loadDiffPct = row.exp1_net_load_mw > 0 ? (loadDiff / row.exp1_net_load_mw) * 100 : 0;
    $("exp4LoadVal").textContent = fmtNum(row.exp4_net_load_mw, 1);
    $("deltaLoadChip").textContent = loadDiff >= 0 ? `↓ ${fmtNum(loadDiffPct, 1)}%` : `Chg +${fmtNum(-loadDiff, 1)}MW`;
    $("exp4LoadBar").style.width = `${clamp((row.exp4_net_load_mw / cap) * 100, 4, 100)}%`;
    $("exp4PeakFoot").textContent = `Shaved ${fmtNum(scSummary.peak_shaving_pct, 1)}% · Limit ${fmtNum(safeLine, 0)} MW`;

    const renDiff = row.exp4_ren_util_pct - row.exp1_ren_util_pct;
    $("exp4RenVal").textContent = `${fmtNum(row.exp4_ren_util_pct, 1)}%`;
    $("deltaRenChip").textContent = `${renDiff >= 0 ? "+" : ""}${fmtNum(renDiff, 1)} pp`;

    const commDropPct = row.exp1_commute_min > 0 ? ((row.exp1_commute_min - row.exp4_commute_min) / row.exp1_commute_min) * 100 : 0;
    $("exp4CommuteVal").textContent = `${fmtNum(row.exp4_commute_min, 1)} min`;
    $("deltaCommuteChip").textContent = `-${fmtNum(commDropPct, 1)}% ETA`;

    const waitDropPct = row.exp1_ev_wait_min > 0 ? ((row.exp1_ev_wait_min - row.exp4_ev_wait_min) / row.exp1_ev_wait_min) * 100 : 0;
    $("exp4EvWaitVal").textContent = `${fmtNum(row.exp4_ev_wait_min, 1)} min`;
    $("deltaEvWaitChip").textContent = `-${fmtNum(waitDropPct, 1)}% Wait`;

    $("exp4SocVal").textContent = `${fmtNum(row.exp4_avg_soc_pct, 1)}%`;
    $("deltaSocHint").textContent =
      row.exp4_p_chg_mw > row.exp4_p_dis_mw
        ? `Pre-Chg +${fmtNum(row.exp4_p_chg_mw, 1)}MW`
        : `Dis ${fmtNum(row.exp4_p_dis_mw, 1)}MW`;

    $("exp4ScenarioOverload").textContent =
      `${scSummary.exp4_overload_risk_hours ?? 0} zone-hrs (↓${fmtNum(scSummary.overload_reduction_pct, 1)}%)`;

    const lamp4 = $("exp4OverloadLamp");
    if (row.exp4_overload_zones > 0) {
      lamp4.textContent = `${row.exp4_overload_zones} Overloaded`;
      lamp4.className = "overload-lamp lamp-danger";
    } else {
      lamp4.textContent = "All Safe";
      lamp4.className = "overload-lamp lamp-safe";
    }

    // 累计双碳与经济节省
    $("cumCarbonVal").textContent = fmtNum(row.cum_carbon_saved_tons, 1);
    $("annualCarbonBadge").textContent = `Annual ${fmtInt(exp4Global.annualized_city_carbon_reduction_tons)} tCO₂`;
    $("cumEconVal").textContent = fmtNum(row.cum_economic_saved_cny_thousand / 7.2, 1);
    $("annualEconBadge").textContent = `Annual $${fmtNum(exp4Global.annualized_economic_benefit_cny_million / 7.2, 2)}M USD`;

    // 柔性资源出力胶囊
    const netStor = row.exp4_p_dis_mw - row.exp4_p_chg_mw;
    $("pillStorage").textContent = netStor >= 0 ? `BESS Dis ${fmtNum(netStor, 1)} MW` : `BESS Chg ${fmtNum(-netStor, 1)} MW`;
    $("pillV2G").textContent = `V2G ${fmtNum(row.exp4_p_v2g_mw, 1)} MW`;
    $("pill5G").textContent = `5G Shed ${fmtNum(row.exp4_p_5g_shed_mw, 1)} MW`;
    const evFlowVal = Number(row.exp4_ev_redirected_mw || 0);
    const pillEvEl = $("pillEvFlow");
    if (evFlowVal <= 0.05) {
      pillEvEl.textContent = "EV Shift 0.0 MW (Balanced)";
      pillEvEl.title = "Charging demand balanced or local shelter-in-place active during heavy rain";
    } else {
      pillEvEl.textContent = `EV Shift ${fmtNum(evFlowVal, 1)} MW`;
      pillEvEl.title = "Cross-zone dynamically redirected EV fast-charging load";
    }

    // 动态生成 3 条真实物理驱动的调度行动日志
    const logs = [];
    if (row.exp4_p_chg_mw > 1.5) {
      logs.push({
        cls: "log-emerald",
        text: `[Weather×Energy Look-Ahead] Pre-charging 6-zone BESS by +${fmtNum(row.exp4_p_chg_mw, 1)} MW ahead of stress window (Avg SOC ${fmtNum(row.exp4_avg_soc_pct, 1)}%).`,
      });
    } else if (row.exp4_p_dis_mw > 1.5 || row.exp4_p_v2g_mw > 1.0) {
      logs.push({
        cls: "",
        text: `[Microgrid×V2G Peak Shaving] Dispatching BESS ${fmtNum(row.exp4_p_dis_mw, 1)} MW + V2G ${fmtNum(row.exp4_p_v2g_mw, 1)} MW + 5G tidal sleep ${fmtNum(row.exp4_p_5g_shed_mw, 1)} MW.`,
      });
    } else {
      logs.push({
        cls: "",
        text: `[Clean Renewable Absorption] Tri-source forecast lifts solar/wind utilization to ${fmtNum(row.exp4_ren_util_pct, 1)}% (+${fmtNum(renDiff, 1)} pp vs Silo).`,
      });
    }

    if (row.exp4_ev_redirected_mw > 0.8) {
      logs.push({
        cls: "log-emerald",
        text: `[Mobility×EV Rerouting] Redirecting ${fmtNum(row.exp4_ev_redirected_mw, 1)} MW EV fleet away from stressed/flooded zones; queue wait cut ${fmtNum(row.exp1_ev_wait_min, 1)}m → ${fmtNum(row.exp4_ev_wait_min, 1)}m.`,
      });
    } else {
      const evStatusNote = row.rainfall_mm_h >= 15
        ? "Heavy storm shelter-in-place active (0.0 MW cross-zone EV transfer)"
        : "Zone fast-charging supply-demand balanced";
      logs.push({
        cls: "log-emerald",
        text: `[Lifeline Greenwave] ${evStatusNote}; Z06 Medical & Z05 Transit priority slashes emergency ETA ${fmtNum(row.exp1_commute_min, 1)}m → ${fmtNum(row.exp4_commute_min, 1)}m.`,
      });
    }

    if (row.exp1_overload_zones > row.exp4_overload_zones) {
      logs.push({
        cls: "log-amber",
        text: `[Substation Shield] Silo triggers ${row.exp1_overload_zones} zone overload(s); GridPulse-X suppresses to ${row.exp4_overload_zones} zone(s), guarding city power resilience.`,
      });
    } else {
      logs.push({
        cls: "log-amber",
        text: `[Citywide MPC Heartbeat] Live ${fmtNum(row.temp_c, 1)}°C / ${fmtNum(row.rainfall_mm_h, 1)} mm/h rain; HiGHS convex solver updates 6-zone 6h look-ahead dispatch.`,
      });
    }

    const listEl = $("dispatchActionList");
    listEl.innerHTML = logs.map((item) => `<li class="${item.cls}">${item.text}</li>`).join("");
  }

  /* ==================== 左下图：48h 双轨动态推演曲线 ==================== */
  function setupHighDpiCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function renderTimeseriesChart(scData) {
    const canvas = $("timeseriesChart");
    const setup = setupHighDpiCanvas(canvas);
    if (!setup) return;

    const { ctx, width, height } = setup;
    ctx.clearRect(0, 0, width, height);

    const series = scData.city_series;
    const n = series.length;
    const pad = { top: 26, right: 20, bottom: 30, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let s1 = [];
    let s4 = [];
    let refLine = null;
    let label1 = "Exp1 Silo Mode";
    let label4 = "Exp4 Tri-Fusion ×";
    let unit = "MW";

    if (state.tsMetric === "load") {
      s1 = series.map((r) => r.exp1_net_load_mw);
      s4 = series.map((r) => r.exp4_net_load_mw);
      refLine = series[0].city_safe_threshold_mw;
      unit = "MW";
    } else if (state.tsMetric === "commute") {
      s1 = series.map((r) => r.exp1_commute_min);
      s4 = series.map((r) => r.exp4_commute_min);
      unit = "min";
    } else if (state.tsMetric === "renewable") {
      s1 = series.map((r) => r.exp1_ren_util_pct);
      s4 = series.map((r) => r.exp4_ren_util_pct);
      unit = "%";
    } else {
      s1 = series.map((r) => r.cum_economic_saved_cny_thousand / 10);
      s4 = series.map((r) => r.cum_carbon_saved_tons);
      label1 = "Cum. Savings ($k USD)";
      label4 = "Cum. Carbon Avoided (tCO₂)";
      unit = "";
    }

    const allVals = s1.concat(s4).concat(refLine !== null ? [refLine] : []);
    let yMin = Math.min(...allVals);
    let yMax = Math.max(...allVals);
    if (state.tsMetric === "renewable") {
      yMin = Math.max(0, Math.floor(yMin / 5) * 5 - 5);
      yMax = 102;
    } else if (state.tsMetric === "carbon") {
      yMin = 0;
      yMax = Math.max(yMax * 1.12, 10);
    } else {
      const span = Math.max(yMax - yMin, 10);
      yMin = Math.max(0, yMin - span * 0.14);
      yMax = yMax + span * 0.14;
    }

    const xOf = (i) => pad.left + (i / Math.max(n - 1, 1)) * plotW;
    const yOf = (v) => pad.top + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

    // 缓存映射用于鼠标交互
    state.tsHitCache = { pad, plotW, plotH, n, series, s1, s4, unit, label1, label4 };

    // 水平参考网格线与 Y 轴刻度
    ctx.strokeStyle = "rgba(56, 189, 248, 0.11)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8aa7c8";
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let g = 0; g <= 4; g++) {
      const val = yMin + ((yMax - yMin) * g) / 4;
      const y = yOf(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(fmtNum(val, yMax < 50 ? 1 : 0), pad.left - 7, y);
    }

    // X 轴时间刻度
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i < n; i += 8) {
      const x = xOf(i);
      const ts = series[i].timestamp.slice(5); // MM-DD HH:MM
      ctx.fillText(ts, x, pad.top + plotH + 8);
    }

    // 若为净负荷模式，绘制安全红线（90% 容量）与Silo越限阴影
    if (refLine !== null) {
      const yRef = yOf(refLine);
      ctx.save();
      ctx.strokeStyle = "rgba(244, 63, 94, 0.65)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yRef);
      ctx.lineTo(width - pad.right, yRef);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#fda4af";
      ctx.font = "10px 'Microsoft YaHei', sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(`90% Safe Cap ${fmtNum(refLine, 0)} MW`, width - pad.right - 2, yRef - 3);
    }

    // Exp4 面积渐变
    const areaGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
    areaGrad.addColorStop(0, state.tsMetric === "carbon" ? "rgba(52, 211, 153, 0.30)" : "rgba(34, 211, 238, 0.28)");
    areaGrad.addColorStop(1, "rgba(34, 211, 238, 0.01)");
    ctx.beginPath();
    s4.forEach((v, i) => {
      const x = xOf(i);
      const y = yOf(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(xOf(n - 1), pad.top + plotH);
    ctx.lineTo(xOf(0), pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = areaGrad;
    ctx.fill();

    // Exp1 曲线（红橙虚线）
    ctx.save();
    ctx.strokeStyle = state.tsMetric === "carbon" ? "#fcd34d" : "#fb7185";
    ctx.lineWidth = 2;
    if (state.tsMetric !== "carbon") ctx.setLineDash([6, 4]);
    ctx.beginPath();
    s1.forEach((v, i) => {
      const x = xOf(i);
      const y = yOf(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // Exp4 曲线（青/翠绿实线）
    ctx.strokeStyle = state.tsMetric === "carbon" ? "#34d399" : "#22d3ee";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    s4.forEach((v, i) => {
      const x = xOf(i);
      const y = yOf(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // 当前时间轴垂直高亮游标
    const curX = xOf(state.hourIdx);
    ctx.save();
    ctx.strokeStyle = "rgba(252, 211, 77, 0.85)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(curX, pad.top);
    ctx.lineTo(curX, pad.top + plotH);
    ctx.stroke();
    ctx.restore();

    // 当前点发光圆点
    [
      { val: s1[state.hourIdx], col: state.tsMetric === "carbon" ? "#fcd34d" : "#fb7185" },
      { val: s4[state.hourIdx], col: state.tsMetric === "carbon" ? "#34d399" : "#22d3ee" },
    ].forEach((pt) => {
      ctx.fillStyle = pt.col;
      ctx.beginPath();
      ctx.arc(curX, yOf(pt.val), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#040b18";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // 顶部图例
    ctx.font = "11px 'Microsoft YaHei', sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const ly = 11;
    ctx.fillStyle = state.tsMetric === "carbon" ? "#fcd34d" : "#fb7185";
    ctx.fillRect(pad.left, ly - 2, 14, 3);
    ctx.fillStyle = "#dbeafe";
    ctx.fillText(label1, pad.left + 19, ly);

    const x2 = pad.left + 148;
    ctx.fillStyle = state.tsMetric === "carbon" ? "#34d399" : "#22d3ee";
    ctx.fillRect(x2, ly - 2, 14, 3);
    ctx.fillStyle = "#dbeafe";
    ctx.fillText(label4, x2 + 19, ly);
  }

  /* ==================== 右下图：四组消融超加性乘数阶梯图 + 核对表 ==================== */
  function renderSamiChartAndTable() {
    const ablation = state.payload.ablation;
    const mp = ablation.multiplier_proof;
    const exps = ablation.experiments;
    const metricObj = mp[state.samiMetric] || mp.peak_load_shaving;

    const unitText = metricObj.unit === "CNY_million/year" ? "M CNY/yr" : "%";
    const synSign = Number(metricObj.synergy_delta) >= 0 ? "+" : "";
    $("samiFormulaNote").textContent =
      `SAMI = ${fmtNum(metricObj.sami, 2)}× | Linear Sum ${fmtNum(metricObj.additive_sum_exp2_plus_exp3, 2)}${unitText} → Tri-Fusion ${fmtNum(metricObj.gain_exp4, 2)}${unitText} (Synergy ${synSign}${fmtNum(metricObj.synergy_delta, 2)}${unitText})`;

    // 1. 绘制四组阶梯柱状图
    const canvas = $("samiChart");
    const setup = setupHighDpiCanvas(canvas);
    if (setup) {
      const { ctx, width, height } = setup;
      ctx.clearRect(0, 0, width, height);

      const pad = { top: 24, right: 16, bottom: 26, left: 44 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const items = [
        { label: "Exp1 Silo", val: 0, color: "#64748b" },
        { label: "Exp2 +Weather", val: metricObj.gain_exp2, color: "#38bdf8" },
        { label: "Exp3 +Mobility", val: metricObj.gain_exp3, color: "#818cf8" },
        { label: "Exp2+3 Linear", val: metricObj.additive_sum_exp2_plus_exp3, color: "#475569", dashed: true },
        { label: "Exp4 Tri-Fusion", val: metricObj.gain_exp4, color: "#22d3ee", isTri: true },
      ];

      const maxVal = Math.max(...items.map((d) => d.val), 1) * 1.24;
      const yOf = (v) => pad.top + plotH - (v / maxVal) * plotH;

      // 背景网格
      ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
      ctx.lineWidth = 1;
      ctx.fillStyle = "#8aa7c8";
      ctx.font = "10px Consolas, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let g = 0; g <= 3; g++) {
        const v = (maxVal * g) / 3;
        const y = yOf(v);
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(width - pad.right, y);
        ctx.stroke();
        ctx.fillText(fmtNum(v, 1), pad.left - 6, y);
      }

      // 线性加和水平虚线参考
      const yAdd = yOf(metricObj.additive_sum_exp2_plus_exp3);
      ctx.save();
      ctx.strokeStyle = "rgba(252, 211, 77, 0.72)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yAdd);
      ctx.lineTo(width - pad.right, yAdd);
      ctx.stroke();
      ctx.restore();

      const slotW = plotW / items.length;
      const barW = Math.min(54, slotW * 0.56);

      items.forEach((d, idx) => {
        const cx = pad.left + slotW * (idx + 0.5);
        const bx = cx - barW / 2;
        const by = yOf(d.val);
        const bh = Math.max(pad.top + plotH - by, d.val > 0 ? 3 : 2);

        if (d.isTri) {
          if (metricObj.synergy_delta > 0) {
            // 下半段：线性可加部分（青色）
            const baseH = pad.top + plotH - yAdd;
            ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
            ctx.fillRect(bx, yAdd, barW, Math.max(baseH, 0));

            // 上半段：超加性协同净增量（流光金）
            const synH = Math.max(yAdd - by, 2);
            const goldGrad = ctx.createLinearGradient(0, by, 0, yAdd);
            goldGrad.addColorStop(0, "#fcd34d");
            goldGrad.addColorStop(1, "#f59e0b");
            ctx.fillStyle = goldGrad;
            ctx.fillRect(bx, by, barW, synH);
          } else {
            ctx.fillStyle = "rgba(34, 211, 238, 0.88)";
            ctx.fillRect(bx, by, barW, bh);
          }

          // 顶部 SAMI 金色标注
          ctx.fillStyle = "#fef08a";
          ctx.font = "bold 10.5px Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(`SAMI ${fmtNum(metricObj.sami, 2)}×`, cx, by - 3);
        } else if (d.dashed) {
          ctx.fillStyle = "rgba(148, 163, 184, 0.24)";
          ctx.fillRect(bx, by, barW, bh);
          ctx.save();
          ctx.strokeStyle = "#cbd5e1";
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(bx, by, barW, bh);
          ctx.restore();
          ctx.fillStyle = "#cbd5e1";
          ctx.font = "10px Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(fmtNum(d.val, 2), cx, by - 3);
        } else {
          ctx.fillStyle = d.color;
          ctx.fillRect(bx, by, barW, bh);
          ctx.fillStyle = "#dbeafe";
          ctx.font = "10px Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(d.val === 0 ? "Base 0" : fmtNum(d.val, 2), cx, by - 3);
        }

        // X 轴标签
        ctx.fillStyle = d.isTri ? "#22d3ee" : "#98b4d4";
        ctx.font = d.isTri ? "bold 10.5px 'Microsoft YaHei', sans-serif" : "10px 'Microsoft YaHei', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(d.label, cx, pad.top + plotH + 7);
      });
    }

    // 2. 四组消融全指标核对表
    const tbody = $("ablationTableBody");
    const order = [
      { key: "Exp1_EnergyOnly", short: "Exp1 Energy Silo" },
      { key: "Exp2_EnergyWeather", short: "Exp2 +Weather" },
      { key: "Exp3_EnergyTraffic", short: "Exp3 +Mobility" },
      { key: "Exp4_GridPulseX_TriFusion", short: "Exp4 Tri-Fusion ×" },
    ];
    tbody.innerHTML = order
      .map((item) => {
        const e = exps[item.key];
        if (!e) return "";
        const isE4 = item.key === "Exp4_GridPulseX_TriFusion";
        return (
          `<tr class="${isE4 ? "row-exp4" : ""}">` +
          `<td>${item.short}</td>` +
          `<td>${fmtNum(e.extreme_mae_mw, 2)} MW</td>` +
          `<td>${fmtNum(e.extreme_peak_load_mw, 1)} MW</td>` +
          `<td>${e.overload_risk_hours} z-h</td>` +
          `<td>${fmtNum(e.renewable_utilization_pct, 1)}%</td>` +
          `<td>${fmtNum(e.emergency_commute_time_min, 1)} m</td>` +
          `<td>${e.annualized_economic_benefit_cny_million > 0 ? fmtNum(e.annualized_economic_benefit_cny_million, 2) + " 百万" : "Base"}</td>` +
          `</tr>`
        );
      })
      .join("");
  }

  /* ==================== 可信数据空间溯源弹窗内容 ==================== */
  function renderTrustModalContent() {
    const san = state.payload.sanitization;
    if (!san) return;

    const kpis = [
      { label: "Compliance Audit", val: san.compliance_status || "PASS" },
      { label: "Global DP Budget ε", val: fmtNum(san.epsilon, 2) },
      { label: "Min k-Anonymity", val: `k = ${san.k_anonymity}` },
      { label: "Min l-Diversity", val: `l = ${san.l_diversity}` },
      { label: "PII Removal Rate", val: `${fmtNum(san.pii_removal_rate_pct, 0)}%` },
      { label: "Utility Retention", val: `${fmtNum(san.utility_retention_pct, 2)}%` },
    ];
    $("auditKpiGrid").innerHTML = kpis
      .map((k) => `<div class="audit-kpi-box"><span>${k.label}</span><strong>${k.val}</strong></div>`)
      .join("");

    const clsMap = san.data_classification_summary || {};
    $("classificationTableBody").innerHTML = Object.entries(clsMap)
      .map(
        ([fname, info]) =>
          `<tr>` +
          `<td><code>${fname}</code></td>` +
          `<td>${info.security_level}</td>` +
          `<td>${fmtInt(info.rows)} rows</td>` +
          `<td>${info.sanitization_mode}</td>` +
          `</tr>`
      )
      .join("");

    const dims = (san.data_quality_scorecard && san.data_quality_scorecard.dimensions) || {};
    const dimLabels = {
      completeness: "Completeness",
      accuracy: "Accuracy",
      consistency: "Consistency",
      timeliness: "Timeliness",
      uniqueness: "Uniqueness",
    };
    $("qualityBars").innerHTML = Object.entries(dimLabels)
      .map(([k, cn]) => {
        const score = dims[k] ? dims[k].score : 0;
        return (
          `<div class="q-row">` +
          `<span>${cn}</span>` +
          `<div class="q-bar-track"><div class="q-bar-fill" style="width:${clamp(score, 0, 100)}%"></div></div>` +
          `<strong style="text-align:right;font-family:var(--font-mono)">${fmtNum(score, 1)}</strong>` +
          `</div>`
        );
      })
      .join("");

    const curve = san.privacy_utility_tradeoff || [];
    $("tradeoffStrip").innerHTML = curve
      .map(
        (pt) =>
          `<div class="to-item${Number(pt.epsilon) === Number(san.epsilon) ? " is-selected" : ""}">` +
          `<div style="font-family:var(--font-mono);color:#22d3ee;font-weight:700">ε = ${pt.epsilon}</div>` +
          `<div>Utility ${fmtNum(pt.domain_aggregate_utility_retention_pct, 2)}%</div>` +
          `<div style="color:#94a3b8">r = ${fmtNum(pt.domain_mean_pearson_r, 4)}</div>` +
          `</div>`
      )
      .join("");

    const prov = san.data_provenance_declaration || {};
    $("modalProvenanceText").textContent = prov.statement_cn || "";
    $("modalLegalTags").innerHTML = (prov.legal_frameworks || [])
      .map((law) => `<span class="legal-tag">${law}</span>`)
      .join("");
  }

  /* ==================== 单区 48h 深度遥测弹窗（P1-U1 严格同口径核算） ==================== */
  function openZoneDetailModal() {
    if (!isRealDataReady()) return;
    const scData = getCurrentScenarioData();
    const zid = state.selectedZone;
    const zSeries = scData.zones[zid];
    const zBreak = (state.payload.ablation.zone_breakdown || {})[zid] || {};

    $("zoneDialogTitle").textContent = `${zid} ${ZONE_LAYOUT[zid].shortName} · ${SCENARIO_EN[state.scenario] || state.scenario} 48h Telemetry`;
    $("zoneDialogSub").textContent = `Substation Capacity ${fmtNum(zSeries[0].grid_capacity_mw, 1)} MW · Role: ${ZONE_LAYOUT[zid].role}`;

    // 严格按当前选中情景的 48h 轨迹实时计算顶部 4 张 KPI 卡片（杜绝与全测试期口径混排）
    const peak1 = Math.max(...zSeries.map((r) => Number(r.exp1_net_load_mw || 0)));
    const peak4 = Math.max(...zSeries.map((r) => Number(r.exp4_net_load_mw || 0)));
    const peakShave48 = peak1 > 1e-6 ? ((peak1 - peak4) / peak1) * 100 : 0;

    const ovl1 = zSeries.reduce((acc, r) => acc + (r.exp1_overload ? 1 : 0), 0);
    const ovl4 = zSeries.reduce((acc, r) => acc + (r.exp4_overload ? 1 : 0), 0);
    const ovlText48 =
      ovl1 > 0
        ? `${ovl1}→${ovl4} z-h (↓${fmtNum(((ovl1 - ovl4) / ovl1) * 100, 1)}%)`
        : `${ovl1}→${ovl4} z-h (All Safe)`;

    const comm1Avg = zSeries.reduce((acc, r) => acc + Number(r.exp1_commute_min || 0), 0) / Math.max(zSeries.length, 1);
    const comm4Avg = zSeries.reduce((acc, r) => acc + Number(r.exp4_commute_min || 0), 0) / Math.max(zSeries.length, 1);
    const commRed48 = comm1Avg > 1e-6 ? ((comm1Avg - comm4Avg) / comm1Avg) * 100 : 0;

    const lastRow = zSeries[zSeries.length - 1];
    const kpis = [
      { label: `48h Peak Shaving (${fmtNum(peak1, 1)}→${fmtNum(peak4, 1)} MW)`, val: `${fmtNum(peakShave48, 1)}%` },
      { label: "48h Overload Cut", val: ovlText48 },
      { label: `48h ETA Reduction (${fmtNum(comm1Avg, 1)}→${fmtNum(comm4Avg, 1)}m)`, val: `${fmtNum(commRed48, 1)}%` },
      { label: "48h CO₂ / Savings", val: `${fmtNum(lastRow.cum_carbon_saved_tons, 1)}t / $${fmtNum(lastRow.cum_economic_saved_cny_thousand / 7.2, 1)}k` },
    ];
    $("zoneModalKpis").innerHTML = kpis
      .map((k) => `<div class="audit-kpi-box"><span>${k.label}</span><strong>${k.val}</strong></div>`)
      .join("");

    $("zoneModalNote").textContent =
      `[Full 33-Day Out-of-Sample Evaluation] Silo Peak ${fmtNum(zBreak.exp1_peak_load_mw, 1)} MW → Tri-Fusion ${fmtNum(zBreak.exp4_peak_load_mw, 1)} MW (-${fmtNum(zBreak.peak_shaving_pct, 1)}%); Overloads ${zBreak.exp1_overload_risk_hours ?? "--"} → ${zBreak.exp4_overload_risk_hours ?? "--"} zone-hrs (-${fmtNum(zBreak.overload_reduction_pct, 1)}%); Renewable Utilization ${fmtNum(zBreak.exp1_renewable_utilization_pct, 1)}% → ${fmtNum(zBreak.exp4_renewable_utilization_pct, 1)}%; Emergency ETA -${fmtNum(zBreak.commute_reduction_pct, 1)}%; Annualized -${fmtInt(zBreak.annualized_carbon_reduction_tons)} tCO₂ & $${fmtNum(zBreak.annualized_economic_benefit_cny_million / 7.2, 2)}M USD/yr.`

    const dlg = $("zoneDialog");
    dlg.showModal();
    // 弹窗打开后下一帧绘制高 DPI 单区曲线
    window.requestAnimationFrame(() => drawZoneDetailChart(zSeries));
  }

  function drawZoneDetailChart(zSeries) {
    const canvas = $("zoneDetailChart");
    const setup = setupHighDpiCanvas(canvas);
    if (!setup) return;

    const { ctx, width, height } = setup;
    ctx.clearRect(0, 0, width, height);

    const pad = { top: 24, right: 18, bottom: 28, left: 46 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const s1 = zSeries.map((r) => r.exp1_net_load_mw);
    const s4 = zSeries.map((r) => r.exp4_net_load_mw);
    const safeCap = zSeries[0].grid_capacity_mw * 0.9;

    const vals = s1.concat(s4, [safeCap]);
    const yMin = Math.max(0, Math.min(...vals) * 0.85);
    const yMax = Math.max(...vals) * 1.1;

    const xOf = (i) => pad.left + (i / Math.max(zSeries.length - 1, 1)) * plotW;
    const yOf = (v) => pad.top + plotH - ((v - yMin) / Math.max(yMax - yMin, 1)) * plotH;

    ctx.strokeStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fillStyle = "#8aa7c8";
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let g = 0; g <= 4; g++) {
      const v = yMin + ((yMax - yMin) * g) / 4;
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(fmtNum(v, 1), pad.left - 6, y);
    }

    // 90% 容量红线
    const yRef = yOf(safeCap);
    ctx.save();
    ctx.strokeStyle = "rgba(244, 63, 94, 0.72)";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yRef);
    ctx.lineTo(width - pad.right, yRef);
    ctx.stroke();
    ctx.restore();

    // Exp1
    ctx.save();
    ctx.strokeStyle = "#fb7185";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    s1.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
    ctx.restore();

    // Exp4
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    s4.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#8aa7c8";
    for (let i = 0; i < zSeries.length; i += 8) {
      ctx.fillText(zSeries[i].timestamp.slice(5), xOf(i), pad.top + plotH + 7);
    }

    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "11px 'Microsoft YaHei', sans-serif";
    ctx.fillStyle = "#fb7185";
    ctx.fillText("--- Exp1 Silo Net Load (MW)", pad.left, 10);
    ctx.fillStyle = "#22d3ee";
    ctx.fillText("━━ Exp4 Tri-Fusion Load (MW)", pad.left + 175, 10);
  }

  /* ==================== 播放控制与交互事件绑定 ==================== */
  function stopPlayback() {
    state.isPlaying = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    const btn = $("btnPlayToggle");
    btn.textContent = "▶ Play";
    btn.classList.remove("is-playing");
    btn.setAttribute("aria-pressed", "false");
  }

  function startPlayback() {
    if (!isRealDataReady()) return;
    stopPlayback();
    state.isPlaying = true;
    const btn = $("btnPlayToggle");
    btn.textContent = "⏸ Pause";
    btn.classList.add("is-playing");
    btn.setAttribute("aria-pressed", "true");

    const intervalMs = Math.round(900 / SPEED_STEPS[state.speedIndex]);
    state.playTimer = setInterval(() => {
      const scData = getCurrentScenarioData();
      if (!scData) return;
      state.hourIdx = (state.hourIdx + 1) % scData.city_series.length;
      renderAll();
    }, intervalMs);
  }

  function bindEvents() {
    // 四大情景切换
    document.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = btn.dataset.scenario;
        if (!sc) return;
        state.scenario = sc;
        const scData = getCurrentScenarioData();
        state.hourIdx = pickHighlightHour(scData);
        renderAll();
      });
    });

    // 沙盘模式切换（Exp1 vs Exp4）
    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mapMode = btn.dataset.mapMode || "exp4";
        renderAll();
      });
    });

    // 时间轴播放/单步/倍速/拖动
    $("btnPlayToggle").addEventListener("click", () => {
      if (state.isPlaying) stopPlayback();
      else startPlayback();
    });

    $("btnStepPrev").addEventListener("click", () => {
      stopPlayback();
      const scData = getCurrentScenarioData();
      if (!scData) return;
      state.hourIdx = (state.hourIdx - 1 + scData.city_series.length) % scData.city_series.length;
      renderAll();
    });

    $("btnStepNext").addEventListener("click", () => {
      stopPlayback();
      const scData = getCurrentScenarioData();
      if (!scData) return;
      state.hourIdx = (state.hourIdx + 1) % scData.city_series.length;
      renderAll();
    });

    $("btnSpeedCycle").addEventListener("click", () => {
      state.speedIndex = (state.speedIndex + 1) % SPEED_STEPS.length;
      $("btnSpeedCycle").textContent = `${SPEED_STEPS[state.speedIndex]}x`;
      if (state.isPlaying) startPlayback();
    });

    $("timeSlider").addEventListener("input", (ev) => {
      stopPlayback();
      state.hourIdx = Number(ev.target.value) || 0;
      renderAll();
    });

    // 时序图指标标签切换
    document.querySelectorAll("[data-chart-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tsMetric = btn.dataset.chartMetric;
        document.querySelectorAll("[data-chart-metric]").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        const scData = getCurrentScenarioData();
        if (scData) renderTimeseriesChart(scData);
      });
    });

    // SAMI 乘数阶梯指标标签切换
    document.querySelectorAll("[data-sami-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.samiMetric = btn.dataset.samiMetric;
        document.querySelectorAll("[data-sami-metric]").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        if (isRealDataReady()) renderSamiChartAndTable();
      });
    });

    // 时序图悬停 Tooltip & 点击联动跳转小时
    const tsCanvas = $("timeseriesChart");
    const tooltip = $("tsTooltip");
    tsCanvas.addEventListener("mousemove", (ev) => {
      const hit = state.tsHitCache;
      if (!hit) return;
      const rect = tsCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const rel = (mx - hit.pad.left) / Math.max(hit.plotW, 1);
      if (rel < -0.02 || rel > 1.02) {
        tooltip.hidden = true;
        return;
      }
      const idx = clamp(Math.round(rel * (hit.n - 1)), 0, hit.n - 1);
      const row = hit.series[idx];
      tooltip.hidden = false;
      tooltip.innerHTML =
        `<div style="font-family:var(--font-mono);color:#7dd3fc;margin-bottom:3px">${row.timestamp} (T+${idx}h)</div>` +
        `<div>${hit.label1}：<strong>${fmtNum(hit.s1[idx], 1)} ${hit.unit}</strong></div>` +
        `<div>${hit.label4}：<strong style="color:#22d3ee">${fmtNum(hit.s4[idx], 1)} ${hit.unit}</strong></div>`;
      const leftPx = clamp(mx + 12, 8, rect.width - 175);
      tooltip.style.left = `${leftPx}px`;
      tooltip.style.top = `34px`;
    });

    tsCanvas.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });

    tsCanvas.addEventListener("click", (ev) => {
      const hit = state.tsHitCache;
      if (!hit) return;
      const rect = tsCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const rel = (mx - hit.pad.left) / Math.max(hit.plotW, 1);
      if (rel >= 0 && rel <= 1) {
        stopPlayback();
        state.hourIdx = clamp(Math.round(rel * (hit.n - 1)), 0, hit.n - 1);
        renderAll();
      }
    });

    // 原生 Dialog 弹窗开关与轻关闭（点击遮罩关闭）
    $("btnOpenTrustModal").addEventListener("click", () => {
      renderTrustModalContent();
      $("trustDialog").showModal();
    });

    $("btnOpenZoneModal").addEventListener("click", openZoneDetailModal);

    document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dlg = $(btn.dataset.closeDialog);
        if (dlg && dlg.open) dlg.close();
      });
    });

    [$("trustDialog"), $("zoneDialog")].forEach((dlg) => {
      if (!dlg) return;
      dlg.addEventListener("click", (ev) => {
        const rect = dlg.getBoundingClientRect();
        const inside =
          ev.clientX >= rect.left &&
          ev.clientX <= rect.right &&
          ev.clientY >= rect.top &&
          ev.clientY <= rect.bottom;
        if (!inside) dlg.close();
      });
    });

    // 窗口缩放时重绘 Canvas 图表
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (!isRealDataReady()) return;
        const scData = getCurrentScenarioData();
        if (scData) renderTimeseriesChart(scData);
        renderSamiChartAndTable();
      }, 120);
    });
  }

  /* ==================== 主引导入口 ==================== */
  async function bootstrap() {
    await loadDashboardData();

    // 严格按上游 zone_timeseries_sim.json 内的权威 zone_adjacency 动态构建拓扑连边与流光粒子
    const adjFromJson =
      state.payload &&
      state.payload.timeseries &&
      state.payload.timeseries.metadata &&
      state.payload.timeseries.metadata.zone_adjacency;
    state.corridors = buildCorridorListFromAdjacency(adjFromJson);

    buildCitySvgScaffold();
    initParticles();
    bindEvents();

    if (isRealDataReady()) {
      const scData = getCurrentScenarioData();
      state.hourIdx = pickHighlightHour(scData);
    }
    renderAll();
    startAnimationLoop();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})();
