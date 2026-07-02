/**
 * WaiterMind Agent — Sunum Demosu v2
 */

const SLOT_LABELS = {
  appetizer: "Atıştırmalık",
  main: "Ana yemek",
  side: "Garnitür",
  drink: "İçecek",
  alcoholic_drink: "Alkollü",
  dessert: "Tatlı",
};

const SCORE_LABELS = {
  taste_score: "Tat uyumu",
  calorie_score: "Kalori",
  macro_score: "Makro",
  goal_score: "Hedef",
  diet_score: "Diyet",
  stock_score: "Stok",
  price_score: "Fiyat",
  preparation_time_score: "Hazırlık",
};

const ALGO_LABELS = {
  genetic_algorithm: "GA",
  astar: "A*",
  greedy_combination: "Greedy",
  brute_force: "Brute Force",
  greedy_single: "Greedy",
  hill_climbing: "Hill Climb",
  simulated_annealing: "SA",
  tabu_search: "Tabu",
  pso: "PSO",
  bee_algorithm: "Bee",
};

let selectedRestaurant = "turkish_bistro";
let selectedGuest = "health_conscious";
let researchData = null;

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  initNav();
  initMobileNav();
  initPipelineFlow();
  initScrollReveal();
  initRestaurantCards();
  initGuestChips();
  initDemoButtons();
  initResearchTabs();
  loadProjectInfo();
  loadResearchResults();

  document.querySelector('.rest-card[data-id="turkish_bistro"]')?.classList.add("active");
  document.querySelector('.guest-chip[data-id="health_conscious"]')?.classList.add("active");
  applyGuestPreset("health_conscious");
  loadMenuInfo("turkish_bistro");
});

// ── Scroll reveal ──
function initScrollReveal() {
  const targets = document.querySelectorAll(
    ".card-panel, .bento-card, .chart-card, .hero-landing, #architecture, #research"
  );
  targets.forEach((el) => el.classList.add("reveal"));

  const staggerContainers = document.querySelectorAll(".scenario-grid, .pipeline-flow");
  staggerContainers.forEach((container) => {
    container.classList.add("reveal-stagger");
    [...container.children].forEach((child) => child.classList.add("reveal-child"));
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("revealed");
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0.1, rootMargin: "0px 0px -50px 0px" }
  );

  document.querySelectorAll(".reveal, .reveal-stagger").forEach((el) => observer.observe(el));
}

// ── Nav scroll highlight ──
function initNav() {
  const sections = document.querySelectorAll("[id]");
  const links = document.querySelectorAll(
    ".pill-nav-group a, .pill-nav-mobile a"
  );

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          links.forEach((l) => {
            const active = l.getAttribute("href") === `#${entry.target.id}`;
            l.style.color = active ? "var(--ink)" : "";
            l.style.fontWeight = active ? "700" : "";
            l.style.opacity = active ? "1" : "";
          });
        }
      });
    },
    { rootMargin: "-40% 0px -50% 0px" }
  );
  sections.forEach((s) => {
    if (s.id) observer.observe(s);
  });
}

// ── Mobile nav toggle ──
function initMobileNav() {
  const toggle = document.getElementById("navToggle");
  const links = document.getElementById("heroNavLinks");
  if (!toggle || !links) return;

  toggle.addEventListener("click", () => {
    const open = links.classList.toggle("open");
    toggle.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
  });

  links.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      links.classList.remove("open");
      toggle.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    });
  });

  window.addEventListener("resize", () => {
    if (window.innerWidth > 640) {
      links.classList.remove("open");
      toggle.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    }
  });
}

// ── Static pipeline flow ──
function initPipelineFlow() {
  const steps = [
    { title: "Kullanıcı anketi", desc: "Beslenme, alerji, hedef, bütçe tercihleri toplanır." },
    { title: "Menü yükleme", desc: "Restoran menüsü CSV/JSON olarak yüklenir — restoran bağımsız mimari." },
    { title: "Ön filtreleme", desc: "Alerji, stok durumu ve beslenme tipi uyumsuz ürünler elenir." },
    { title: "Menü analizi & senaryo", desc: "Aktif kategoriler tespit edilir; kromozom yapısı belirlenir." },
    { title: "Mod seçimi", desc: "Single-item veya combination modu otomatik seçilir." },
    { title: "Algoritma seçimi", desc: "Arama uzayına göre GA, A*, Greedy veya Brute Force devreye girer." },
    { title: "Fuzzy adaptif skorlama", desc: "8 alt kriter × dinamik ağırlık → 0–100 fitness skoru." },
    { title: "Öneri + açıklama", desc: "En iyi kombinasyon Türkçe gerekçe metniyle sunulur." },
  ];

  const el = document.getElementById("pipelineFlow");
  if (!el) return;
  el.innerHTML = steps
    .map(
      (s, i) => `
    <div class="pipe-step" data-num="${i + 1}" style="animation-delay:${i * 0.08}s">
      <h4>${s.title}</h4>
      <p>${s.desc}</p>
    </div>`
    )
    .join("");
}

// ── Project info ──
async function loadProjectInfo() {
  try {
    const res = await fetch("/api/project-info");
    const data = await res.json();
    if (data.dataset?.users_total) {
      document.getElementById("statUsers").textContent = data.dataset.users_total;
    }
    if (data.fitness_formula) {
      const formula = document.getElementById("fitnessFormula");
      if (formula) formula.textContent = data.fitness_formula;
    }
  } catch (e) {
    console.error(e);
  }
}

// ── Restaurant ──
function initRestaurantCards() {
  document.querySelectorAll(".rest-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".rest-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      selectedRestaurant = card.dataset.id;
      loadMenuInfo(selectedRestaurant);
    });
  });
}

async function loadMenuInfo(presetId) {
  const preview = document.getElementById("menuPreview");
  try {
    const res = await fetch(`/api/menu-info/${presetId}`);
    const data = await res.json();
    preview.hidden = false;
    document.getElementById("previewScenario").textContent = data.scenario_label || "—";

    document.getElementById("previewGenes").innerHTML = (data.gene_slots || [])
      .map((g) => `<span class="gene">${SLOT_LABELS[g] || g}</span>`)
      .join("");

    const inv = data.inventory || {};
    document.getElementById("previewInv").innerHTML = [
      ["Atışt.", inv.appetizer],
      ["Ana", inv.main],
      ["Garnitür", inv.side],
      ["İçecek", inv.drink],
      ["Alkol", inv.alcoholic],
      ["Tatlı", inv.dessert],
    ]
      .filter(([, n]) => n > 0)
      .map(([l, n]) => `<span><b>${l}</b> ${n}</span>`)
      .join("");
  } catch (e) {
    console.error(e);
  }
}

// ── Guest ──
function initGuestChips() {
  document.querySelectorAll(".guest-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".guest-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      selectedGuest = chip.dataset.id;
      applyGuestPreset(selectedGuest);
    });
  });
}

function applyGuestPreset(id) {
  const p = GUEST_PRESETS[id];
  if (!p) return;
  document.getElementById("diet").value = p.diet_preference || "omnivore";
  document.getElementById("goal").value = p.goal || "maintain_weight";
  document.getElementById("allergies").value = p.allergies || "";
  document.getElementById("alcohol").value = p.alcohol_preference || "no";
  document.getElementById("activity").value = p.activity_level || "medium";
  document.getElementById("priceSens").value = p.price_sensitivity || "medium";
  document.getElementById("calorieMode").value = p.calorie_mode || "yes";
  document.getElementById("guestDesc").textContent = p.description || "";
}

function getGuestPayload() {
  const p = GUEST_PRESETS[selectedGuest] || {};
  return {
    diet_preference: document.getElementById("diet").value,
    goal: document.getElementById("goal").value,
    allergies: document.getElementById("allergies").value,
    alcohol_preference: document.getElementById("alcohol").value,
    activity_level: document.getElementById("activity").value,
    price_sensitivity: document.getElementById("priceSens").value,
    calorie_mode: document.getElementById("calorieMode").value,
    liked_categories: p.liked_categories || "",
    disliked_categories: p.disliked_categories || "",
    recommendation_mode: p.recommendation_mode || "auto",
  };
}

function getRequestBody(compare = false) {
  return {
    restaurant_id: selectedRestaurant,
    guest_preset: selectedGuest,
    guest: getGuestPayload(),
    compare,
  };
}

async function parseJsonResponse(res) {
  const contentType = res.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    const text = await res.text();
    throw new Error(
      res.ok
        ? "Sunucu beklenmeyen yanıt döndürdü."
        : `Sunucu hatası (${res.status}): ${text.slice(0, 120)}`
    );
  }
  const data = await res.json();
  if (!res.ok || data.error) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function setDemoBusy(busy) {
  ["btnRecommend", "btnCompare", "btnPreview"].forEach((id) => {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = busy;
  });
}

// ── Demo buttons ──
function initDemoButtons() {
  document.getElementById("btnRecommend").addEventListener("click", () => runRecommend(false));
  document.getElementById("btnCompare").addEventListener("click", () => runRecommend(true));
  document.getElementById("btnPreview").addEventListener("click", () => runPreview());
}

async function runPreview() {
  showLoading();
  setDemoBusy(true);
  try {
    const res = await fetch("/api/pipeline-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRequestBody()),
    });
    const data = await parseJsonResponse(res);
    hideLoading();
    showResultPanel();
    renderPipeline(data.pipeline);
    document.getElementById("resultScore").innerHTML = "—";
    document.getElementById("resultTitle").textContent = "Pipeline Önizleme";
    document.getElementById("resultMeta").textContent =
      `${data.profile.restaurant_name} · ${data.profile.filtered_items} uygun ürün · ${data.profile.scenario_label}`;
    document.getElementById("mealCard").innerHTML =
      `<p style="color:var(--ink-muted);font-size:0.9rem;padding:1rem">Öneri almak için <strong>Agent Önerisi Al</strong> butonuna tıklayın.</p>`;
    document.getElementById("reasonBlock").textContent = "";
    document.getElementById("metricsGrid").innerHTML = "";
    document.getElementById("weightsGrid").innerHTML = "";
    document.getElementById("comparisonPanel").hidden = true;
  } catch (e) {
    hideLoading();
    showIdle();
    alert(`Pipeline önizlemesi alınamadı: ${e.message || "Bilinmeyen hata"}`);
    console.error(e);
  } finally {
    setDemoBusy(false);
  }
}

async function runRecommend(compare = false) {
  showLoading();
  setDemoBusy(true);
  animateLoadSteps();

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRequestBody(compare)),
    });
    const data = await parseJsonResponse(res);
    if (!data.result) {
      throw new Error("Sunucudan öneri verisi alınamadı.");
    }

    hideLoading();
    showResultPanel();
    renderPipeline(data.pipeline || []);
    renderResult(data.result, data.profile || {});

    const compPanel = document.getElementById("comparisonPanel");
    if (compare && data.comparison?.length) {
      compPanel.hidden = false;
      renderComparison(data.comparison);
    } else {
      compPanel.hidden = true;
    }
  } catch (e) {
    hideLoading();
    showIdle();
    const msg = e.message || "Bilinmeyen hata";
    const hint =
      msg.includes("Failed to fetch") || msg.includes("NetworkError")
        ? " Flask sunucusunun çalıştığından emin olun (.venv/bin/python demo/app.py)."
        : "";
    alert(`Öneri alınamadı: ${msg}${hint}`);
    console.error(e);
  } finally {
    setDemoBusy(false);
  }
}

function showIdle() {
  document.getElementById("outputIdle").hidden = false;
  document.getElementById("outputLoading").hidden = true;
  document.getElementById("outputResult").hidden = true;
}

function showLoading() {
  document.getElementById("outputIdle").hidden = true;
  document.getElementById("outputLoading").hidden = false;
  document.getElementById("outputResult").hidden = true;
}

function hideLoading() {
  document.getElementById("outputLoading").hidden = true;
}

function showResultPanel() {
  document.getElementById("outputIdle").hidden = true;
  document.getElementById("outputResult").hidden = false;
}

function animateLoadSteps() {
  const steps = document.querySelectorAll(".load-step");
  steps.forEach((s) => s.classList.remove("active", "done"));
  steps[0]?.classList.add("active");
  let i = 0;
  const interval = setInterval(() => {
    if (i < steps.length) steps[i]?.classList.replace("active", "done");
    i++;
    if (i < steps.length) steps[i]?.classList.add("active");
    else clearInterval(interval);
  }, 350);
}

function renderPipeline(steps) {
  const el = document.getElementById("tracePanel");
  if (!el || !steps) return;
  el.innerHTML = steps
    .map(
      (s) => `
    <div class="trace-step ${s.status}">
      <div class="trace-num">${s.step}</div>
      <div class="trace-body">
        <strong>${s.title}</strong>
        <span>${s.detail}</span>
        ${s.meta ? `<em>${s.meta}</em>` : ""}
      </div>
    </div>`
    )
    .join("");
}

function renderResult(r, profile = {}) {
  if (!r) return;

  const score = Number(r.score);
  document.getElementById("resultScore").innerHTML =
    `${Number.isFinite(score) ? score.toFixed(1) : "—"}<small>/100</small>`;
  document.getElementById("resultTitle").textContent = "WaiterMind Önerisi";
  document.getElementById("resultMeta").textContent =
    `${profile.restaurant_name || "Restoran"} · ${r.algorithm_label || r.algorithm || "—"} · ${r.execution_time_ms ?? "—"} ms · ${r.scenario_label || profile.scenario_label || "—"}`;

  const card = document.getElementById("mealCard");
  const slots = r.gene_slots || [];
  const items = Array.isArray(r.items) ? r.items : [];

  if (!items.length) {
    card.innerHTML = `<div class="meal-item"><span class="meal-name">Uygun öneri bulunamadı</span></div>`;
  } else {
    const totalPrice =
      r.total_price ?? items.reduce((sum, item) => sum + (Number(item.price) || 0), 0);
    const totalCalories =
      r.total_calories ?? items.reduce((sum, item) => sum + (Number(item.calories) || 0), 0);

    card.innerHTML =
      items
        .map((item, i) => {
          const slot = slots[i] || item.item_type;
          return `
        <div class="meal-item">
          <span class="meal-slot">${SLOT_LABELS[slot] || slot}</span>
          <span class="meal-name">${item.name}</span>
          <span class="meal-meta">${item.price} ₺ · ${item.calories} kcal</span>
        </div>`;
        })
        .join("") +
      (items.length > 1
        ? `<div class="meal-totals">
            <span>Toplam: ${totalPrice} ₺</span>
            <span>${totalCalories} kcal</span>
          </div>`
        : "");
  }

  document.getElementById("reasonBlock").textContent = r.reason || "—";

  renderMetricBars("metricsGrid", r.score_breakdown || {}, SCORE_LABELS, true);
  renderMetricBars("weightsGrid", r.adaptive_weights || {}, SCORE_LABELS, false);
}

function renderMetricBars(containerId, data, labels, asPercent) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const entries = Object.entries(data);
  if (!entries.length) {
    el.innerHTML = `<p style="font-size:0.8rem;color:var(--ink-faint)">Veri yok</p>`;
    return;
  }
  el.innerHTML = entries
    .map(([k, v], idx) => {
      const pct = asPercent ? Math.round(v * 100) : Math.round(v * 100);
      const display = asPercent ? `${pct}%` : `${(v * 100).toFixed(1)}%`;
      return `
      <div class="metric-row" style="animation: fadeUp 0.4s ${idx * 0.06}s both">
        <label>${labels[k] || k.replace("_score", "")}</label>
        <div class="metric-bar"><span class="bar-filled" data-width="${Math.min(pct, 100)}"></span></div>
        <span class="metric-val">${display}</span>
      </div>`;
    })
    .join("");

  requestAnimationFrame(() => {
    el.querySelectorAll(".bar-filled").forEach((bar) => {
      bar.style.width = `${bar.dataset.width}%`;
    });
  });
}

function renderComparison(rows) {
  if (!rows?.length) return;

  const maxScore = Math.max(...rows.map((r) => Number(r.score) || 0));

  const chart = document.getElementById("comparisonChart");
  chart.innerHTML = rows
    .slice(0, 8)
    .map((r) => {
      const h = maxScore > 0 ? (r.score / maxScore) * 130 : 4;
      const isBest = Number(r.score) === maxScore;
      return `
      <div class="comp-bar-wrap">
        <span class="comp-bar-score">${r.score.toFixed(1)}</span>
        <div class="comp-bar ${isBest ? "best" : ""}" style="height:${h}px"></div>
        <span class="comp-bar-label">${r.algorithm_label || ALGO_LABELS[r.algorithm] || r.algorithm}</span>
      </div>`;
    })
    .join("");

  const table = document.getElementById("comparisonTable");
  table.innerHTML = `
    <div class="comp-row header">
      <span>Algoritma</span><span>Öneri</span><span>Skor</span><span>Süre</span><span>Başarı</span>
    </div>
    ${rows
      .map(
        (r) => {
          const isBest = Number(r.score) === maxScore;
          return `
      <div class="comp-row ${isBest ? "best-row" : ""}">
        <span>${r.algorithm_label || r.algorithm}</span>
        <span style="color:var(--ink-muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${r.summary}</span>
        <span style="font-weight:600;color:var(--green)">${r.score.toFixed(1)}</span>
        <span style="color:var(--ink-faint)">${r.time_ms}ms</span>
        <span class="${isBest ? "best-cell best-label" : ""}">${isBest ? "En iyi" : "—"}</span>
      </div>`;
        }
      )
      .join("")}`;
}

// ── Research results & charts ──
const CHART_COLORS = {
  astar: "#1a3d34",
  genetic_algorithm: "#2d6a4f",
  greedy_combination: "#5a8a72",
  default: ["#1a3d34", "#2d6a4f", "#5a8a72", "#8ab5a0", "#3d9970", "#1e4d3a"],
};

function initResearchTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab${capitalize(tab.dataset.tab)}`)?.classList.add("active");
      requestAnimationFrame(() => redrawActiveCharts());
    });
  });
}

function capitalize(s) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function redrawActiveCharts() {
  if (!researchData) return;
  const active = document.querySelector(".tab.active")?.dataset.tab;
  if (active === "combination") renderCombinationResults(researchData.combination_results);
  else if (active === "single") renderSingleResults(researchData.single_item_results);
  else if (active === "ga") renderGaConvergence(researchData.ga_convergence, researchData.ga_params);
}

async function loadResearchResults() {
  try {
    const res = await fetch("/api/research-results");
    researchData = await res.json();
    renderCombinationResults(researchData.combination_results);
    renderResearchInsight(researchData);
    renderGaParams(researchData.ga_params);
  } catch (e) {
    console.error(e);
  }
}

function renderGaParams(params) {
  const paramsEl = document.getElementById("gaParams");
  if (!params || !paramsEl) return;
  paramsEl.innerHTML = [
    ["population_size", "Popülasyon"],
    ["generations", "Nesil"],
    ["mutation_rate", "Mutasyon"],
    ["crossover_rate", "Crossover"],
  ]
    .filter(([k]) => params[k] !== undefined)
    .map(
      ([k, label]) => `
    <div class="ga-param">
      <strong>${params[k]}</strong>
      <span>${label}</span>
    </div>`
    )
    .join("");
}

function renderCombinationResults(rows) {
  if (!rows?.length) return;
  const sorted = [...rows].sort((a, b) => b.avg_fitness - a.avg_fitness);

  drawBarChart({
    canvasId: "chartComboFitness",
    legendId: "legendComboFitness",
    rows: sorted,
    labelKey: "algorithm_name",
    valueKey: "avg_fitness",
    title: "Fitness (0–100)",
    unit: "",
    yMin: 75,
    yMax: 95,
    colors: CHART_COLORS,
  });

  drawBarChart({
    canvasId: "chartComboTime",
    legendId: "legendComboTime",
    rows: sorted,
    labelKey: "algorithm_name",
    valueKey: "avg_time",
    title: "Süre (saniye)",
    unit: "s",
    yMin: 0,
    yMax: null,
    colors: CHART_COLORS,
  });

  document.getElementById("tableCombination").innerHTML = buildResultsTable(
    sorted,
    ["algorithm_name", "avg_fitness", "std_fitness", "avg_time", "best_label"],
    ["Algoritma", "Ort. Skor", "Std", "Ort. Süre (s)", "Başarı"],
    "avg_fitness",
    (key) => ALGO_LABELS[key] || key
  );
}

function renderSingleResults(rows) {
  if (!rows?.length) return;
  const sorted = [...rows].sort((a, b) => b.avg_fitness - a.avg_fitness);

  drawBarChart({
    canvasId: "chartSingleFitness",
    legendId: "legendSingleFitness",
    rows: sorted,
    labelKey: "algorithm",
    valueKey: "avg_fitness",
    title: "Fitness (0–100)",
    unit: "",
    yMin: 77,
    yMax: 81,
    colors: CHART_COLORS,
  });

  drawBarChart({
    canvasId: "chartSingleTime",
    legendId: "legendSingleTime",
    rows: sorted,
    labelKey: "algorithm",
    valueKey: "avg_time",
    title: "Süre (saniye)",
    unit: "s",
    yMin: 0,
    yMax: null,
    colors: CHART_COLORS,
  });

  document.getElementById("tableSingle").innerHTML = buildResultsTable(
    sorted,
    ["algorithm", "avg_fitness", "std_fitness", "avg_time", "best_label"],
    ["Algoritma", "Ort. Skor", "Std", "Ort. Süre (s)", "Başarı"],
    "avg_fitness",
    (key) => key
  );
}

function renderGaConvergence(data, params) {
  renderGaParams(params);
  if (data?.length) drawLineChart("chartGa", data);
}

function renderResearchInsight(data) {
  const el = document.getElementById("researchInsight");
  if (!el || !data.combination_results?.length) return;

  const ga = data.combination_results.find((r) => r.algorithm_name === "genetic_algorithm");
  const astar = data.combination_results.find((r) => r.algorithm_name === "astar");
  const greedy = data.combination_results.find((r) => r.algorithm_name === "greedy_combination");

  el.innerHTML = `
    <strong>Önemli bulgular:</strong>
    Kombinasyon modunda A* ortalama ${astar?.avg_fitness?.toFixed(1) ?? "—"}/100 skorla en yüksek fitness'a ulaşır,
    ancak ${astar?.avg_time?.toFixed(1) ?? "—"}s ortalama süreyle GA'dan (~${ga?.avg_time?.toFixed(1) ?? "—"}s) çok daha yavaştır.
    GA, A*'a yakın skor (${ga?.avg_fitness?.toFixed(1) ?? "—"}/100) ile <strong>5× daha hızlı</strong> çalışır.
    Greedy en hızlı (${greedy?.avg_time?.toFixed(3) ?? "—"}s) ama ortalama skoru ${greedy?.avg_fitness?.toFixed(1) ?? "—"}/100 ile daha düşüktür.
    Single-item modunda tüm metaheuristic'ler benzer skor bandında (~79/100) performans gösterir.
  `;
}

function buildResultsTable(rows, keys, headers, highlightKey, labelFn = (k) => k, bestMetricKey = "avg_fitness") {
  const nums = rows.map((r) => r[highlightKey] ?? 0);
  const bestVal = highlightKey.includes("time")
    ? Math.min(...nums)
    : Math.max(...nums);
  const bestFitness = Math.max(...rows.map((r) => r[bestMetricKey] ?? -Infinity));

  return `
    <table>
      <thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .map(
            (r) => `
          <tr>
            ${keys
              .map((k) => {
                let val = r[k];
                if (k === "best_label") {
                  const isBest = r.is_best ?? r[bestMetricKey] === bestFitness;
                  val = isBest ? "En iyi" : "—";
                  const cls = isBest ? ' class="best-cell best-label"' : "";
                  return `<td${cls}>${val}</td>`;
                }
                if (k === "algorithm_name" || k === "algorithm") {
                  val = labelFn(val);
                } else if (typeof val === "number") {
                  val = k.includes("time") ? val.toFixed(3) : val.toFixed(2);
                }
                const isBest =
                  k === highlightKey &&
                  ((highlightKey.includes("time") && r[k] === bestVal) ||
                    (!highlightKey.includes("time") && r[k] === bestVal));
                const cls = isBest ? ' class="best-cell"' : "";
                return `<td${cls}>${val ?? "—"}</td>`;
              })
              .join("")}
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

function getChartSize(canvas) {
  const wrap = canvas.closest(".chart-wrap");
  const W = Math.max((wrap?.clientWidth || canvas.parentElement?.clientWidth || 320) - 16, 260);
  const isTall = wrap?.classList.contains("chart-wrap-tall");
  const isMobile = window.innerWidth <= 640;
  const H = isMobile ? (isTall ? 220 : 200) : (isTall ? 300 : 260);
  return { W, H };
}

function setupCanvas(canvas) {
  const { W, H } = getChartSize(canvas);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = `${W}px`;
  canvas.style.height = `${H}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W, H };
}

function fillBar(ctx, x, y, w, h, r = 6) {
  if (h < 1) return;
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, [r, r, 0, 0]);
  } else {
    ctx.rect(x, y, w, h);
  }
  ctx.fill();
}

function drawBarChart(opts) {
  const canvas = document.getElementById(opts.canvasId);
  if (!canvas || !opts.rows?.length) return;

  const { ctx, W, H } = setupCanvas(canvas);
  const pad = { top: 36, right: 16, bottom: 52, left: 48 };
  const chartW = W - pad.left - pad.right;
  const chartH = H - pad.top - pad.bottom;

  const values = opts.rows.map((r) => r[opts.valueKey]);
  const dataMax = Math.max(...values);
  const dataMin = Math.min(...values);
  const yMin = opts.yMin ?? 0;
  const yMax = opts.yMax ?? dataMax * 1.15;
  const range = yMax - yMin || 1;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  // Y-axis title
  ctx.fillStyle = "#999";
  ctx.font = "600 10px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(opts.title, pad.left, 16);

  // Grid + Y labels
  const gridLines = 5;
  ctx.strokeStyle = "rgba(0,0,0,0.07)";
  ctx.lineWidth = 1;
  ctx.font = "10px Inter, sans-serif";
  ctx.fillStyle = "#888";
  ctx.textAlign = "right";

  for (let i = 0; i <= gridLines; i++) {
    const y = pad.top + (chartH / gridLines) * i;
    const val = yMax - (range / gridLines) * i;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(
      opts.unit === "s" ? val.toFixed(1) : val.toFixed(0),
      pad.left - 6,
      y + 3
    );
  }

  const n = opts.rows.length;
  const slotW = chartW / n;
  const barW = Math.min(slotW * 0.52, 56);
  const legendItems = [];

  opts.rows.forEach((r, i) => {
    const val = r[opts.valueKey];
    const key = r[opts.labelKey];
    const label = ALGO_LABELS[key] || key.replace(/_/g, " ");
    const color =
      opts.colors[key] ||
      opts.colors.default[i % opts.colors.default.length];

    const barH = Math.max(((val - yMin) / range) * chartH, val > yMin ? 4 : 0);
    const x = pad.left + slotW * i + (slotW - barW) / 2;
    const y = pad.top + chartH - barH;

    ctx.fillStyle = color;
    fillBar(ctx, x, y, barW, barH);

    // Value on top
    ctx.fillStyle = "#111";
    ctx.font = "700 11px Inter, sans-serif";
    ctx.textAlign = "center";
    const displayVal = opts.unit === "s" ? val.toFixed(2) : val.toFixed(1);
    ctx.fillText(displayVal, x + barW / 2, y - 6);

    // X label (horizontal, wrapped)
    ctx.fillStyle = "#666";
    ctx.font = "500 10px Inter, sans-serif";
    wrapText(ctx, label, x + barW / 2, pad.top + chartH + 14, barW + 20, 12);

    legendItems.push({ label, color, val: displayVal });
  });

  // HTML legend
  const legendEl = document.getElementById(opts.legendId);
  if (legendEl) {
    legendEl.innerHTML = legendItems
      .map(
        (item) =>
          `<span><i class="leg-dot" style="background:${item.color}"></i>${item.label}: <strong>${item.val}${opts.unit}</strong></span>`
      )
      .join("");
  }
}

function wrapText(ctx, text, x, y, maxWidth, lineHeight) {
  const words = text.split(" ");
  let line = "";
  let dy = 0;
  ctx.textAlign = "center";
  for (let i = 0; i < words.length; i++) {
    const test = line + words[i] + " ";
    if (ctx.measureText(test).width > maxWidth && i > 0) {
      ctx.fillText(line.trim(), x, y + dy);
      line = words[i] + " ";
      dy += lineHeight;
    } else {
      line = test;
    }
  }
  ctx.fillText(line.trim(), x, y + dy);
}

function drawLineChart(canvasId, data) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !data?.length) return;

  const { ctx, W, H } = setupCanvas(canvas);
  const pad = { top: 40, right: 20, bottom: 44, left: 48 };
  const chartW = W - pad.left - pad.right;
  const chartH = H - pad.top - pad.bottom;

  const allVals = data.flatMap((d) => [
    d.best_fitness,
    d.average_fitness,
    d.worst_fitness ?? d.average_fitness,
  ]);
  const minVal = Math.floor(Math.min(...allVals) - 2);
  const maxVal = Math.ceil(Math.max(...allVals) + 2);
  const range = maxVal - minVal || 1;
  const maxGen = data[data.length - 1]?.generation ?? data.length - 1;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const toX = (gen) => pad.left + (gen / Math.max(maxGen, 1)) * chartW;
  const toY = (v) => pad.top + chartH - ((v - minVal) / range) * chartH;

  // Grid + Y labels
  const gridLines = 5;
  ctx.strokeStyle = "rgba(0,0,0,0.07)";
  ctx.font = "10px Inter, sans-serif";
  ctx.fillStyle = "#888";
  ctx.textAlign = "right";
  for (let i = 0; i <= gridLines; i++) {
    const y = pad.top + (chartH / gridLines) * i;
    const val = maxVal - (range / gridLines) * i;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(0), pad.left - 6, y + 3);
  }

  // X-axis generation ticks (0 = başlangıç popülasyonu)
  ctx.textAlign = "center";
  ctx.fillStyle = "#888";
  const tickStep = maxGen <= 20 ? 5 : 10;
  for (let gen = 0; gen <= maxGen; gen += tickStep) {
    ctx.fillText(String(gen), toX(gen), H - pad.bottom + 18);
  }
  if (maxGen % tickStep !== 0) {
    ctx.fillText(String(maxGen), toX(maxGen), H - pad.bottom + 18);
  }
  ctx.fillStyle = "#aaa";
  ctx.font = "600 10px Inter, sans-serif";
  ctx.fillText("Nesil", W / 2, H - 6);

  function strokeLine(key, color, width, dashed = false) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    if (dashed) ctx.setLineDash([4, 4]);
    else ctx.setLineDash([]);
    ctx.beginPath();
    data.forEach((d, i) => {
      const x = toX(d.generation ?? i);
      const y = toY(d[key] ?? d.average_fitness);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  strokeLine("worst_fitness", "#c8d8cf", 1.2, true);
  strokeLine("average_fitness", "#8ab5a0", 1.5);
  strokeLine("best_fitness", "#1a3d34", 2.5);

  const last = data[data.length - 1];
  ctx.font = "700 11px Inter, sans-serif";
  ctx.fillStyle = "#1a3d34";
  ctx.textAlign = "left";
  ctx.fillText(
    `${last.best_fitness.toFixed(1)}`,
    toX(last.generation ?? data.length - 1) + 6,
    toY(last.best_fitness) + 4
  );
}

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => redrawActiveCharts(), 200);
});

window.addEventListener("orientationchange", () => {
  setTimeout(() => redrawActiveCharts(), 300);
});
