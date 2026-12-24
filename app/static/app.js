// GeoScore: mapa de potencial comercial por hexágono H3.
// Sem framework e sem build: MapLibre para o mapa, DOM puro para os painéis.

const $ = (id) => document.getElementById(id);
const nf = new Intl.NumberFormat("pt-BR");
const nf1 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};

// Sinais já conhecidos de quem lê um mapa de risco: vermelho pede cautela, amarelo é o meio e verde aponta
// as áreas mais indicadas. O vermelho é bem mais escuro que o verde, para que as duas pontas continuem
// distintas para quem não diferencia os matizes; o valor exato está sempre na dica e no painel.
const RAMP = ["#b3261e", "#e2572e", "#f59e3f", "#fbe08a", "#c9e68c", "#86d67c", "#34c26f"];
const BASEMAP = {
  light: "https://tiles.openfreemap.org/styles/positron",
  dark: "https://tiles.openfreemap.org/styles/dark",
};
const METRICS = {
  oportunidade: {
    label: "Oportunidade", low: "risco", high: "indicada", domain: [0, 100],
    hint: "Verde: áreas mais indicadas. Vermelho: maior risco. Percentil entre as áreas elegíveis.",
    fmt: (v) => String(Math.round(v)),
  },
  sobrevivencia: {
    label: "Sobrevivência", low: "menor", high: "maior",
    hint: "Probabilidade prevista de um novo negócio seguir ativo 24 meses após abrir.",
    fmt: (v) => `${nf1.format(v)}%`,
  },
  saturacao: {
    label: "Saturação", low: "pouca disputa", high: "muita disputa", invert: true,
    hint: "Negócios do mesmo setor no entorno para cada 10 mil moradores. Vermelho é mais disputado.",
    fmt: (v) => nf1.format(v),
  },
};
const MODEL_NAMES = { gbdt: "Gradient boosting", gnn: "Rede de grafos" };

const state = {
  meta: null, hexes: null, grid: null,
  sector: null, metric: "oportunidade", scores: {}, domain: [0, 100],
  selected: null, hovered: null, is3d: false,
  theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
};
document.documentElement.dataset.theme = state.theme;

// ---------------------------------------------------------------- mapa
const desktop = () => innerWidth > 860;
const mapPadding = () => desktop()
  ? { left: 388, right: state.selected === null ? 16 : 404, top: 78, bottom: 24 }
  : { left: 8, right: 8, top: 120, bottom: innerHeight * 0.42 };

const map = new maplibregl.Map({
  container: "map", style: BASEMAP[state.theme], center: [-46.63, -23.585], zoom: 10.3,
  minZoom: 5, maxZoom: 15.5, maxPitch: 65, attributionControl: { compact: true },
});
map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
map.setPadding(mapPadding());

const colorExpr = () => {
  // `c` é a posição na escala de cor: igual a `t`, ou invertida quando valor alto é ruim (saturação).
  const stops = RAMP.flatMap((c, i) => [i / (RAMP.length - 1), c]);
  return ["interpolate", ["linear"], ["get", "c"], ...stops];
};
const noData = () => (state.theme === "dark" ? "#8e8e93" : "#8e8e93");
const ink = () => (state.theme === "dark" ? "#ffffff" : "#1d1d1f");

function addLayers() {
  if (!state.grid || map.getSource("hex")) return;
  // Os hexágonos entram acima das ruas e abaixo do bloco final de rótulos do mapa-base.
  const layers = map.getStyle().layers;
  let k = layers.length;
  while (k > 0 && layers[k - 1].type === "symbol") k -= 1;
  const firstLabel = layers[k]?.id;
  map.addSource("hex", { type: "geojson", data: state.grid });
  map.addLayer({
    id: "hex-fill", type: "fill", source: "hex",
    paint: {
      "fill-color": ["case", ["<", ["get", "t"], 0], noData(), colorExpr()],
      "fill-opacity": ["case", ["<", ["get", "t"], 0], 0.07, 0.8],
      "fill-outline-color": "rgba(255,255,255,0.0)",
    },
  }, firstLabel);
  map.addLayer({
    id: "hex-3d", type: "fill-extrusion", source: "hex", filter: [">=", ["get", "t"], 0],
    layout: { visibility: "none" },
    paint: {
      "fill-extrusion-color": ["case", ["boolean", ["feature-state", "selected"], false], ink(), colorExpr()],
      "fill-extrusion-height": ["*", ["get", "t"], 1900],
      "fill-extrusion-opacity": 0.9,
    },
  }, firstLabel);
  map.addLayer({
    id: "hex-hover", type: "line", source: "hex",
    paint: {
      "line-color": ink(), "line-width": 1.5,
      "line-opacity": ["case", ["boolean", ["feature-state", "hover"], false], 0.85, 0],
    },
  });
  map.addLayer({
    id: "hex-selected", type: "line", source: "hex",
    paint: {
      "line-color": ink(), "line-width": 3.2,
      "line-opacity": ["case", ["boolean", ["feature-state", "selected"], false], 1, 0],
    },
  });
  apply3d(false);
  if (state.selected !== null) setHexState(state.selected, { selected: true });
  $("boot").classList.add("done");
}
// O estilo pode terminar de carregar antes ou depois dos dados: addLayers roda nos dois momentos.
let styleReady = false;
map.on("style.load", () => { styleReady = true; addLayers(); });
const setHexState = (id, s) => { if (map.getSource("hex")) map.setFeatureState({ source: "hex", id }, s); };

function apply3d(animate = true) {
  if (!map.getLayer("hex-3d")) return;
  map.setLayoutProperty("hex-3d", "visibility", state.is3d ? "visible" : "none");
  map.setLayoutProperty("hex-fill", "visibility", state.is3d ? "none" : "visible");
  map.setLayoutProperty("hex-hover", "visibility", state.is3d ? "none" : "visible");
  map.setLayoutProperty("hex-selected", "visibility", state.is3d ? "none" : "visible");
  if (animate) map.easeTo({ pitch: state.is3d ? 54 : 0, bearing: state.is3d ? -14 : 0, duration: 900 });
}

function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo);
}

function recolor() {
  const values = state.scores[state.sector][state.metric];
  const present = values.filter((v) => v !== null).sort((a, b) => a - b);
  // Domínio entre os percentis 5 e 95 para que poucos extremos não achatem a escala.
  state.domain = METRICS[state.metric].domain ?? [quantile(present, 0.05), quantile(present, 0.95)];
  const [lo, hi] = state.domain;
  state.grid.features.forEach((f, i) => {
    const v = values[i];
    f.properties.t = v === null ? -1 : Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1)));
    f.properties.c = METRICS[state.metric].invert ? 1 - f.properties.t : f.properties.t;
  });
  map.getSource("hex")?.setData(state.grid);
  renderLegend();
}

function hexAt(e) {
  const layers = ["hex-fill", "hex-3d"].filter((l) => map.getLayer(l));
  const f = map.queryRenderedFeatures(e.point, { layers })[0];
  return f ? f.id : null;
}

map.on("mousemove", (e) => {
  const i = hexAt(e);
  if (i !== state.hovered) {
    if (state.hovered !== null) setHexState(state.hovered, { hover: false });
    if (i !== null) setHexState(i, { hover: true });
    state.hovered = i;
  }
  map.getCanvas().style.cursor = i === null ? "" : "pointer";
  const tip = $("tooltip");
  if (i === null) { tip.hidden = true; return; }
  const v = state.scores[state.sector][state.metric][i];
  const m = METRICS[state.metric];
  tip.innerHTML = `<div class="t">${esc(state.hexes[i].local)}</div>
    <div class="m">${v === null ? "Entorno sem demanda suficiente" : `${m.label}: <b>${m.fmt(v)}</b>`}</div>`;
  tip.style.left = `${Math.min(e.originalEvent.clientX, innerWidth - 280)}px`;
  tip.style.top = `${Math.min(e.originalEvent.clientY, innerHeight - 80)}px`;
  tip.hidden = false;
});
map.on("mouseout", () => { $("tooltip").hidden = true; });
map.on("click", (e) => { const i = hexAt(e); if (i !== null) select(i, false); });

// ---------------------------------------------------------------- componentes
function segmented(root, items, value, onChange) {
  root.innerHTML = `<span class="thumb"></span>` + items.map((it) =>
    `<button type="button" role="tab" data-v="${it.key}" aria-selected="${it.key === value}">${esc(it.label)}</button>`).join("");
  const thumb = root.querySelector(".thumb");
  const place = () => {
    const b = root.querySelector('[aria-selected="true"]');
    if (!b) return;
    thumb.style.width = `${b.offsetWidth}px`;
    thumb.style.transform = `translateX(${b.offsetLeft}px)`;
  };
  root.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-v]");
    if (!b || b.getAttribute("aria-selected") === "true") return;
    root.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    place();
    b.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
    onChange(b.dataset.v);
  });
  addEventListener("resize", place);
  document.fonts?.ready.then(place);
  requestAnimationFrame(place);
}

const cnae = (c) => `${c.slice(0, 4)}-${c[4]}/${c.slice(5)}`;
const sectorMeta = () => state.meta.setores.find((s) => s.key === state.sector);

function renderSector() {
  const s = sectorMeta();
  $("sector-title").textContent = s.label;
  const [ano, mes] = state.meta.dados.referencia.split("-");
  const curto = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"][Number(mes) - 1];
  const origem = state.meta.dados.modo === "sintetico" ? "dados sintéticos" : "Receita e IBGE";
  $("sector-sub").textContent = `CNAE ${cnae(s.cnae)} · ${origem} · ${curto}/${ano}`;
  $("tiles").innerHTML = [
    [nf.format(s.elegiveis), "áreas elegíveis"],
    [`${nf1.format(s.sobrevivencia_media)}%`, "sobrevivem 24 meses, em média"],
    [nf.format(s.ativos), "ativos no registro"],
  ].map(([v, k]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
}

async function renderRanking() {
  const sector = state.sector;
  const rows = await api(`/api/ranking/${sector}?limit=20`);
  if (sector !== state.sector) return;
  $("rank-count").textContent = rows.length ? `top ${rows.length}` : "";
  $("ranking").innerHTML = rows.map((r) => `
    <li><button type="button" data-i="${r.i}" aria-current="${r.i === state.selected}">
      <span class="n">${r.posicao}</span>
      <span><div class="t">${esc(r.local)}</div>
        <div class="m">${nf1.format(r.sobrevivencia)}% em 24 meses · ${nf.format(r.concorrentes)} ${r.concorrentes === 1 ? "concorrente" : "concorrentes"}</div></span>
      <span class="score-pill">${nf1.format(r.oportunidade)}</span>
    </button></li>`).join("");
}
$("ranking").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-i]");
  if (b) select(Number(b.dataset.i), true);
});

function renderLegend() {
  const m = METRICS[state.metric];
  const ramp = m.invert ? [...RAMP].reverse() : RAMP;
  const [lo, hi] = state.domain;
  $("legend").innerHTML = `<span>${m.fmt(lo)} · ${m.low}</span>
    <span class="ramp" style="background:linear-gradient(90deg, ${ramp.join(",")})"></span>
    <span>${m.high} · ${m.fmt(hi)}</span>
    <span class="nodata"><i></i>cinza: entorno sem demanda suficiente</span>`;
  $("metric-hint").textContent = m.hint;
}

// ---------------------------------------------------------------- detalhe
async function select(i, fly) {
  if (state.selected !== null) setHexState(state.selected, { selected: false });
  state.selected = i;
  setHexState(i, { selected: true });
  document.querySelectorAll("#ranking button").forEach((b) => b.setAttribute("aria-current", String(Number(b.dataset.i) === i)));
  const h = state.hexes[i];
  const pad = mapPadding();
  const pt = map.project([h.lon, h.lat]);
  const covered = pt.x < pad.left + 30 || pt.x > innerWidth - pad.right - 30 || pt.y < pad.top + 20 || pt.y > innerHeight - pad.bottom;
  if (fly) {
    map.easeTo({ center: [h.lon, h.lat], zoom: Math.max(map.getZoom(), 11.8), padding: pad, duration: 900 });
  } else if (covered) {
    map.easeTo({ center: [h.lon, h.lat], padding: pad, duration: 600 });   // o painel cobriria o hexágono
  }
  const d = await api(`/api/hex/${h.h3}?setor=${state.sector}`);
  if (state.selected !== i) return;
  renderDetail(d);
}

function closeDetail() {
  if (state.selected !== null) setHexState(state.selected, { selected: false });
  state.selected = null;
  $("panel-right").hidden = true;
  document.querySelectorAll("#ranking button").forEach((b) => b.setAttribute("aria-current", "false"));
}

function gauge(v) {
  const r = 39, c = 2 * Math.PI * r;
  return `<svg class="gauge" viewBox="0 0 92 92" role="img" aria-label="Oportunidade ${Math.round(v)} de 100">
    <circle class="track" cx="46" cy="46" r="${r}" fill="none" stroke-width="7"/>
    <circle class="arc" cx="46" cy="46" r="${r}" fill="none" stroke-width="7" stroke-linecap="round"
      stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - v / 100)}" transform="rotate(-90 46 46)"/>
    <text x="46" y="56" text-anchor="middle">${Math.round(v)}</text></svg>`;
}

function factorsHtml(fatores) {
  const max = Math.max(0.5, ...fatores.map((f) => Math.abs(f.delta_pp)));
  const rows = fatores.map((f) => {
    const w = (Math.abs(f.delta_pp) / max) * 48;
    const pos = f.delta_pp >= 0;
    const sign = f.delta_pp > 0.05 ? "+" : f.delta_pp < -0.05 ? "−" : "";
    return `<div class="factor" title="${esc(f.label)}">
      <span class="name">${esc(f.label)}</span>
      <span class="track"><span class="bar ${pos ? "pos" : "neg"}" style="width:${w}%"></span></span>
      <span class="val">${sign}${nf1.format(Math.abs(f.delta_pp))} pp</span></div>`;
  }).join("");
  return `<div class="factors">${rows}</div>
    <div class="factor-key"><span><i style="background:var(--neg)"></i>reduz a sobrevivência</span>
    <span><i style="background:var(--pos)"></i>aumenta</span></div>`;
}

function chartHtml(serie) {
  const W = 336, H = 108, padL = 2, padR = 34, padT = 16, padB = 20;
  const { labels, valores } = serie;
  const max = Math.max(1, ...valores) * 1.15;
  const x = (k) => padL + (k / (valores.length - 1)) * (W - padL - padR);
  const y = (v) => padT + (1 - v / max) * (H - padT - padB);
  const pts = valores.map((v, k) => `${x(k).toFixed(1)},${y(v).toFixed(1)}`);
  const last = valores.length - 1;
  const ticks = [0, Math.floor(last / 2), last].map((k) =>
    `<text class="tick" x="${x(k)}" y="${H - 4}" text-anchor="${k === 0 ? "start" : k === last ? "end" : "middle"}">${labels[k]}</text>`).join("");
  return `<div class="chart" data-chart='${JSON.stringify({ labels, valores })}'>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Concorrentes ativos no entorno de ${labels[0]} a ${labels[last]}">
      <line class="grid" x1="${padL}" x2="${W - padR}" y1="${y(0)}" y2="${y(0)}"/>
      <polygon class="area" points="${padL},${y(0)} ${pts.join(" ")} ${x(last)},${y(0)}"/>
      <polyline class="line" points="${pts.join(" ")}"/>
      <line class="cross" x1="0" x2="0" y1="${padT - 6}" y2="${y(0)}" visibility="hidden"/>
      <circle class="dot" cx="${x(last)}" cy="${y(valores[last])}" r="4"/>
      <text class="end" x="${x(last) + 8}" y="${y(valores[last]) + 4}">${nf.format(valores[last])}</text>
      ${ticks}
    </svg><div class="chart-tip" hidden></div></div>`;
}

function wireChart(root) {
  const el = root.querySelector(".chart");
  if (!el) return;
  const { labels, valores } = JSON.parse(el.dataset.chart);
  const svg = el.querySelector("svg"), cross = el.querySelector(".cross"), dot = el.querySelector(".dot"), tip = el.querySelector(".chart-tip");
  const W = 336, H = 108, padL = 2, padR = 34, padT = 16, padB = 20;
  const max = Math.max(1, ...valores) * 1.15, last = valores.length - 1;
  const x = (k) => padL + (k / last) * (W - padL - padR);
  const y = (v) => padT + (1 - v / max) * (H - padT - padB);
  const show = (k) => {
    cross.setAttribute("x1", x(k)); cross.setAttribute("x2", x(k)); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(k)); dot.setAttribute("cy", y(valores[k]));
    tip.textContent = `${labels[k]}: ${nf.format(valores[k])}`;
    tip.style.left = `${(x(k) / W) * 100}%`;
    tip.hidden = false;
  };
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    show(Math.max(0, Math.min(last, Math.round(((px - padL) / (W - padL - padR)) * last))));
  });
  svg.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden"); tip.hidden = true;
    dot.setAttribute("cx", x(last)); dot.setAttribute("cy", y(valores[last]));
  });
}

function renderDetail(d) {
  const s = sectorMeta();
  const el = $("panel-right");
  const champion = state.meta.modelo.campeao;
  const e = d.entorno;
  const head = `<div class="detail-head"><div><p class="eyebrow">${esc(d.regiao)} · ${esc(s.label)}</p>
      <h2>${esc(d.local)}</h2></div>
    <button class="close-btn" type="button" id="close-detail" aria-label="Fechar detalhe">
      <svg viewBox="0 0 12 12"><path d="M1.5 1.5l9 9M10.5 1.5l-9 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></div>`;
  const fact = (label, v, fmt) => (v === null || v === undefined ? "" : `<dt>${label}</dt><dd>${fmt(v)}</dd>`);
  const facts = `<div><p class="section-title">Entorno</p>
    <dl class="facts">
      ${fact("Moradores no entorno", e.pop_r1, nf.format)}
      ${fact("Renda per capita", e.renda_r1, (v) => `R$ ${nf.format(v)}`)}
      ${fact("Empregos no entorno", e.empregos_r1, nf.format)}
      ${fact("Endereços não residenciais", e.nao_residenciais_r1, nf.format)}
      ${fact("Estação mais próxima", e.dist_estacao_km, (v) => `${nf1.format(v)} km`)}
      ${fact("Moradores com 60 anos ou mais", e.pct_60_mais, (v) => `${nf1.format(v)}%`)}
      ${fact("Moradores de 0 a 14 anos", e.pct_0_14, (v) => `${nf1.format(v)}%`)}
      ${fact("Domicílios em apartamento", e.pct_apartamento, (v) => `${nf1.format(v)}%`)}
      ${fact("Moradores por domicílio", e.moradores_por_domicilio, (v) => nf1.format(v))}
    </dl><p class="section-note" style="margin-top:8px">Entorno: o hexágono e seus 6 vizinhos, cerca de 5 km².</p></div>`;

  if (d.oportunidade === null) {
    el.innerHTML = `${head}<p class="empty">Este entorno não tem moradores nem empregos suficientes para sustentar um
      negócio do setor, por isso não recebe score.</p>${facts}`;
  } else {
    el.innerHTML = `${head}
      <div class="hero">${gauge(d.oportunidade)}
        <div><p class="hero-k">Índice de oportunidade</p>
          <p class="hero-s">${d.posicao}ª de ${nf.format(s.elegiveis)} áreas elegíveis em ${esc(s.label.toLowerCase())}</p></div></div>
      <div class="kv">
        <div class="tile"><div class="v">${nf1.format(d.sobrevivencia)}%</div><div class="k">sobrevivência em 24 meses · média ${nf1.format(s.sobrevivencia_media)}%</div></div>
        <div class="tile"><div class="v">${nf.format(d.concorrentes)}</div><div class="k">concorrentes ativos no entorno</div></div>
        <div class="tile"><div class="v">${nf1.format(d.saturacao)}</div><div class="k">por 10 mil moradores · mediana ${nf1.format(s.saturacao_mediana)}</div></div>
      </div>
      <div class="divider"></div>
      <div><p class="section-title">Por que este score</p>
        <p class="section-note">Efeito de cada fator na sobrevivência prevista, comparado a um entorno típico da cidade.</p>
        ${factorsHtml(d.fatores)}</div>
      <div class="divider"></div>
      <div><p class="section-title">Concorrentes ativos no entorno</p>
        <p class="section-note">${nf.format(d.aberturas_24m)} aberturas nos últimos 24 meses · rotatividade de ${nf1.format(d.rotatividade)}% na vizinhança</p>
        ${chartHtml(d.serie)}</div>
      <div class="divider"></div>
      ${facts}
      ${d.modelos.gnn === null ? "" : `<div class="divider"></div>
      <div><p class="section-title">Dois modelos, mesma pergunta</p>
        <dl class="facts">${["gbdt", "gnn"].map((k) =>
          `<dt>${MODEL_NAMES[k]}${k === champion ? '<span class="tag">em uso</span>' : ""}</dt><dd>${nf1.format(d.modelos[k])}%</dd>`).join("")}
        </dl></div>`}`;
  }
  el.hidden = false;
  el.scrollTop = 0;
  $("close-detail").addEventListener("click", closeDetail);
  wireChart(el);
}

// ---------------------------------------------------------------- folha de metodologia
function openSheet() {
  const m = state.meta.modelo, d = state.meta.dados, r = state.meta.regras;
  const sintetico = d.modo === "sintetico";
  const f4 = (v) => v.toFixed(3).replace(".", ",");
  const row = (name, note, x, champ) => `<tr class="${champ ? "champ" : ""}">
    <td>${name}${champ ? '<span class="tag">em uso</span>' : ""}<small>${note}</small></td>
    <td>${f4(x.auc)}</td><td>${x.pr_auc ? f4(x.pr_auc) : "—"}</td><td>${x.brier ? f4(x.brier) : "—"}</td></tr>`;
  const warn = `<svg viewBox="0 0 20 20"><path d="M10 2.2 18.4 17H1.6z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M10 8v4.2M10 14.4v.2" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>`;
  const callout = sintetico
    ? `<div class="callout">${warn}<p><strong>Dados sintéticos de demonstração.</strong> ${esc(d.aviso)} As métricas abaixo
        descrevem o desempenho nesse dado simulado e não antecipam o resultado com a base real de CNPJ.</p></div>`
    : `<div class="callout">${warn}<p><strong>Dados públicos reais.</strong> ${esc(d.aviso)}</p></div>`;
  const ausentes = d.fontes_ausentes?.length
    ? `<li><strong>Fora do modelo por falta de fonte:</strong> ${d.fontes_ausentes.map(esc).join(", ").toLowerCase()}.</li>` : "";
  $("sheet").innerHTML = `
    <div class="detail-head"><div><p class="eyebrow">Como o score é calculado</p><h2 id="sheet-title">Modelo e metodologia</h2></div>
      <button class="close-btn" type="button" id="close-sheet" aria-label="Fechar">
        <svg viewBox="0 0 12 12"><path d="M1.5 1.5l9 9M10.5 1.5l-9 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></div>
    ${callout}
    <div><h3>Comparação dos modelos</h3>
      <table class="metrics"><thead><tr><th>Modelo</th><th>AUC</th><th>PR-AUC</th><th>Brier</th></tr></thead><tbody>
        ${row("Taxa do setor", "referência ingênua: ignora o local", m.setor, false)}
        ${row("Gradient boosting", "features de anel H3 feitas à mão", m.gbdt, m.campeao === "gbdt")}
        ${m.gnn ? row("Rede de grafos GraphSAGE", "PyTorch, aprende a vizinhança no grafo", m.gnn, m.campeao === "gnn") : ""}
        ${m.teto_auc === null ? "" : row("Teto teórico", "quem conhece a probabilidade real do local; só existe em dado simulado", { auc: m.teto_auc }, false)}
      </tbody></table>
      <p style="margin-top:10px">Validação cruzada espacial em 5 folds de blocos H3 inteiros, sobre ${nf.format(m.n_treino)}
      aberturas; AUC e PR-AUC são médias dos folds. Com folds sorteados linha a linha, o AUC do gradient boosting
      seria ${f4(m.gbdt_cv_aleatoria_auc)}: a diferença é o otimismo de avaliar em lugares que o modelo praticamente já viu.</p>
      ${m.gnn ? `<p style="margin-top:8px">A rede de grafos venceu o baseline em ${m.folds_vencidos_pela_gnn} dos 5 folds, com diferença média
      de ${(m.gnn.auc - m.gbdt.auc).toFixed(4).replace(".", ",")} de AUC. A regra definida antes do teste exige mais de
      ${m.margem_desafiante.toFixed(4).replace(".", ",")} para trocar um modelo mais barato e explicável, então
      ${m.campeao === "gbdt" ? "o gradient boosting segue em uso e a rede fica como desafiante" : "a rede de grafos assume como modelo em uso"}.</p>`
      : `<p style="margin-top:8px">A rede de grafos não foi treinada neste estudo: ela processa o grafo inteiro de uma vez e,
      na escala de um estado, precisaria de treino em mini-batch.</p>`}
      ${m.validacao ? `<p style="margin-top:8px"><strong>Outras leituras do mesmo modelo.</strong> Para a frente no tempo
      (treina só com aberturas de desfecho já conhecido e prevê as de ${m.validacao.anos_de_teste[0]} a
      ${m.validacao.anos_de_teste.at(-1)}, ano a ano), o AUC é ${f4(m.validacao.auc_temporal)}, contra
      ${f4(m.validacao.auc_temporal_setor)} da taxa do setor; em lugar novo e ano futuro ao mesmo tempo,
      ${f4(m.validacao.auc_espaco_tempo)}. Comparando apenas negócios do mesmo setor abertos no mesmo ano, que é o
      sinal do local sem a ajuda da época, ${f4(m.validacao.auc_dentro_de_setor_e_ano)}. A precisão média para prever
      o encerramento é ${f4(m.validacao.pr_auc_fechamento)}, sobre um piso de ${f4(m.validacao.taxa_fechamento)}, e o
      erro médio de calibração é de ${nf1.format(m.validacao.ece * 100)} p.p.</p>` : ""}
      ${m.por_setor ? `<p style="margin-top:8px">Por setor: ${state.meta.setores.map((x) => { const v = m.por_setor[x.key]; return v ?
        `<strong>${esc(x.label)}</strong>, ${nf.format(v.n)} aberturas, ${nf1.format(v.taxa_sobrevivencia * 100)}% sobrevivem 24 meses, AUC ${v.auc_gbdt === null ? "n/d" : f4(v.auc_gbdt)}` : ""; }).filter(Boolean).join("; ")}.</p>` : ""}</div>
    <div><h3>Do dado ao score</h3><ul>
      <li><strong>Lakehouse local:</strong> os arquivos de origem passam por bronze, silver e gold em tabelas Delta,
        com histórico SCD2 da situação cadastral e geocodificação por CEP e número.</li>
      <li><strong>Rótulo:</strong> o estabelecimento não foi encerrado nos ${r.horizonte_meses} meses após abrir.</li>
      <li><strong>Features point-in-time:</strong> concorrência, comércio vizinho e rotatividade lidos do painel mensal
        da gold no mês anterior à abertura, para que o treino nunca enxergue o futuro.</li>
      <li><strong>Oportunidade:</strong> percentil, dentro do setor, de uma nota que soma ${r.peso_sobrevivencia * 100}% do
        percentil da sobrevivência prevista e ${r.peso_espaco_em_branco * 100}% do percentil inverso da saturação.
        Um índice 90 é melhor que 90% das áreas elegíveis.</li>
      <li><strong>Elegibilidade:</strong> entorno com pelo menos ${nf.format(r.min_pop_r1)} moradores${state.meta.medianas.empregos_r1 === null ? "" : ` ou ${nf.format(r.min_empregos_r1)} empregos`}.</li>
      <li><strong>Por que este score:</strong> cada fator é trocado pelo valor típico da cidade e mede-se quanto a
        previsão muda. É uma explicação por contraste, calculada no gradient boosting.</li>
      ${ausentes}</ul></div>
    <div><h3>O que o lakehouse registrou nesta carga</h3>
      <dl class="facts">${d.qualidade.map((q) => `<dt>${esc(q.label)}</dt><dd>${esc(q.valor)}</dd>`).join("")}</dl></div>`;
  $("sheet-backdrop").hidden = false;
  $("close-sheet").addEventListener("click", closeSheet);
  $("close-sheet").focus();
}
const closeSheet = () => { $("sheet-backdrop").hidden = true; };
$("sheet-backdrop").addEventListener("click", (e) => { if (e.target === e.currentTarget) closeSheet(); });
$("btn-model").addEventListener("click", openSheet);
$("demo-pill").addEventListener("click", openSheet);
addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!$("sheet-backdrop").hidden) closeSheet(); else closeDetail();
});

// ---------------------------------------------------------------- ações
$("btn-3d").addEventListener("click", () => {
  state.is3d = !state.is3d;
  $("btn-3d").setAttribute("aria-pressed", String(state.is3d));
  apply3d();
});
$("btn-theme").addEventListener("click", () => {
  state.theme = state.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = state.theme;
  styleReady = false;
  map.setStyle(BASEMAP[state.theme]);   // as camadas voltam no evento style.load
  renderLegend();
});
addEventListener("resize", () => map.setPadding(mapPadding()));

async function setSector(key) {
  state.sector = key;
  if (!state.scores[key]) state.scores[key] = await api(`/api/scores/${key}`);
  if (state.sector !== key) return;
  renderSector();
  recolor();
  renderRanking();
  if (state.selected !== null) select(state.selected, false);
}

// ---------------------------------------------------------------- início
async function boot() {
  const [meta, hexes, grid] = await Promise.all([api("/api/meta"), api("/api/hexes"), api("/api/grid")]);
  Object.assign(state, { meta, hexes, grid });
  grid.features.forEach((f, i) => { f.properties.t = -1; f.properties.c = 0; });
  $("city").textContent = meta.cidade.label;
  $("brand-name").textContent = meta.produto;
  document.title = `${meta.produto} · Potencial comercial por microrregião`;
  $("demo-pill").hidden = meta.dados.modo !== "sintetico";
  map.jumpTo({ center: meta.cidade.center, zoom: meta.cidade.zoom ?? 10.3 });
  const m = meta.modelo;
  const auc2 = (v) => v.toFixed(2).replace(".", ",");
  $("model-chip-text").textContent = `${MODEL_NAMES[m.campeao]} · AUC ${auc2(m[m.campeao].auc)} em validação espacial`
    + (m.validacao && m.campeao === "gbdt" ? `, ${auc2(m.validacao.auc_temporal)} na temporal` : "");
  $("sectors").hidden = meta.setores.length < 2;
  segmented($("sectors"), meta.setores, meta.setores[0].key, setSector);
  segmented($("metrics"), Object.entries(METRICS).map(([key, v]) => ({ key, label: v.label })), state.metric, (v) => {
    state.metric = v;
    recolor();
  });
  if (styleReady) addLayers();
  await setSector(meta.setores[0].key);
  setTimeout(() => $("boot").classList.add("done"), 8000);   // não prende a tela se o mapa-base demorar
}
boot().catch((err) => {
  console.error(err);
  $("boot").querySelector(".boot-card").textContent = "Não foi possível carregar os dados. Rode o pipeline e recarregue.";
});
