// Receipt to transaction matching: results page. Static, no dependencies. Every number on the page
// is read from data/results.json and data/cases.json, which bench/build_ui_data.py copies from the
// benchmark outputs.
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const ARMS = ["rules", "llm", "combined"];
  const ARM_NAME = { rules: "Rules", llm: "LLM alone", combined: "Combined" };
  const ARM_SHORT = { rules: "R", llm: "L", combined: "C" };
  const RATES = ["0.0", "0.1", "0.25", "0.5"];
  const KIND = {
    true: "real charge",
    decoy_amount: "look-alike, other amount",
    decoy_date: "look-alike, impossible date",
    amount_twin: "other merchant, same amount",
    background: "other merchant",
  };
  const pct = (x, d = 1) => (x == null ? "n/a" : (100 * x).toFixed(d) + "%");
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const ratePct = (r) => Math.round(parseFloat(r) * 100) + "%";

  // theme toggle, remembered
  const themeBtn = $(".theme");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("theme", next); } catch (e) { /* storage blocked */ }
    });
  }

  // contents rail: highlight the section in view
  const links = [...document.querySelectorAll(".side-list a")];
  if (links.length && "IntersectionObserver" in window) {
    const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const io = new IntersectionObserver((ents) => {
      ents.forEach((e) => {
        if (e.isIntersecting) {
          links.forEach((a) => a.classList.remove("on"));
          const a = byId.get(e.target.id);
          if (a) a.classList.add("on");
        }
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    byId.forEach((_, id) => { const el = document.getElementById(id); if (el) io.observe(el); });
  }

  Promise.all([
    fetch("data/results.json").then((r) => r.json()),
    fetch("data/cases.json").then((r) => r.json()),
  ]).then(([res, cases]) => {
    fillNumbers(res);
    bench(cases);
    prCharts(res);
    resultTable(res);
    extractionChart(res);
    errorTable(res);
    costTable(res);
  }).catch((err) => {
    document.querySelectorAll("[data-needs-data]").forEach((el) => {
      el.textContent = "Could not load data/results.json (" + err.message + "). Serve this folder over HTTP, for example with the FastAPI app.";
    });
  });

  // ------------------------------------------------------------------ numbers in the prose
  function fillNumbers(res) {
    document.querySelectorAll("[data-num]").forEach((el) => {
      const path = el.dataset.num.split("|");
      let v = res;
      for (const p of path) v = v == null ? undefined : v[p];
      if (v == null) return;
      const fmt = el.dataset.fmt || "pct";
      el.textContent = fmt === "pct" ? pct(v) : fmt === "usd" ? "$" + Number(v).toFixed(2) : String(v);
    });
  }

  // ------------------------------------------------------------------ match bench (signature element)
  function bench(data) {
    const root = $("#bench");
    if (!root) return;
    const sel = $("#ex-select");
    data.examples.forEach((ex, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = ex.label;
      sel.appendChild(o);
    });
    let state = { ex: 0, rate: "0.5", truth: true };
    const rateSeg = $("#rate-seg");
    RATES.forEach((r) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = ratePct(r);
      b.dataset.rate = r;
      b.setAttribute("aria-pressed", r === state.rate ? "true" : "false");
      b.addEventListener("click", () => { state.rate = r; draw(); });
      rateSeg.appendChild(b);
    });
    sel.addEventListener("change", () => { state.ex = +sel.value; draw(); });
    $("#truth").addEventListener("change", (e) => { state.truth = e.target.checked; draw(); });

    function draw() {
      rateSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.rate === state.rate ? "true" : "false"));
      const ex = data.examples[state.ex];
      const r = ex.rates[state.rate];
      $("#scan-img").src = ex.image;
      $("#scan-img").alt = "Scanned receipt " + ex.receipt_id + " from SROIE, issued by " + (ex.gold.merchant || "an unknown merchant");
      $("#scan-cap").innerHTML = "<b>Figure 1.</b>" + esc(ex.receipt_id) + " (SROIE test). Labels: " +
        esc(ex.gold.merchant) + ", " + esc(ex.gold.date) + ", total " + esc(ex.gold.total) + ".";
      const f = ex.rules_fields;
      const mark = (k) => (String(f[k] ?? "") === String(ex.gold[k] ?? "") ? "" : ' class="bad"');
      $("#scan-read").innerHTML =
        "Rules extractor read: merchant <b" + mark("merchant") + ">" + esc(f.merchant ?? "none") + "</b>, date <b" + mark("date") + ">" +
        esc(f.date ?? "none") + "</b>, total <b" + mark("total") + ">" + esc(f.total ?? "none") + "</b>. The rules and combined matchers score charges against this reading; the LLM-alone matcher reads the OCR text itself.";
      $("#ledger-meta").innerHTML =
        "<span><b>" + r.candidates.length + "</b> charges in the card-feed slice</span><span>look-alikes " +
        (r.has_decoys ? "<b>present</b>" : "<b>absent</b> at this rate") + "</span><span>seed 1</span>";
      const picks = {};
      ARMS.forEach((a) => { const d = r.decisions[a]; if (d && d.txn_id) (picks[d.txn_id] = picks[d.txn_id] || []).push(a); });
      const ul = $("#ledger");
      ul.innerHTML = "";
      r.candidates.forEach((t) => {
        const li = document.createElement("li");
        const isTrue = t.id === r.true_id;
        li.className = "txn" + (picks[t.id] ? " picked" : "") + (state.truth && isTrue ? " truth" : "");
        const s = r.scores[t.id] || { amount: 0, date: 0, merchant: 0 };
        const feat = (k, lab) =>
          '<div class="feat" title="' + k + ' score"><span>' + lab + '</span><i style="--w:' + Math.round(100 * s[k]) + '%"></i><em>' + s[k].toFixed(2) + "</em></div>";
        li.innerHTML =
          '<div class="txn-main"><div class="desc">' + esc(t.descriptor) + '</div><div class="sub"><span>' + esc(t.id) +
          "</span><span>posted " + esc(t.posted) + "</span>" +
          (state.truth ? '<span class="kind ' + t.kind + '">' + esc(KIND[t.kind] || t.kind) + "</span>" : "") +
          '</div></div><div class="amt">' + Number(t.amount).toFixed(2) + "</div>" +
          '<div class="feats">' + feat("amount", "A") + feat("date", "D") + feat("merchant", "M") + "</div>" +
          '<div class="picks">' + ARMS.map((a) =>
            '<span class="pick ' + a + ((picks[t.id] || []).includes(a) ? " on" : "") + '" title="' + ARM_NAME[a] +
            ((picks[t.id] || []).includes(a) ? " picked this charge" : " did not pick this charge") + '">' + ARM_SHORT[a] + "</span>").join("") + "</div>";
        ul.appendChild(li);
      });
      const v = $("#verdicts");
      v.innerHTML = "";
      ARMS.forEach((a) => {
        const d = r.decisions[a];
        const right = (d.txn_id || null) === (r.true_id || null);
        const what = d.txn_id ? "picked " + d.txn_id : "said no match";
        const how = d.path === "rules" ? "decided by rules, no model call" :
          d.path === "rules_no_match" ? "decided by rules, no model call" :
          d.path === "llm" ? "decided by the model" : "model reply unusable";
        const div = document.createElement("div");
        div.className = "verdict";
        div.innerHTML = '<h4><i style="background:var(--arm-' + (a === "combined" ? "comb" : a) + ')"></i>' + ARM_NAME[a] + "</h4>" +
          '<div class="res ' + (state.truth ? (right ? "ok" : "no") : "") + '">' + esc(what) + (state.truth ? (right ? ", correct" : ", wrong") : "") + "</div>" +
          '<div class="how">' + how + (d.confidence != null ? ", confidence " + Number(d.confidence).toFixed(2) : "") + "</div>" +
          (d.llm_reason ? "<p>" + esc(d.llm_reason) + "</p>" : "");
        v.appendChild(div);
      });
      $("#truth-note").textContent = r.true_id ? "The real charge is " + r.true_id + "." : "This receipt has no matching charge in the feed.";
    }
    draw();
  }

  // ------------------------------------------------------------------ precision-recall curves
  function prCharts(res) {
    const box = $("#pr-charts");
    if (!box) return;
    const W = 240, H = 220, L = 34, B = 28, T = 8, R = 8;
    const xMin = 0.4, yMin = 0.85;
    const x = (v) => L + ((Math.max(v, xMin) - xMin) / (1 - xMin)) * (W - L - R);
    const y = (v) => T + (1 - (Math.max(v, yMin) - yMin) / (1 - yMin)) * (H - T - B);
    RATES.forEach((rate) => {
      let svg = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Precision against recall at ' + ratePct(rate) + ' look-alike rate">';
      svg += '<g class="grid">';
      [0.4, 0.55, 0.7, 0.85, 1].forEach((g) => { svg += '<line x1="' + x(g) + '" x2="' + x(g) + '" y1="' + T + '" y2="' + (H - B) + '"/>'; });
      [0.85, 0.9, 0.95, 1].forEach((g) => { svg += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(g) + '" y2="' + y(g) + '"/>'; });
      svg += "</g>";
      [0.4, 0.7, 1].forEach((g) => { svg += '<text x="' + x(g) + '" y="' + (H - B + 14) + '" text-anchor="middle">' + g + "</text>"; });
      [0.85, 0.9, 0.95, 1].forEach((g) => { svg += '<text x="' + (L - 5) + '" y="' + (y(g) + 3) + '" text-anchor="end">' + g + "</text>"; });
      svg += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 2) + '" text-anchor="middle">recall</text>';
      ARMS.forEach((a) => {
        const c = ((res.matching.pr_curves[a] || {})[rate]) || [];
        if (!c.length) return;
        const pts = c.filter((p) => p.recall >= xMin && p.precision >= yMin).map((p) => x(p.recall).toFixed(1) + "," + y(p.precision).toFixed(1)).join(" ");
        svg += '<polyline class="curve ' + a + '" points="' + pts + '"/>';
        const op = res.matching.arms[a][rate];
        svg += '<circle class="pt ' + a + '" r="4.5" cx="' + x(op.recall.value) + '" cy="' + y(op.precision.value) + '"><title>' +
          ARM_NAME[a] + " operating point: precision " + pct(op.precision.value) + ", recall " + pct(op.recall.value) + "</title></circle>";
      });
      svg += "</svg>";
      const div = document.createElement("div");
      div.className = "chart";
      div.innerHTML = "<h4>" + ratePct(rate) + " with look-alikes</h4>" + svg;
      box.appendChild(div);
    });
  }

  function cell(ci) {
    if (!ci || ci.value == null) return '<td class="r">n/a</td>';
    return '<td class="r">' + pct(ci.value) + '<span class="ci">' + pct(ci.lo) + " to " + pct(ci.hi) + "</span></td>";
  }

  function resultTable(res) {
    const tb = $("#res-table tbody");
    if (!tb) return;
    RATES.forEach((rate) => {
      ARMS.forEach((a, i) => {
        const m = res.matching.arms[a][rate];
        const tr = document.createElement("tr");
        if (a === "combined") tr.className = "hl";
        tr.innerHTML = (i === 0 ? '<td rowspan="3">' + ratePct(rate) + "</td>" : "") + "<td>" + ARM_NAME[a] + "</td>" +
          cell(m.precision) + cell(m.recall) + cell(m.no_match_accuracy) + '<td class="r">' + pct(m.share_without_llm_call) + "</td>";
        tb.appendChild(tr);
      });
    });
  }

  // ------------------------------------------------------------------ extraction: dot and interval per field
  function extractionChart(res) {
    const box = $("#ext-chart");
    if (!box) return;
    const ex = res.extraction.sroie_test;
    const fields = [["merchant", "Merchant, exact"], ["merchant_name", "Merchant, suffix ignored"], ["date", "Date"], ["total", "Total"]];
    const arms = [["rules", "OCR text + rules"], ["llm_text", "OCR text + model"], ["llm_image", "Image + model"]];
    const W = 640, rowH = 16, groupH = arms.length * rowH + 22, L = 190, R = 20, T = 24;
    const H = T + fields.length * groupH + 16;
    const lo = 0.8;
    const x = (v) => L + ((Math.max(v, lo) - lo) / (1 - lo)) * (W - L - R);
    let s = '<svg class="dots" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Recall per field for the three extraction arms, with 95% intervals">';
    [0.8, 0.85, 0.9, 0.95, 1].forEach((g) => {
      s += '<line x1="' + x(g) + '" x2="' + x(g) + '" y1="' + (T - 6) + '" y2="' + (H - 12) + '" stroke="var(--chart-grid)"/>';
      s += '<text x="' + x(g) + '" y="' + (T - 10) + '" text-anchor="middle">' + Math.round(g * 100) + "%</text>";
    });
    fields.forEach(([f, lab], gi) => {
      const y0 = T + gi * groupH + 10;
      s += '<text class="lab" x="0" y="' + (y0 + 4) + '">' + lab + "</text>";
      arms.forEach(([a, al], ai) => {
        const m = ex[a] && ex[a].fields[f] && ex[a].fields[f].recall;
        if (!m) return;
        const yy = y0 + ai * rowH + 4;
        s += '<text x="12" y="' + (yy + 14) + '">' + al + "</text>";
        s += '<line class="ci-line ' + a + '" x1="' + x(m.lo) + '" x2="' + x(m.hi) + '" y1="' + (yy + 10) + '" y2="' + (yy + 10) + '"/>';
        s += '<circle class="' + a + '" r="4" cx="' + x(m.value) + '" cy="' + (yy + 10) + '"><title>' + al + ", " + lab + ": " + pct(m.value) + " (" + pct(m.lo) + " to " + pct(m.hi) + ")</title></circle>";
      });
    });
    s += "</svg>";
    box.innerHTML = s;
  }

  function errorTable(res) {
    const tb = $("#err-table tbody");
    if (!tb) return;
    const cats = new Set();
    ARMS.forEach((a) => Object.keys(res.matching.errors[a].all_rates).forEach((c) => cats.add(c)));
    const total = (a) => res.decision_rows[a];
    [...cats].sort((p, q) => (res.matching.errors.rules.all_rates[q] || 0) + (res.matching.errors.llm.all_rates[q] || 0) -
      (res.matching.errors.rules.all_rates[p] || 0) - (res.matching.errors.llm.all_rates[p] || 0)).forEach((c) => {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td>" + esc(c.replaceAll("__", ", ").replaceAll("_", " ")) + "</td>" +
        ARMS.map((a) => '<td class="r">' + (res.matching.errors[a].all_rates[c] || 0) + "</td>").join("");
      tb.appendChild(tr);
    });
    const tr = document.createElement("tr");
    tr.innerHTML = "<td>decisions scored</td>" + ARMS.map((a) => '<td class="r">' + total(a) + "</td>").join("");
    tb.appendChild(tr);
  }

  function costTable(res) {
    const tb = $("#cost-table tbody");
    if (!tb) return;
    ARMS.forEach((a) => {
      const m = res.matching.arms[a]["0.5"];
      const tr = document.createElement("tr");
      tr.innerHTML = "<td>" + ARM_NAME[a] + '</td><td class="r">$' + (m.cost_per_receipt_usd * 1000).toFixed(3) + '</td><td class="r">' +
        (m.cost_per_correct_decision_usd == null ? "n/a" : "$" + (m.cost_per_correct_decision_usd * 1000).toFixed(3)) +
        '</td><td class="r">' + fmtMs(m.latency_ms_p50) + '</td><td class="r">' + fmtMs(m.latency_ms_p95) + "</td>";
      tb.appendChild(tr);
    });
  }
  const fmtMs = (v) => (v < 10 ? v.toFixed(2) + " ms" : v < 1000 ? Math.round(v) + " ms" : (v / 1000).toFixed(2) + " s");
})();

// The API link only works when the page is served by the FastAPI app, not from static hosting.
fetch("/openapi.json", { method: "HEAD" })
  .then((r) => { if (r.ok) document.getElementById("api-link").hidden = false; })
  .catch(() => {});
