const $ = (id) => document.getElementById(id);
const pct = (x) => (x * 100).toFixed(1) + "%";
let lastResult = null;

// ---------------- tabs ----------------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "results") loadResults();
  });
});

// ---------------- status ----------------
async function loadStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    let msg = `Running on ${s.device} · Models loaded: ${s.models.join(", ") || "none"}`;
    if (s.missing.length) {
      msg += ` · Missing: ${s.missing.join(", ")}`;
      $("status").classList.add("warn");
    }
    $("status").textContent = msg;
    if (!s.samples_available) {
      $("sample-btn").disabled = true;
      $("sample-hint").textContent = "MURA validation images were not found, so random samples are off. Uploading works.";
    } else {
      const parts = await (await fetch("/api/body_parts")).json();
      parts.forEach((p) => {
        const o = document.createElement("option");
        o.value = p; o.textContent = p.charAt(0) + p.slice(1).toLowerCase();
        $("sample-part").appendChild(o);
      });
    }
  } catch (e) {
    $("status").textContent = "Could not reach the server.";
    $("status").classList.add("warn");
  }
}

// ---------------- predict ----------------
function showState(state) {
  $("placeholder").classList.toggle("hidden", state !== "idle");
  $("loading").classList.toggle("hidden", state !== "loading");
  $("error").classList.toggle("hidden", state !== "error");
  $("result").classList.toggle("hidden", state !== "done");
  if (state !== "done") $("images-card").classList.add("hidden");
}

async function run(request) {
  showState("loading");
  $("sample-btn").disabled = true;
  try {
    const res = await request;
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || "Something went wrong.");
    render(data);
  } catch (e) {
    $("error").textContent = e.message;
    showState("error");
  } finally {
    $("sample-btn").disabled = false;
  }
}

function render(d) {
  lastResult = d;
  const abnormal = d.prediction === "Abnormal";
  const v = $("verdict");
  v.className = "verdict " + (abnormal ? "abnormal" : "normal");
  $("verdict-label").textContent = d.prediction.toUpperCase();
  $("verdict-sub").textContent =
    `Ensemble probability of abnormality ${pct(d.probability)} · confidence ${pct(d.confidence)} · ${d.votes}`;

  const truth = $("truth");
  if (d.ground_truth) {
    const ok = d.ground_truth === d.prediction;
    truth.className = "truth " + (ok ? "ok" : "bad");
    truth.innerHTML = `${d.body_part} · radiologist label: <b>${d.ground_truth}</b> — ${ok ? "✓ correct" : "✗ missed"}`;
  } else {
    truth.className = "truth hidden";
  }

  const fill = $("meter-fill");
  fill.style.width = pct(d.probability);
  fill.style.background = abnormal ? "var(--abnormal)" : "var(--normal)";

  $("models-body").innerHTML = d.models.map((m) => `
    <tr>
      <td><b>${m.name}</b></td>
      <td>${m.weight.toFixed(2)}</td>
      <td><span class="bar" style="width:${Math.max(4, m.probability * 90)}px;background:${m.probability >= 0.5 ? "var(--abnormal)" : "var(--normal)"}"></span>${pct(m.probability)}</td>
      <td><span class="pill ${m.prediction.toLowerCase()}">${m.prediction}</span></td>
    </tr>`).join("");
  $("timing").textContent = `Analysed in ${d.seconds}s on ${d.device.toUpperCase()}.`;

  $("img-original").src = d.original;
  $("img-gauss").src = d.gaussian;
  $("img-pre").src = d.preprocessed;
  showState("done");
  $("images-card").classList.remove("hidden");
}

function uploadFile(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("image", file);
  run(fetch("/api/predict", { method: "POST", body: fd }));
}

$("file").addEventListener("change", (e) => uploadFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));

$("sample-btn").addEventListener("click", () => {
  const q = new URLSearchParams({ label: $("sample-label").value, body_part: $("sample-part").value });
  run(fetch("/api/sample?" + q));
});

// ---------------- results ----------------
let resultsLoaded = false;
const COLS = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "Cohen Kappa"];
// Same order as the study notebook: the three models, then the three ensembles.
const ORDER = ["ResNet50", "VGG16", "Xception", "Soft Voting", "Hard Voting", "Weighted Soft Voting"];
const ordered = (obj) => Object.entries(obj).sort(([a], [b]) =>
  (ORDER.indexOf(a) + 1 || 99) - (ORDER.indexOf(b) + 1 || 99));
const PLOT_ORDER = ["training_curves", "resnet50.", "vgg16.", "xception.", "/soft_voting", "/hard_voting", "/weighted_soft_voting", "roc"];
const plotRank = (p) => { const i = PLOT_ORDER.findIndex((k) => p.includes(k)); return i < 0 ? 99 : i; };

async function loadResults() {
  if (resultsLoaded) return;
  const r = await (await fetch("/api/results")).json();
  const table = $("metrics-table");

  if (!r.metrics) {
    $("results-note").textContent =
      "No local evaluation yet — run  python evaluate.py  after training. Showing the results from the original study:";
    table.innerHTML = header(["Model", ...COLS.slice(0, 5)]) + Object.entries(r.original).map(([name, m]) =>
      `<tr class="${name.includes("Voting") ? "ensemble" : ""}"><td>${name}</td>${COLS.slice(0, 5).map((c) => `<td>${m[c].toFixed(4)}</td>`).join("")}</tr>`).join("");
    $("body-card").classList.add("hidden");
  } else {
    const res = r.metrics.results;
    const cols = COLS.filter((c) => Object.values(res).some((x) => x.metrics[c] != null));
    $("results-note").textContent = r.metrics.source
      ? `Results from the study notebook (${r.metrics.source}) on the ${r.metrics.n_images} MURA validation images. Best value per column in blue.`
      : `Evaluated on ${r.metrics.n_images} MURA validation images on this computer. Best value per column in blue.`;
    const best = {};
    cols.forEach((c) => { best[c] = Math.max(...Object.values(res).map((x) => x.metrics[c] || 0)); });
    table.innerHTML = header(["Model", ...cols]) + ordered(res).map(([name, x]) =>
      `<tr class="${x.type === "ensemble" ? "ensemble" : ""}"><td>${name}</td>${cols.map((c) => {
        const val = x.metrics[c];
        return `<td class="${val === best[c] ? "best" : ""}">${val == null || isNaN(val) ? "–" : val.toFixed(4)}</td>`;
      }).join("")}</tr>`).join("");

    const all = r.metrics.by_body_part_all || { [r.metrics.body_part_model]: r.metrics.by_body_part };
    const names = ordered(all).map(([n]) => n);
    const sel = $("body-select");
    sel.innerHTML = names.map((n) => `<option ${n === r.metrics.body_part_model ? "selected" : ""}>${n}</option>`).join("");
    const drawBody = () => {
      const rows = all[sel.value];
      const bcols = ["Images", ...cols.filter((c) => rows.some((b) => b[c] != null))];
      $("body-table").innerHTML = header(["Body part", ...bcols]) + rows.map((b) =>
        `<tr><td>${b["Body Part"].charAt(0) + b["Body Part"].slice(1).toLowerCase()}</td>${bcols.map((c) =>
          `<td>${c === "Images" ? b[c] : (b[c] == null || isNaN(b[c]) ? "–" : b[c].toFixed(4))}</td>`).join("")}</tr>`).join("");
    };
    sel.onchange = drawBody;
    drawBody();
  }

  const plots = [...r.plots].sort((a, b) => plotRank(a) - plotRank(b) || a.localeCompare(b));
  $("plots").innerHTML = plots.length
    ? plots.map((p) => `<figure><img src="/outputs/${p}" alt=""><figcaption>${p.split("/").pop().replace(".png", "").replaceAll("_", " ").replace("training curves", "training curves").replace(/^(resnet50|vgg16|xception|soft voting|hard voting|weighted soft voting)$/, "$1 confusion matrix")}</figcaption></figure>`).join("")
    : `<p class="hint">Plots appear here after you run train.py and evaluate.py.</p>`;
  resultsLoaded = true;
}

const header = (cols) => `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;

showState("idle");
loadStatus();
