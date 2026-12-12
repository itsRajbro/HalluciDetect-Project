const benchmark = {
  test: {
    title: "Full test set",
    models: [
      { key: "se", name: "Semantic Entropy", short: "SE", accuracy: 0.8605, auc: 0.858337, ci: [0.8460, 0.8755], color: "#789032", note: "Candidate-aware semantic uncertainty" },
      { key: "sep", name: "Semantic Entropy Probe", short: "SEP", accuracy: 0.9890, auc: 0.999554, ci: [0.9845, 0.9935], color: "#3c8c80", note: "Layer 16 · mean-answer probe" },
      { key: "hybrid", name: "SE + SEP Hybrid", short: "Hybrid", accuracy: 0.9895, auc: 0.999577, ci: [0.9850, 0.9935], color: "#df8958", note: "Validation-trained logistic fusion" }
    ]
  },
  length_controlled: {
    title: "Length-controlled subset",
    models: [
      { key: "se", name: "Semantic Entropy", short: "SE", accuracy: 0.7518248, auc: 0.7511855, ci: [0.7043796, 0.7992701], color: "#789032", note: "Candidate-aware semantic uncertainty" },
      { key: "sep", name: "Semantic Entropy Probe", short: "SEP", accuracy: 0.9598540, auc: 0.9947253, ci: [0.9343066, 0.9817518], color: "#3c8c80", note: "Layer 16 · mean-answer probe" },
      { key: "hybrid", name: "SE + SEP Hybrid", short: "Hybrid", accuracy: 0.9635036, auc: 0.9946188, ci: [0.9416058, 0.9817518], color: "#df8958", note: "Validation-trained logistic fusion" }
    ]
  }
};

let selectedModel = "hybrid";
let selectedSet = "test";

function render() {
  const set = benchmark[selectedSet];
  document.getElementById("chart-title").textContent = set.title;
  const chart = document.getElementById("accuracy-chart");
  chart.setAttribute("aria-label", `${set.title} accuracy: ${set.models.map(m => `${m.short} ${percent(m.accuracy)}`).join(", ")}`);
  chart.innerHTML = set.models.map(model => `
    <div class="chart-column" aria-label="${model.name}: ${percent(model.accuracy)} accuracy">
      <div class="chart-bar" style="height:${model.accuracy * 100}%;background:${model.color}">
        <span class="chart-value">${percent(model.accuracy)}</span>
      </div>
      <span class="chart-name">${model.short}</span>
    </div>`).join("");

  document.getElementById("detector-cards").innerHTML = set.models.map(model => `
    <article class="detector-card ${model.key === selectedModel ? "selected" : ""}" data-model="${model.key}" tabindex="0" role="button" aria-pressed="${model.key === selectedModel}">
      <div class="detector-card-top"><h4>${model.name}</h4><span class="tag">${model.note}</span></div>
      <div class="detector-stats"><div><strong>${percent(model.accuracy)}</strong><span>accuracy · 95% CI ${percent(model.ci[0])}–${percent(model.ci[1])}</span></div><div><strong>${percent(model.auc)}</strong><span>AUROC</span></div></div>
      <div class="mini-bar"><i style="width:${model.accuracy * 100}%;background:${model.color}"></i></div>
    </article>`).join("");

  document.querySelectorAll(".detector-card").forEach(card => {
    const choose = () => { selectedModel = card.dataset.model; render(); };
    card.addEventListener("click", choose);
    card.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); } });
  });
}

function percent(value) { return `${(value * 100).toFixed(2)}%`; }

document.querySelectorAll(".segment").forEach(button => button.addEventListener("click", () => {
  selectedSet = button.dataset.set;
  document.querySelectorAll(".segment").forEach(item => {
    const active = item === button;
    item.classList.toggle("active", active);
    item.setAttribute("aria-pressed", String(active));
  });
  render();
}));

render();
