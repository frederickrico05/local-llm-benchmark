const scoreColumns = [
  ["Coding", "Code"],
  ["Reasoning", "Reasoning"],
  ["Knowledge", "Knowledge"],
  ["Multilingual", "Language"],
  ["Instruction following", "Follow"],
  ["Math", "Math"],
];
const columns = [
  { key: "name", label: "Model" },
  { key: "overall", label: "Score" },
  ...scoreColumns.map(([key, label]) => ({ key, label, description: key })),
  { label: "Tools", description: "Tool use, not measured" },
  { label: "Vision", description: "Multimodal, not measured" },
  { label: "GPU layers", description: "Layers offloaded to the GPU, as reported by llama.cpp" },
  { key: "speed", label: "Tok/s", description: "Generation tokens per second" },
  { key: "latency", label: "TTFT", description: "Time to first token, milliseconds" },
  { key: "peak", label: "Peak VRAM" },
];
const byId = (id) => document.getElementById(id);
const median = (values) => {
  const ordered = values.toSorted((a, b) => a - b);
  return (ordered[Math.floor((ordered.length - 1) / 2)] + ordered[Math.floor(ordered.length / 2)]) / 2;
};
let models = [];
let selected;
let activeDevice;
let deviceRequest;
let sortKey = "overall";
let descending = true;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function loadJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status} loading ${path}`);
  return response.json();
}

function summarize(entry, report, suite, device) {
  const result = report.results.find((run) => run.reserved_context_tokens === 8192);
  if (report.gpu !== device.gpu || report.suite?.title !== suite.title
      || result?.quality?.length !== suite.tasks.length || result?.runs?.length !== 5) {
    throw new Error(`${entry.name} has a mismatched device, task suite, or benchmark protocol`);
  }
  const answers = new Map(result.quality.map((answer) => [answer.id, answer]));
  const audited = suite.tasks.map((task) => ({ ...task, ...answers.get(task.id), expected: task.answer }));
  const counts = Object.fromEntries(scoreColumns.map(([topic]) => [topic, { correct: 0, total: 0 }]));
  for (const task of audited) {
    if (typeof task.correct !== "boolean") throw new Error(`Missing result for ${task.id}`);
    counts[task.topic].total += 1;
    counts[task.topic].correct += Number(task.correct);
  }
  const correct = audited.filter((task) => task.correct).length;
  return {
    ...entry, report, audited, counts, correct, overall: correct / audited.length,
    gpuLayers: `${result.offloaded_layers}/${result.total_layers ?? result.offloaded_layers}`,
    hostModelMiB: Object.values(result.host_model_buffer_mib ?? {}).reduce((sum, size) => sum + size, 0),
    speed: median(result.runs.map((run) => run.tokens_per_second)),
    latency: median(result.runs.map((run) => run.first_token_ms)),
    peak: result.peak_sampled_gpu_mib,
  };
}

function value(model, key) {
  const score = model.counts[key];
  return score ? score.correct / score.total : model[key];
}

function renderHeader() {
  const head = byId("columns");
  for (const column of columns) {
    const th = element("th");
    th.scope = "col";
    if (column.description) th.title = column.description;
    if (column.key) {
      th.dataset.key = column.key;
      const button = element("button");
      button.type = "button";
      button.addEventListener("click", () => {
        descending = sortKey === column.key ? !descending : !["name", "latency", "peak"].includes(column.key);
        sortKey = column.key;
        renderRows();
      });
      th.append(button);
    } else {
      th.textContent = column.label;
    }
    head.append(th);
  }
}

function renderRows() {
  const order = (a, b) => {
    const left = value(a, sortKey);
    const right = value(b, sortKey);
    return (typeof left === "number" ? left - right : left.localeCompare(right)) * (descending ? -1 : 1)
      || a.name.localeCompare(b.name);
  };
  for (const [index, th] of [...byId("columns").children].entries()) {
    const button = th.querySelector("button");
    if (!button) continue;
    const active = columns[index].key === sortKey;
    const label = columns[index].label;
    button.textContent = label + (active ? (descending ? " ↓" : " ↑") : "");
    button.setAttribute("aria-label", `Sort by ${columns[index].description || label}`);
    if (active) th.setAttribute("aria-sort", descending ? "descending" : "ascending");
    else th.removeAttribute("aria-sort");
  }
  const rows = models.toSorted(order).map((model) => {
    const row = element("tr");
    row.classList.toggle("selected", selected === model);
    const heading = element("th");
    heading.scope = "row";
    const button = element("button", model.name, "model");
    button.type = "button";
    button.append(element("small", `${model.publisher} · ${model.quantization ?? "Q4_K_M"}`));
    button.setAttribute("aria-controls", "inspection");
    button.addEventListener("click", () => inspect(model, true));
    heading.append(button);
    const overall = element("td");
    overall.append(element("span", `${model.correct}/${model.audited.length}`, "score overall"));
    row.append(heading, overall);
    for (const [topic] of scoreColumns) {
      const { correct, total } = model.counts[topic];
      row.append(element("td", `${correct}/${total}`, "score"));
    }
    for (const topic of ["Tool use", "Multimodal"]) {
      const missing = element("td", "—", "missing");
      missing.title = `${topic} not measured`;
      row.append(missing);
    }
    const placement = element("td", model.gpuLayers);
    if (model.hostModelMiB) {
      const host = Math.round(model.hostModelMiB).toLocaleString("en-US");
      placement.append(element("small", `${host} MiB host`, "placement"));
    }
    row.append(placement, element("td", model.speed.toFixed(2)), element("td", `${model.latency.toFixed(1)} ms`),
      element("td", `${model.peak.toLocaleString("en-US")} MiB`));
    return row;
  });
  byId("models").tBodies[0].replaceChildren(...rows);
}

function renderAnswers() {
  const topic = byId("topic").value;
  const visible = selected.audited.filter((task) => !topic || task.topic === topic);
  const count = visible.filter((task) => task.correct).length;
  byId("task-count").textContent = `${count} of ${visible.length} correct`;
  const details = visible.map((task) => {
    const detail = element("details");
    const summary = element("summary");
    summary.append(element("span", task.correct ? "Pass" : "Fail", task.correct ? "verdict" : "verdict fail"),
      element("span", `${task.topic} · ${task.id}`));
    const body = element("div", undefined, "answer-detail");
    const answers = element("dl");
    answers.append(element("dt", "Expected"), element("dd", task.expected),
      element("dt", "Model output"), element("dd", task.answer || "(empty)"));
    if (task.finish_reason !== "stop") answers.append(element("dt", "Finish reason"), element("dd", task.finish_reason));
    body.append(element("p", task.prompt), answers);
    detail.append(summary, body);
    return detail;
  });
  byId("answers").replaceChildren(...details);
}

function inspect(model, focus = false) {
  selected = model;
  byId("model-title").textContent = model.name;
  const checkpoint = element("a", "Checkpoint ↗");
  checkpoint.href = model.source;
  byId("model-meta").replaceChildren(
    `${model.publisher} · ${model.quantization ?? "Q4_K_M"} · ${model.license} · ${model.report.recorded_at_utc.slice(0, 10)} · `,
    checkpoint,
  );
  byId("model-data").href = model.result;
  byId("inspection").hidden = false;
  renderAnswers();
  renderRows();
  if (focus) byId("model-title").focus();
}

function downloadCsv() {
  const fields = ["Device", "GPU", "CPU", "Model", "Score", ...scoreColumns.map(([key]) => key),
    "GPU layers", "Host model (MiB)", "Quantization", "Tok/s", "TTFT (ms)", "Peak GPU (MiB)", "License", "Checkpoint"];
  const rows = models.map((model) => [
    activeDevice.label, activeDevice.gpu, activeDevice.cpu, model.name, `${model.correct}/${model.audited.length}`,
    ...scoreColumns.map(([key]) => `${model.counts[key].correct}/${model.counts[key].total}`),
    model.gpuLayers, model.hostModelMiB.toFixed(2), model.quantization ?? "Q4_K_M", model.speed.toFixed(2), model.latency.toFixed(1),
    model.peak, model.license, model.source,
  ]);
  const csv = [fields, ...rows].map((row) => row.map((field) => `"${String(field).replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `local-llm-leaderboard-${activeDevice.id}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderDeviceSpecs(device, report, suite) {
  const memory = report.gpu_total_mib;
  const gib = Math.round(memory / 1024);
  const vram = Math.abs(memory - gib * 1024) < 64 ? `${gib} GiB VRAM` : `${memory} MiB VRAM`;
  const backend = report.device.replace(/\d+$/, "");
  const specs = [
    [device.gpu.replace(/^NVIDIA GeForce /, ""), `${vram} · Driver ${report.driver}`],
    [device.cpu, "Host CPU"],
    ["llama.cpp", `${backend} · 8K context`],
    [suite.title, `${suite.tasks.length} scored tasks`],
  ];
  byId("device-specs").replaceChildren(...specs.map(([label, detail]) => {
    const item = element("li", label);
    item.append(element("span", detail));
    return item;
  }));
}

async function showDevice(device, suite) {
  deviceRequest?.abort();
  deviceRequest = new AbortController();
  const { signal } = deviceRequest;
  byId("models").hidden = true;
  byId("inspection").hidden = true;
  byId("export").disabled = true;
  byId("device-specs").replaceChildren();
  byId("status").textContent = `Loading results for ${device.label}…`;
  try {
    const index = await loadJson(device.models, signal);
    const results = await Promise.all(index.map(async (entry) => (
      summarize(entry, await loadJson(entry.result, signal), suite, device)
    )));
    if (signal.aborted) return;
    if (!results.length) throw new Error("This device has no published model results");
    activeDevice = device;
    models = results;
    byId("topic").value = "";
    renderDeviceSpecs(device, models[0].report, suite);
    inspect(models.reduce((best, model) => model.overall > best.overall ? model : best));
    byId("models").hidden = false;
    byId("export").disabled = false;
    byId("status").textContent = "";
  } catch (error) {
    if (!signal.aborted) byId("status").textContent = `Could not load results for ${device.label}. ${error.message}`;
  }
}

async function start() {
  const [suite, devices] = await Promise.all([loadJson("data/tasks.json"), loadJson("data/devices.json")]);
  if (!devices.length) throw new Error("No benchmark devices are listed");
  const selector = byId("device");
  for (const device of devices) {
    const option = element("option", device.label);
    option.value = device.id;
    selector.append(option);
  }
  const url = new URL(location.href);
  const selectedDevice = devices.find((device) => device.id === url.searchParams.get("device")) ?? devices[0];
  selector.value = selectedDevice.id;
  selector.disabled = false;
  selector.addEventListener("change", () => {
    const device = devices.find((item) => item.id === selector.value);
    const nextUrl = new URL(location.href);
    nextUrl.searchParams.set("device", device.id);
    history.replaceState(null, "", nextUrl);
    showDevice(device, suite);
  });
  for (const [topic] of scoreColumns) {
    const option = element("option", topic);
    option.value = topic;
    byId("topic").append(option);
  }
  byId("topic").addEventListener("change", renderAnswers);
  byId("export").addEventListener("click", downloadCsv);
  renderHeader();
  await showDevice(selectedDevice, suite);
}

start().catch((error) => {
  byId("status").textContent = `Could not load benchmark data. ${error.message}`;
});
