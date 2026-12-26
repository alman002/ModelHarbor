const $ = (id) => document.getElementById(id);
let state;
async function request(url, body) {
  const r = await fetch(
    url,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await r.json();
  if (!r.ok)
    throw Error(
      typeof data.detail === "string" ? data.detail : "Invalid input",
    );
  return data;
}
const text = (id, x) => ($(id).textContent = x);
const fixed = (x) => x.toFixed(2);
async function inference() {
  const choice = $("probe").value;
  const xs =
    choice === "zero"
      ? Array(10).fill(0)
      : state.probe.map((x) => (choice === "a" ? x : -x));
  const d = await request("/api/predict", { features: xs });
  text("prediction", fixed(d.prediction));
  text("served", d.model_version + " / revision " + d.deployment_revision);
}
async function runInfo() {
  const d = await request("/api/runs/" + $("run").value);
  text("runbody", JSON.stringify(d, null, 2));
}
async function refresh() {
  state = await request("/api/status");
  const s = state,
    sc = s.validation_mae,
    mx = Math.max(...Object.values(sc));
  text("active", s.labels[s.active]);
  text("revision", s.active + " · deployment #" + s.revision);
  text("winner", s.labels[s.selected]);
  text("gain", fixed(sc.v1 - sc[s.selected]) + " MAE below mean");
  text("test", fixed(s.test_mae));
  text("hold-count", s.split.test + " held-out rows · winner only");
  $("rows").replaceChildren();
  for (const [id, n] of Object.entries(s.labels)) {
    const row = document.createElement("div");
    row.className = "row" + (id === s.selected ? " best" : "");
    const name = document.createElement("strong"),
      bar = document.createElement("div"),
      fill = document.createElement("i"),
      val = document.createElement("span");
    name.textContent = n;
    bar.className = "bar";
    fill.className = "fill";
    fill.style.width = (sc[id] / mx) * 100 + "%";
    bar.append(fill);
    val.className = "score";
    val.textContent = fixed(sc[id]);
    row.append(name, bar, val);
    $("rows").append(row);
  }
  text(
    "split",
    s.split.train +
      " train / " +
      s.split.validation +
      " validation / " +
      s.split.test +
      " test · " +
      s.profile,
  );
  $("promote").disabled = sc[s.active] - sc[s.selected] < 1;
  $("rollback").disabled = !s.previous;
  $("events").replaceChildren();
  for (const e of s.events) {
    const row = document.createElement("div");
    row.className = "listitem";
    for (const [tag, value] of [
      ["b", e.action],
      ["span", (e.old || "empty") + " → " + e.new],
      ["time", e.stamp.replace("T", " ").replace("+00:00", " UTC")],
    ]) {
      const el = document.createElement(tag);
      el.textContent = value;
      row.append(el);
    }
    $("events").append(row);
  }
  if (!$("run").options.length) {
    for (const [id, n] of Object.entries(s.labels))
      $("run").add(new Option(id + " · " + n, id));
    $("run").value = s.selected;
  }
  await Promise.all([inference(), runInfo()]);
}
function guarded(fn) {
  return async () => {
    try {
      await fn();
    } catch (e) {
      text("feedback", e.message);
    }
  };
}
for (const action of ["promote", "rollback"])
  $(action).onclick = guarded(async () => {
    await request("/api/deployment/" + action, { revision: state.revision });
    await refresh();
    text(
      "feedback",
      action === "promote"
        ? "Promotion committed. Predictions use the winning model."
        : "Rollback committed. The previous model is serving again.",
    );
  });
$("probe").onchange = guarded(inference);
$("run").onchange = guarded(runInfo);
guarded(refresh)();
