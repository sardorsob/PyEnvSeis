// Both displays use the same static export from example.py.
const plot = document.querySelector("#plot");
const curves = [...document.querySelectorAll("[data-curve]")];
const styles = {
  water: ["accent", "none"],
  bed: ["blue", "8 6"],
  total: ["ink", "1 6"],
};

function drawSpectrum() {
  const width = plot.clientWidth;
  if (!width) return;
  const x = hz => 40 + (hz - 5) * (width - 58) / 115;
  const y = db => 29 + (-90 - db) * 3;
  const ticks = width < 400 ? [5, 40, 80, 120] : [5, 20, 40, 60, 80, 100, 120];
  const visible = curves.filter(button => button.ariaPressed === "true");
  for (const button of curves) {
    button.setAttribute("aria-disabled", visible.length === 1 && visible.includes(button));
  }
  let svg = `<svg viewBox="0 0 ${width} 288" role="img" aria-label="Velocity power spectra in decibels, 5 to 120 Hz. Showing ${visible.map(b => b.textContent).join(", ")}." fill="currentColor" font-size="12">
    <text x="0" y="13">Velocity PSD · dB re 1 (m/s)²/Hz</text>
    <text x="${x(62.5)}" y="283" text-anchor="middle">Frequency (Hz)</text>`;
  for (let db = -160; db <= -90; db += 10) {
    svg += `<path d="M40 ${y(db)}H${x(120)}" stroke="var(--line)"/>
      <text x="34" y="${y(db)+4}" text-anchor="end">−${-db}</text>`;
  }
  for (const hz of ticks) {
    svg += `<path d="M${x(hz)} 29V239" stroke="var(--line)" stroke-dasharray="3 4"/><text x="${x(hz)}" y="258" text-anchor="middle">${hz}</text>`;
  }
  for (const button of visible) {
    const key = button.dataset.curve;
    const [color, dash] = styles[key];
    const points = experiment.curves[key].map((db, i) => x(experiment.frequency[i]) + "," + y(db));
    svg += `<polyline points="${points.join(" ")}" fill="none" stroke="var(--${color})"
      stroke-width="2.6" stroke-linecap="round" stroke-dasharray="${dash}"/>`;
  }
  plot.innerHTML = svg + "</svg>";
}

for (const button of curves) {
  button.onclick = () => {
    if (button.getAttribute("aria-disabled") === "true") return;
    button.ariaPressed = String(button.ariaPressed !== "true");
    drawSpectrum();
  };
}
new ResizeObserver(drawSpectrum).observe(plot);

const wide = document.querySelector("#wide");
const tabs = document.querySelectorAll("[data-case]");
const colors = ["#093e52", "#006859", "#7cc7ba", "#b5e0d9", "#e1eeec"];
let selected = 2;

function drawGrid() {
  const {depths, fluxes, cases} = experiment.grids[Number(wide.checked)];
  const {scores, winner: [row, col]} = cases[selected];
  const [depth, flux] = experiment.targets[selected];
  const rows = scores.map((values, i) => {
    const cells = values.map((value, j) => {
      const shade = [1, 4, 8, 16].filter(limit => value >= limit).length;
      const win = i === row && j === col;
      return `<td ${win ? 'class="win" aria-current="true"' : ""}
        style="background:${colors[shade]};color:${shade < 2 ? "white" : "#112f46"}">${value.toFixed(2)}</td>`;
    });
    return `<tr><th scope="row">${depths[i]}</th>${cells.join("")}</tr>`;
  });
  document.querySelector("#grid").innerHTML = `<table>
    <caption>↓ Depth (m) &nbsp; → Flux (kg/(m·s))</caption>
    <thead><tr><th>m ↓</th>${fluxes.map(q => `<th scope="col">${q}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
  document.querySelector("#result").innerHTML = `<table>
    <thead><tr><th>Parameter</th><th>Target</th><th>Best fit</th></tr></thead>
    <tbody><tr><th scope="row">Depth (m)</th><td>${depth}</td><td>${depths[row]}</td></tr>
    <tr><th scope="row">Flux (kg/(m·s))</th><td>${flux}</td><td>${fluxes[col]}</td></tr>
    <tr><th scope="row" colspan="2">Minimum RMSE</th><td>${scores[row][col].toFixed(2)} dB</td></tr></tbody></table>`;

  const note = [
    "Zero flux is the lower bound. Turbulence alone reproduces this target.",
    "The grid contains the target. Both use the same model without added noise.",
    "Neither grid includes the target depth or flux. Finer spacing would test closer pairs.",
    wide.checked
      ? "The wider grid includes the target. The error falls from 3.46 dB to zero."
      : "Both estimates reach their upper limits. The wider grid tests larger values.",
  ];
  document.querySelector("#explain").textContent = note[selected];
}

for (const button of tabs) {
  button.onclick = () => {
    selected = Number(button.dataset.case);
    for (const tab of tabs) tab.ariaPressed = String(tab === button);
    drawGrid();
  };
}
wide.onchange = drawGrid;
drawGrid();

const copy = document.querySelector("#copy");
copy.onclick = async () => {
  const commands = document.querySelector("#commands");
  try {
    await navigator.clipboard.writeText(commands.textContent);
    copy.textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren(commands);
    copy.textContent = "Selected for copying";
  }
  setTimeout(() => { copy.textContent = "Copy commands"; }, 2400);
};

// Fragment links keep the examples bookmarkable and preserve browser history.
function showSection() {
  const sections = [...document.querySelectorAll("main section")];
  const current = sections.find(s => "#" + s.id === location.hash) || sections[0];
  for (const section of sections) section.hidden = section !== current;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + current.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.querySelector(".skip").href = "#" + current.id;
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", showSection);
showSection();
