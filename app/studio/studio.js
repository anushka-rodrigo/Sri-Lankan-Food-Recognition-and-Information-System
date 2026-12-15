function mount(root, send) {
const byId = id => root.querySelector("#" + id);
const queue = byId("queue"), result = byId("result"), drop = byId("drop");
const analyze = byId("analyze"), clear = byId("clear"), status = byId("status");
const scanActions = clear.parentElement;
const photos = [];
const batchProgress = byId("batch-progress");
const batchToggle = byId("batch-toggle");
const previewHeading = byId("preview-heading");
const analysisProgress = byId("analysis-progress");
const analysisHeading = byId("analysis-heading");
const analysisSteps = [...analysisProgress.querySelectorAll("li")];
const intro = root.querySelector(".intro");
const photoTips = intro.querySelector(".photo-tips");
const captureRow = root.querySelector(".capture-row");
const batchDrawer = root.querySelector(".batch-drawer");
const batchIcon = batchToggle.querySelector(".batch-icon");
let batchAnimations = [];
batchToggle.onclick = () => {
  const expanding = batchToggle.getAttribute("aria-expanded") === "false";
  batchToggle.setAttribute("aria-expanded", String(expanding));
  batchDrawer.inert = !expanding;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tiles = [...queue.children];
  const targets = batchProgress.hidden ? tiles : [batchProgress, ...tiles];
  const starts = targets.map(target => {
    if (batchDrawer.hidden) return {opacity: 0, transform: "translateX(-8px)"};
    const style = getComputedStyle(target);
    return {opacity: style.opacity, transform: style.transform};
  });
  batchAnimations.forEach(animation => animation.cancel());
  batchAnimations = [];
  if (reducedMotion) {
    batchDrawer.hidden = !expanding;
    return;
  }
  batchDrawer.hidden = false;
  const stagger = Math.min(50, 360 / Math.max(1, targets.length - 1));
  const animations = targets.map((target, index) => target.animate([
    starts[index],
    expanding ? {opacity: 1, transform: "none"} : {opacity: 0, transform: "translateX(-8px)"}
  ], {
    duration: 170,
    delay: (expanding ? index : targets.length - 1 - index) * stagger,
    easing: "ease-out",
    fill: "both"
  }));
  batchAnimations = animations;
  Promise.allSettled(animations.map(animation => animation.finished)).then(() => {
    if (batchAnimations !== animations) return;
    batchDrawer.hidden = !expanding;
    animations.forEach(animation => animation.cancel());
    batchAnimations = [];
  });
  batchIcon.getAnimations().forEach(animation => animation.cancel());
  const tilt = expanding ? 18 : -18;
  batchIcon.animate([
    {transform: "rotate(0) scale(1)"},
    {transform: "rotate(" + tilt + "deg) scale(1.14)", offset: .42},
    {transform: "rotate(0) scale(1)"}
  ], {duration: 320, easing: "ease-in-out"});
};
byId("help").onclick = () => byId("tips").showModal();
const about = byId("project-about");
root.querySelector(".about-link").onclick = () => {
  about.focus({preventScroll: true});
  about.scrollIntoView({
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"
  });
};
for (const sample of about.querySelectorAll("[data-sample]")) {
  sample.onclick = () => {
    const encoded = sample.querySelector("img").src.split(",")[1];
    const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
    addPhotos([new File([bytes], sample.dataset.sample, {type: "image/jpeg"})]);
    analyze.focus({preventScroll: true});
  };
}
const aboutObserver = new IntersectionObserver(entries => {
  if (!root.isConnected) return aboutObserver.disconnect();
  for (const [index, entry] of entries.entries()) {
    if (!entry.isIntersecting) continue;
    aboutObserver.unobserve(entry.target);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) continue;
    entry.target.animate([{opacity: 0, transform: "translateY(16px)"}, {opacity: 1, transform: "translateY(0)"}],
      {duration: 450, delay: index * 60, easing: "cubic-bezier(.2,.75,.25,1)", fill: "backwards"});
  }
}, {root: root.querySelector("main"), threshold: .2});
about.querySelectorAll(".sample-spread, article, .project-team").forEach(item => aboutObserver.observe(item));


let selected = 0, working = false, scanning = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function addPhotos(files) {
  if (working) return;
  if (!files.length) return;
  selected = photos.length;
  for (const file of files) photos.push({file, url: URL.createObjectURL(file)});
  render();
}

function updateAnalysisSteps() {
  analysisSteps.forEach((step, index) => {
    const current = index === scanning.step;
    step.classList.toggle("done", index < scanning.step);
    step.classList.toggle("current", current);
    if (current) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
}

function revealStage(stage, initial) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  function reveal(node, delay = 0, offset = 8) {
    if (!node) return;
    node.animate([
      {opacity: 0, transform: "translateY(" + offset + "px)"},
      {opacity: 1, transform: "translateY(0)"}
    ], {duration: 380, delay, easing: "cubic-bezier(.2,.75,.25,1)", fill: "backwards"});
  }
  if (initial) reveal(root.querySelector("header"), 0, -6);
  if (stage === "upload") {
    reveal(intro);
    reveal(root.querySelector(".upload-window"), 60, 0);
  } else if (stage === "preview") {
    reveal(previewHeading);
    reveal(photoTips, 45);
    reveal(scanActions, 80);
    reveal(root.querySelector(".system-overview"), 120);
  } else if (stage === "scanning") {
    reveal(analysisHeading);
    analysisSteps.forEach((step, index) => reveal(step, 35 * index));
    reveal(photoTips, 100);
  } else {
    reveal(result.querySelector(".result-panel"), 0, 0);
    reveal(result.querySelector(".result-card-header"), 30);
    reveal(result.querySelector(".closest-matches"), 100);
    reveal(batchToggle, 140, 0);
  }
}

function render() {
  const previousStage = root.dataset.stage;
  analyze.disabled = working || !photos.some(photo => !photo.result && !photo.error);
  analyze.hidden = analyze.disabled;
  root.dataset.stage = working ? "scanning" : !photos.length ? "upload" : analyze.disabled ? "results" : "preview";
  result.hidden = !photos.length;
  const showingResults = root.dataset.stage === "results";
  batchToggle.hidden = !showingResults;
  if (!showingResults || previousStage !== "results") {
    batchAnimations.forEach(animation => animation.cancel());
    batchAnimations = [];
    batchDrawer.hidden = showingResults;
    batchDrawer.inert = showingResults;
    batchToggle.setAttribute("aria-expanded", "false");
  }
  analysisProgress.hidden = !working;
  if (working) {
    const heading = photos.length === 1 ? "Analyzing your dish" :
      "Analyzing photo " + (photos.indexOf(scanning) + 1) + " of " + photos.length;
    if (analysisHeading.textContent !== heading) analysisHeading.textContent = heading;
    updateAnalysisSteps();
    analysisProgress.after(photoTips);
  } else if (root.dataset.stage === "preview") {
    previewHeading.after(photoTips);
  } else if (photoTips.parentElement !== intro) {
    intro.append(photoTips);
  }
  const analyzed = photos.filter(photo => photo.result).length;
  const failed = photos.filter(photo => photo.error).length;
  batchProgress.hidden = photos.length < 2;
  batchProgress.textContent = photos.length > 1
    ? analyzed + " of " + photos.length + " analyzed" + (failed ? " · " + failed + " failed" : "")
    : "";
  clear.textContent = analyze.disabled ? "Scan another dish" : "Clear";
  analyze.textContent = photos.length > 1 ? "Analyze photos" : "Analyze dish";
  clear.hidden = working || !photos.length;
  clear.disabled = working;
  status.textContent = "";
  drop.inert = working;
  for (const id of ["files", "camera"]) {
    byId(id).disabled = working;
    captureRow.querySelector('label[for="' + id + '"]').setAttribute("aria-disabled", String(working));
  }
  root.querySelector(".camera").inert = working;
  root.querySelector(".browse").inert = working;
  const focused = root.getRootNode().activeElement;
  const hadQueueFocus = queue.contains(focused);
  queue.replaceChildren();
  photos.forEach((photo, index) => {
    const button = element("button", "", "thumb");
    button.setAttribute("aria-pressed", String(index === selected));
    const img = element("img");
    img.src = photo.url;
    img.alt = "";
    const label = photo.error ? "Failed" : photo.result
      ? photo.result.answer?.lookup_name || "Not sure"
      : photo === scanning ? "Analyzing" : "Queued";
    button.append(img, element("span", label, "thumb-label"));
    button.onclick = () => {
      selected = index;
      render();
      queue.children[index].querySelector(".thumb").focus({preventScroll: true});
      root.querySelector("main").scrollTop = 0;
    };
    button.dataset.state = photo.error ? "error" : photo.result ? "done" : photo === scanning ? "active" : "queued";
    button.setAttribute("aria-label", "View " + photo.file.name + ", " + label);
    const tile = element("div", "", "thumb-wrap");
    tile.append(button);
    const remove = element("button", "×", "remove-photo");
    remove.setAttribute("aria-label", "Remove " + photo.file.name);
    remove.disabled = working;
    remove.onclick = () => {
      URL.revokeObjectURL(photo.url);
      photos.splice(index, 1);
      if (index < selected || selected >= photos.length) selected = Math.max(0, selected - 1);
      render();
    };
    tile.append(remove);
    queue.append(tile);
  });
  if (hadQueueFocus && !working) (queue.children[selected]?.querySelector(".thumb") ?? byId("drop")).focus({preventScroll: true});
  showResult();
  if (previousStage !== root.dataset.stage) {
    root.querySelector("main").scrollTop = 0;
    revealStage(root.dataset.stage, !previousStage);
  }
}

function showResult() {
  const photo = photos[selected];
  const showingResults = root.dataset.stage === "results";
  if (!showingResults && clear.parentElement !== scanActions) scanActions.prepend(clear);
  const readyToAnalyze = root.dataset.stage === "preview" && photo && !photo.result && !photo.error;
  previewHeading.hidden = !readyToAnalyze;
  const focused = root.getRootNode().activeElement;
  const captureFocus = captureRow.contains(focused) ? focused : null;
  if (!photo) {
    drop.after(captureRow);
    result.replaceChildren();
    captureFocus?.focus({preventScroll: true});
    return;
  }
  const content = element("div", "", "reveal");
  const previousImage = result.querySelector(".preview");
  const samePhoto = previousImage?.src === photo.url;
  const image = samePhoto ? previousImage : element("img", "", "preview");
  if (!samePhoto) {
    image.src = photo.url;
    image.alt = "Selected food photo";
    image.addEventListener("load", () => {
      if (!image.isConnected || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      image.animate([
        {opacity: 0, transform: "scale(.95)"},
        {opacity: 1, transform: "scale(1)"}
      ], {duration: 420, easing: "cubic-bezier(.2,.75,.25,1)"});
    }, {once: true});
  }
  const frame = element("div", "", "photo-frame");
  if (working && photo === scanning) frame.classList.add("is-scanning");
  frame.append(image);
  const overview = element("div", "", "result-overview");
  const identity = element("div", "", "dish-identity");
  const resultPanel = !working && (photo.result || photo.error) ? element("div", "", "result-panel") : null;
  const filename = element("p", (selected + 1) + " / " + photos.length + " · " + photo.file.name, "filename muted");
  filename.title = photo.file.name;
  const photoWindow = element("div", "", "photo-window");
  photoWindow.append(frame, filename, captureRow);
  overview.append(photoWindow);
  if (resultPanel) {
    const cardHeader = element("div", "", "result-card-header");
    cardHeader.append(identity);
    if (showingResults) cardHeader.append(clear);
    resultPanel.append(cardHeader);
  } else if (!working && !readyToAnalyze) {
    overview.append(identity);
  }
  content.append(overview);
  if (resultPanel) content.append(resultPanel);
  result.replaceChildren(content);
  captureFocus?.focus({preventScroll: true});
  if (working) return;
  if (photo.error) {
    identity.prepend(element("h2", "Could not analyze photo"));
    identity.append(element("p", photo.error, "error"));
    if (photo.retryable && !working) {
      const retry = element("button", "Try again");
      retry.onclick = () => {
        delete photo.error;
        delete photo.retryable;
        status.textContent = "Photo ready to analyze again.";
        analyze.onclick();
      };
      identity.append(retry);
    }
    return;
  }
  const data = photo.result;
  if (!data) return;
  identity.prepend(element("h2", data.answer?.display_name || "Not sure"));
  if (data.answer) {
    const confidence = Math.round(data.confidence * 100) + "% match";
    identity.append(element("p", confidence, "signal"));
  } else {
    identity.append(element("p", "Frame one dish in good light.", "muted"));
    const tryAgain = element("button", "Try another photo", "primary try-another");
    tryAgain.disabled = working;
    tryAgain.onclick = () => byId("files").click();
    identity.append(tryAgain);
  }
  const matches = element("section", "", "closest-matches");
  const toggle = element("button", "", "match-toggle");
  toggle.type = "button";
  const rankingIcon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  rankingIcon.setAttribute("viewBox", "0 0 24 24");
  rankingIcon.setAttribute("aria-hidden", "true");
  const rankingPath = document.createElementNS(rankingIcon.namespaceURI, "path");
  rankingPath.setAttribute("d", "M9 5h11M9 12h8M9 19h5M4 5h.01M4 12h.01M4 19h.01");
  rankingIcon.append(rankingPath);
  toggle.append(rankingIcon, element("span", "Dish predictions"));
  toggle.setAttribute("aria-controls", "closest-dish-matches");
  const drawer = element("div", "", "match-drawer");
  drawer.id = "closest-dish-matches";
  const drawerContent = element("div", "", "match-drawer-content");
  function setMatchesOpen(open) {
    toggle.setAttribute("aria-expanded", String(open));
    drawer.inert = !open;
  }
  setMatchesOpen(false);
  toggle.onclick = () => setMatchesOpen(toggle.getAttribute("aria-expanded") === "false");
  const matchList = element("ol", "", "match-list");
  for (const [index, match] of data.top3.entries()) {
    const row = element("li", "", "match-row");
    row.style.setProperty("--match-delay", (index * 85) + "ms");
    const name = element("span", match.display_name, "match-name");
    name.title = match.display_name;
    const percentage = element("span", (match.prob * 100).toFixed(1) + "%", "match-percentage");
    const meter = element("div", "", "meter");
    meter.setAttribute("aria-hidden", "true");
    const fill = element("span");
    fill.style.width = (100 * match.prob) + "%";
    meter.append(fill);
    row.append(name, meter, percentage);
    matchList.append(row);
  }
  drawerContent.append(matchList);
  drawer.append(drawerContent);
  matches.append(toggle, drawer);
  overview.append(matches);
  if (data.food) showFood(resultPanel, data.food, photo);
}

function sourceItem(value) {
  const item = element("li");
  let start = 0;
  for (const match of value.matchAll(/https?:\/\/[^\s<>"']+/gi)) {
    const address = match[0].replace(/[.,;:!?]+$/, "");
    let url;
    try { url = new URL(address); } catch { continue; }
    item.append(value.slice(start, match.index));
    const link = element("a", url.hostname.replace(/^www\./, ""));
    link.href = url.href;
    link.title = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", link.textContent + " (opens in a new tab)");
    item.append(link);
    start = match.index + address.length;
  }
  item.append(value.slice(start));
  return item;
}

function showFood(parent, food, photo) {
  const wrapper = element("section", "", "food-details");
  const tabs = element("div", "", "food-tabs");
  tabs.setAttribute("aria-label", "Dish details");
  const panel = element("div", "", "food-panel");
  const names = ["Nutrition", "Ingredients", "Method", "Sources"];
  const buttons = names.map((name, index) => {
    const button = element("button", name);
    button.type = "button";
    button.onclick = () => select(index);
    tabs.append(button);
    return button;
  });
  const number = value => {
    if (value === null || value === undefined || String(value).trim() === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
  };
  const display = (value, unit = "") => number(value) === null ? "Not available" : String(value) + unit;
  function select(index) {
    photo.detailIndex = index;
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    panel.replaceChildren();
    const body = element("div", "", "food-reveal");
    panel.append(body);
    if (index === 0) {
      const heading = element("div", "", "food-serving");
      heading.append(element("span", "Reference serving", "food-eyebrow"), element("span", food.serving_description || "Serving size not available"));
      const overview = element("div", "", "food-overview");
      const energy = element("div", "", "food-energy");
      energy.append(heading);
      const total = element("div", "", "food-total");
      total.append(element("strong", display(food.kcal)), element("span", number(food.kcal) === null ? "" : "kcal"));
      const basis = food.status === "reported" ? "Published nutrition estimate" :
        food.status === "estimated" ? "Estimated nutrition" : "Nutrition data limited";
      energy.append(total, element("span", basis, "food-estimate"));
      const chart = element("div", "", "food-chart");
      const macros = [
        {name: "Protein", field: "protein_g", factor: 4, color: "var(--protein)"},
        {name: "Carbs", field: "carbs_g", factor: 4, color: "var(--carbs)"},
        {name: "Fat", field: "fat_g", factor: 9, color: "var(--fat)"}
      ];
      const complete = macros.every(item => number(food[item.field]) !== null);
      const macroEnergy = complete ? macros.reduce((sum, item) => sum + number(food[item.field]) * item.factor, 0) : 0;
      const svgNode = (tag, attributes) => {
        const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        return node;
      };
      const svg = svgNode("svg", {viewBox: "0 0 120 120", class: "macro-ring", role: "group", "aria-label": "Energy by macronutrient"});
      const center = element("div", "", "food-chart-center");
      center.append(element("strong", "Energy"), element("span", "macro split"));
      const wire = svgNode("svg", {viewBox: "0 0 120 120", class: "macro-wire", "aria-hidden": "true"});
      const line = svgNode("path", {pathLength: 1});
      const pin = svgNode("circle", {r: 3});
      wire.append(line, pin);
      const tip = element("div", "", "macro-tip");
      tip.setAttribute("aria-hidden", "true");
      chart.append(svg, center, wire, tip);
      const hide = () => chart.classList.remove("inspecting");
      let offset = 0;
      if (macroEnergy > 0) for (const item of macros) {
        const grams = number(food[item.field]);
        const kcal = grams * item.factor;
        const share = kcal / macroEnergy * 100;
        item.percentage = Number(share.toFixed(2)) + "%";
        if (!share) continue;
        const boundary = offset * Math.PI / 50;
        const angle = (offset + share / 2) * Math.PI / 50;
        const dx = Math.sin(angle), dy = -Math.cos(angle);
        const geometry = {
          cx: 60, cy: 60, r: 49, fill: "none", pathLength: 100,
          "stroke-width": 14, "stroke-linecap": "butt",
          "stroke-dasharray": share + " " + Math.max(0, 100 - share),
          "stroke-dashoffset": -offset, transform: "rotate(-90 60 60)"
        };
        offset += share;
        const segment = svgNode("g", {class: "macro-segment"});
        const amount = grams + " g · " + Number(kcal.toFixed(2)) + " kcal";
        const hit = svgNode("circle", {...geometry, stroke: "transparent", tabindex: 0, role: "img",
          "aria-label": item.name + ", " + amount + ", " + item.percentage + " of macro energy"});
        const lift = svgNode("g", {class: "macro-lift"});
        lift.style.setProperty("--lift", "translate(" + dx * 5 + "px," + dy * 5 + "px)");
        // Keep the full share as the hit target. Move only one open arc, with
        // its own separator space so no stationary divider crosses the lift.
        const sweep = share * Math.PI / 50;
        const inset = share >= 100 ? 0 : Math.min(.8 / 49, sweep * .15);
        const point = a => (60 + 49 * Math.sin(a)) + " " + (60 - 49 * Math.cos(a));
        const arc = "M" + point(boundary + inset) +
          " A49 49 0 0 1 " + point(angle) +
          " A49 49 0 0 1 " + point(boundary + sweep - inset);
        lift.append(svgNode("path", {
          d: arc, fill: "none", stroke: item.color, "stroke-width": 14,
          "stroke-linecap": "butt", pathLength: 100, "stroke-dasharray": "100 100", class: "food-arc"
        }));
        segment.append(hit, lift);
        svg.append(segment);
        const show = () => {
          const x = 60 + dx * 54, y = 60 + dy * 54;
          const edge = dy > 0 ? 123 : -3;
          pin.setAttribute("cx", x);
          pin.setAttribute("cy", y);
          line.setAttribute("d", "M" + x + " " + y + " V" + (edge + (dy > 0 ? -8 : 8)) + " L" + (x - 8) + " " + edge + " H-6 L-12 " + (dy > 0 ? 117 : 3) + " V" + (dy > 0 ? 84 : 36) + " H-24");
          chart.style.setProperty("--accent", item.color);
          chart.classList.toggle("tip-below", dy > 0);
          tip.replaceChildren(element("strong", item.name + " · " + item.percentage), element("span", amount));
          chart.classList.add("inspecting");
        };
        hit.onpointerenter = hit.onfocus = hit.onclick = show;
        hit.onpointerleave = hit.onblur = hide;
        hit.onkeydown = event => { if (event.key === "Escape") hit.blur(); };
      }
      overview.append(energy);
      if (macroEnergy > 0) overview.append(chart);
      body.append(overview);
      const note = element("p", "The photo identifies the dish. Values are for the reference serving above. Your portion, ingredients and cooking oil can change the totals.", "food-footnote");
      if (["kcal", "protein_g", "carbs_g", "fat_g", "fiber_g"].some(key => number(food[key]) === null)) {
        note.append(" ", element("strong", "“Not available” means the source lacks a value. It does not mean zero."));
      }
      body.append(note);
      const grid = element("div", "", "food-macros");
      for (const item of [...macros, {name: "Fibre", field: "fiber_g", color: "var(--fibre)"}]) {
        const tile = element("div", "", "food-metric");
        tile.style.setProperty("--metric", item.color);
        const label = element("div", "", "food-metric-label");
        const icons = {
          Protein: "M8 14a6 6 0 1 1 5 3l-3 3a2 2 0 1 1-3-3l2-2Z M15 8l1 1",
          Carbs: "M4 20 16 8M7 17Q1 14 4 9q5 2 3 8Zm5-5Q6 9 9 4q5 2 3 8Zm3-3q0-7 6-7 0 7-6 7ZM7 17q6-3 9 1-5 4-9-1Zm5-5q6-3 9 1-5 4-9-1Z",
          Fat: "M12 2C9 8 5 11 5 15a7 7 0 0 0 14 0c0-4-4-7-7-13ZM9 15q0 2 2 3",
          Fibre: "M4 19Q0 4 21 3q0 20-17 16Zm-1 2L15 9"
        };
        const icon = document.createElementNS(svg.namespaceURI, "svg");
        icon.setAttribute("viewBox", "0 0 24 24");
        icon.setAttribute("aria-hidden", "true");
        const path = document.createElementNS(svg.namespaceURI, "path");
        path.setAttribute("d", icons[item.name]);
        icon.append(path);
        label.append(element("span", item.name), icon);
        tile.append(label, element("strong", display(food[item.field], " g")));
        if (item.factor && macroEnergy > 0) tile.append(element("small", item.percentage + " of macro energy"));
        else tile.append(element("small", item.factor ? "Energy share unavailable" : "Dietary fibre"));
        grid.append(tile);
      }
      body.append(element("h3", "Macronutrients"), grid);
      if (macroEnergy > 0) body.append(element("p", "Energy shares use 4 kcal/g for protein and carbs and 9 kcal/g for fat.", "food-footnote"));
    } else {
      const raw = index === 1 ? food.ingredients : index === 2 ? food.steps : food.source;
      const values = raw ? String(raw).split(index === 1 ? /;/ : index === 2 ? /\s+(?=\d+\.\s)/ : /\|/).map(value => value.trim()).filter(Boolean) : [];
      body.append(element("span", index === 2 ? "COOKING STEPS" : names[index].toUpperCase(), "food-eyebrow"));
      if (index === 1) body.append(element("p", "Amounts are for the full recipe. The ingredients in your dish may differ.", "food-footnote"));
      if (!values.length || values.every(value => value === "N/A")) body.append(element("p", "Not available", "food-muted"));
      else {
        const list = element(index === 2 ? "ol" : "ul", "", "food-list");
        for (const value of values) {
          if (index === 3) list.append(sourceItem(value));
          else list.append(element("li", index === 2 ? value.replace(/^\d+\.\s*/, "") : value));
        }
        body.append(list);
      }
    }
  }
  wrapper.append(tabs, panel);
  parent.append(wrapper);
  select(Number.isInteger(photo.detailIndex) && photo.detailIndex >= 0 && photo.detailIndex < 4 ? photo.detailIndex : 0);
}

for (const id of ["files", "camera"]) {
  const input = byId(id);
  input.onchange = () => { addPhotos(input.files); input.value = ""; };
  for (const label of root.querySelectorAll('label[for="' + id + '"]')) label.onkeydown = event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input.click();
    }
  };
}
// Keep native capture on phones and request a stream only on desktop interaction.
const cameraDialog = byId("viewfinder");
const video = byId("live");
const capture = byId("capture");
const cameraLabel = root.querySelector(".camera");
cameraDialog.onclose = () => {
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
};
video.onloadeddata = () => { capture.disabled = false; };
cameraLabel.onclick = async event => {
  if (window.matchMedia("(pointer: coarse)").matches) return;
  event.preventDefault();
  if (working || cameraDialog.open) return;
  capture.disabled = true;
  cameraDialog.showModal();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 1280}, height: {ideal: 720}}, audio: false
    });
    if (!cameraDialog.open || !root.isConnected) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    video.srcObject = stream;
    await video.play();
  } catch {
    cameraDialog.close();
    status.textContent = "Camera unavailable. Allow camera access or choose a photo instead.";
  }
};
cameraLabel.onkeydown = event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    cameraLabel.click();
  }
};
capture.onclick = () => {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  cameraDialog.close();
  canvas.toBlob(blob => {
    if (blob) addPhotos([new File([blob], "meal.jpg", {type: "image/jpeg"})]);
    else status.textContent = "Could not capture the photo. Please try again.";
  }, "image/jpeg", 0.94);
};
function pastePhotos(event) {
  if (!root.isConnected || event.defaultPrevented || root.querySelector("dialog[open]")) return;
  const target = event.composedPath()[0];
  if (target.isContentEditable || target.matches?.("input, textarea, select")) return;
  const images = Array.from(event.clipboardData?.files ?? []).filter(file => file.type.startsWith("image/"));
  if (!images.length) return;
  event.preventDefault();
  if (working) {
    status.textContent = "Wait for analysis to finish before pasting photos.";
    return;
  }
  addPhotos(images);
}

drop.ondragover = event => { event.preventDefault(); if (!working) drop.classList.add("active"); };
drop.ondragleave = () => drop.classList.remove("active");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("active");
  if (!working) addPhotos(event.dataTransfer.files);
  else status.textContent = "Wait for analysis to finish before adding more photos.";
};
clear.onclick = () => {
  photos.forEach(photo => URL.revokeObjectURL(photo.url));
  photos.length = 0;
  selected = 0;
  status.textContent = "";
  render();
  byId("drop").focus({preventScroll:true});
};
analyze.onclick = async () => {
  working = true;
  const pending = photos.filter(photo => !photo.result && !photo.error);
  try {
    for (const photo of pending) {
      scanning = photo;
      photo.step = 1;
      render();
      try {
        const advance = step => {
          photo.step = step;
          updateAnalysisSteps();
        };
        const data = await send(photo.file, () => advance(2));
        if (!data.error) {
          advance(3);
          // Let the final transition paint before the light results view.
          if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
            await new Promise(resolve => setTimeout(resolve, 380));
        }
        if (data.error) {
          photo.error = data.error;
          photo.retryable = data.retryable;
        }
        else photo.result = data;
      } catch {
        photo.error = "Analysis failed. Try this photo again.";
        photo.retryable = true;
      }
    }
  } finally {
    scanning = null;
    working = false;
  }
  render();
  result.focus({preventScroll:true});
};
render();
return pastePhotos;
}

const instances = new WeakMap();

export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector(".food-studio");
  let state = instances.get(root);
  if (!state) {
    state = {pending: null};
    instances.set(root, state);
    state.pastePhotos = mount(root, async (file, prepared) => {
      if (file.size > 20 * 1024 * 1024) return {error: "Choose a photo smaller than 20 MB."};
      const image = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      prepared();
      const id = crypto.randomUUID?.() ?? String(Date.now()) + Math.random();
      return new Promise(resolve => {
        const timer = setTimeout(() => {
          if (state.pending?.id !== id) return;
          state.pending = null;
          resolve({error: "The analysis timed out. Try again.", retryable: true});
        }, 90000);
        state.pending = {id, resolve, timer};
        setTriggerValue("analysis_request", {id, image});
      });
    });
  }
  if (state.pending && data?.reply?.id === state.pending.id) {
    const {resolve, timer} = state.pending;
    clearTimeout(timer);
    state.pending = null;
    resolve(data.reply.result);
  }
  root.ownerDocument.addEventListener("paste", state.pastePhotos);
  return () => root.ownerDocument.removeEventListener("paste", state.pastePhotos);
}
