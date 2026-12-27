(() => {
  const box = document.querySelector(".toolbox");
  const all = selector => [...box.querySelectorAll(selector)];
  const groups = all("[data-filter]");
  const cards = all("[data-group]");
  const input = box.querySelector("#skill-search");
  let group = "全部";

  function select(buttons, active) {
    buttons.forEach(button => button.setAttribute("aria-pressed", String(button === active)));
  }

  const projects = all("[data-project]");
  projects.forEach(item => item.addEventListener("click", () => {
    select(projects, item);
    all("[data-panel]").forEach(panel => panel.hidden = panel.dataset.panel !== item.dataset.project);
  }));
  const steps = all("[data-step]");
  steps.forEach(item => item.addEventListener("click", () => {
    select(steps, item);
    all("[data-example]").forEach(el => el.hidden = el.dataset.example !== item.dataset.step);
  }));

  function filter() {
    const terms = input.value.toLowerCase().trim().split(/\s+/);
    let count = 0;
    for (const item of cards) {
      const text = item.textContent.toLowerCase();
      item.hidden = (group !== "全部" && item.dataset.group !== group) || !terms.every(t => text.includes(t));
      if (!item.hidden) count++;
    }
    box.querySelector("#no-skills").hidden = count > 0;
    box.querySelector("#result-count").textContent = count;
  }
  groups.forEach(button => button.addEventListener("click", () => {
    select(groups, button);
    group = button.dataset.filter;
    filter();
  }));
  input.addEventListener("input", filter);
  function clearFilters() {
    input.value = "";
    groups[0].click();
  }
  box.querySelector("#no-skills button").addEventListener("click", clearFilters);

  function reveal() {
    const card = cards.find(el => "#" + el.id === location.hash);
    if (!card) return;
    clearFilters();
    card.open = true;
    card.scrollIntoView({block: "start"});
  }
  window.addEventListener("hashchange", reveal);
  all('a[href^="#skill-"]').forEach(a => a.addEventListener("click", () => {
    if (a.hash === location.hash) reveal();
  }));
  reveal();

  all("[data-copy]").forEach(button => {
    const label = button.querySelector("span");
    const prompt = button.previousElementSibling;
    let timer;
    button.addEventListener("click", async () => {
      clearTimeout(timer);
      try {
        await navigator.clipboard.writeText(prompt.textContent);
        label.textContent = "已复制";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(prompt);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        label.textContent = "已选中，请手动复制";
      }
      timer = setTimeout(() => label.textContent = "复制提示词", 2200);
    });
  });
})();
