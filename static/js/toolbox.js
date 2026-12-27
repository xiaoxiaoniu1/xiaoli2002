(() => {
  const box = document.querySelector(".toolbox");
  const all = selector => [...box.querySelectorAll(selector)];
  const nav = all(".tool-pick a");
  const tools = all("[data-tool]");
  const guide = box.querySelector(".workbench");

  function showTool() {
    const active = nav.find(link => link.hash === location.hash);
    if (!active) return;
    nav.forEach(link => {
      if (link === active) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
    tools.forEach(tool => tool.hidden = "#skill-" + tool.dataset.tool !== active.hash);
    const top = guide.getBoundingClientRect().top;
    if (top < 60 || top > window.innerHeight / 2) guide.scrollIntoView({block: "start"});
  }
  window.addEventListener("hashchange", showTool);
  all('a[href^="#skill-"]').forEach(a => a.addEventListener("click", () => {
    if (a.hash === location.hash) showTool();
  }));
  showTool();

  tools.forEach(tool => {
    const buttons = tool.querySelectorAll(".choices button");
    const samples = tool.querySelectorAll(".sample");
    buttons.forEach((button, i) => button.addEventListener("click", () => {
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      samples.forEach((sample, j) => sample.hidden = i !== j);
    }));
  });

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
