/* ==========================================================================
   xiaoli2002 — Minimalist Technical Blog Client Interactions
   ========================================================================== */
(function () {
  "use strict";

  // Home Screen apps have no browser toolbar.
  const appBack = document.getElementById("appBack");
  if (appBack && (navigator.standalone || window.matchMedia("(display-mode: standalone)").matches)) {
    appBack.hidden = history.length < 2 || !document.referrer.startsWith(location.origin + document.body.dataset.base);
    appBack.addEventListener("click", () => history.back());
  }

  /* 1. Theme Toggle */
  const themeBtn = document.getElementById("themeToggle");
  const diagramSources = new Map();
  function applyMermaidTheme() {
    if (!window.mermaid) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    window.mermaid.initialize({
      startOnLoad: false,
      theme: isDark ? "dark" : "neutral",
      fontFamily: 'system-ui, "PingFang SC", sans-serif',
    });
    const nodes = document.querySelectorAll(".mermaid");
    nodes.forEach((node) => {
      if (!diagramSources.has(node)) diagramSources.set(node, node.textContent);
      node.textContent = diagramSources.get(node);
      node.removeAttribute("data-processed");
    });
    if (nodes.length) {
      window.mermaid.run({ nodes }).catch(() => {});
    }
  }

  themeBtn?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("xl-theme", next); } catch (_) {}
    if (diagramSources.size) applyMermaidTheme();
  });

  /* 2. Mobile Sidebar Drawer & Local Directory Filter */
  const mobileBtn = document.getElementById("mobileMenuBtn");
  const mobileMenu = document.getElementById(mobileBtn.getAttribute("aria-controls"));
  const backdrop = document.getElementById("menuBackdrop");
  const compact = window.matchMedia("(max-width: 860px)");
  function toggleMenu(open) {
    document.body.classList.toggle("menu-open", open);
    mobileBtn.setAttribute("aria-expanded", String(open));
    backdrop.hidden = !open;
    if (open) mobileMenu.querySelector("a")?.focus({preventScroll: true});
    else if (mobileMenu.contains(document.activeElement)) mobileBtn.focus({preventScroll: true});
  }
  mobileBtn.addEventListener("click", () => toggleMenu(backdrop.hidden));
  backdrop.addEventListener("click", () => toggleMenu(false));
  mobileMenu.addEventListener("click", (e) => {
    if (!backdrop.hidden && e.target.closest("a")) toggleMenu(false);
  });
  compact.addEventListener("change", () => toggleMenu(false));

  const readingMode = document.getElementById("readingMode");
  readingMode?.addEventListener("click", () => {
    const focused = document.body.classList.toggle("is-focused");
    readingMode.setAttribute("aria-pressed", String(focused));
    readingMode.querySelector("span").textContent = focused ? "显示目录" : "专注阅读";
  });

  const sidebarFilter = document.getElementById("sidebarFilter");
  const sidebarNav = document.getElementById("sidebarNav");
  sidebarFilter?.addEventListener("input", () => {
    const q = sidebarFilter.value.trim().toLowerCase();
    if (!sidebarNav) return;
    let matches = 0;
    sidebarNav.querySelectorAll(".side-group").forEach((group) => {
      if (q && !group.hasAttribute("data-initial-open")) group.dataset.initialOpen = String(group.open);
      const topicMatch = group.querySelector(".side-group-name").textContent.toLowerCase().includes(q);
      let visibleCount = 0;
      group.querySelectorAll(".side-link").forEach((link) => {
        const match = !q || topicMatch || link.textContent.toLowerCase().includes(q);
        link.hidden = !match;
        if (match) visibleCount++;
      });
      matches += visibleCount;
      group.hidden = visibleCount === 0;
      if (q && visibleCount > 0) group.open = true;
      if (!q && group.hasAttribute("data-initial-open")) {
        group.open = group.dataset.initialOpen === "true";
        delete group.dataset.initialOpen;
      }
    });
    document.getElementById("noSideResults").hidden = matches > 0;
    mobileMenu.scrollTop = 0;
  });

  // Keep the article's scroll position intact, including links to a heading.
  const activeSideLink = sidebarNav?.querySelector(".side-link.is-active");
  if (activeSideLink) {
    activeSideLink.setAttribute("aria-current", "page");
    mobileMenu.scrollTop = Math.max(0, activeSideLink.offsetTop - mobileMenu.clientHeight / 2);
  }

  /* 3. KaTeX, Highlight.js, Mermaid, Copy Code & Image Lightbox */
  window.addEventListener("DOMContentLoaded", () => {
    const prose = document.getElementById("noteProse");
    if (!prose) return;
    function script(src, ready) {
      const tag = document.createElement("script");
      tag.src = "https://cdn.jsdelivr.net/" + src;
      tag.onload = ready;
      document.head.append(tag);
    }
    function typeset() {
      window.renderMathInElement(prose, {
        delimiters: [
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
    if (prose.querySelector(".math-inline, .math-display")) {
      const css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css";
      document.head.append(css);
      script("npm/katex@0.16.11/dist/katex.min.js", () =>
        script("npm/katex@0.16.11/dist/contrib/auto-render.min.js", typeset));
    }
    if (prose.querySelector(".code-block")) {
      script("gh/highlightjs/cdn-release@11.10.0/build/highlight.min.js", () => {
        prose.querySelectorAll(".code-block pre code").forEach(el => window.hljs.highlightElement(el));
      });
    }
    if (prose.querySelector(".mermaid")) {
      script("npm/mermaid@11/dist/mermaid.min.js", applyMermaidTheme);
    }
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.innerText || "";
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = "已复制";
        setTimeout(() => (btn.textContent = "复制"), 1400);
      } catch (_) {}
    });
  });

  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  document.querySelectorAll(".md-figure img").forEach((img) => {
    img.addEventListener("click", () => {
      if (!lightbox || !lightboxImg) return;
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt || "";
      lightbox.hidden = false;
    });
  });
  lightbox?.addEventListener("click", () => {
    lightbox.hidden = true;
  });

  /* 4. Follow the current topic or heading, including long sections and direct URLs. */
  const targets = Array.from(document.querySelectorAll("#tocNav a, .jump-chip"), (link) => ({
    link,
    section: document.getElementById(decodeURIComponent(link.hash.slice(1))),
  })).filter((entry) => entry.section);
  if (targets.length) {
    let active;
    let pending = false;
    function followSection() {
      pending = false;
      const top = document.querySelector(".topbar").offsetHeight + 40;
      const atBottom = window.scrollY > 0 &&
        window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 3;
      let next = targets[0].link;
      for (const { link, section } of targets) {
        if (!atBottom && section.getBoundingClientRect().top > top) break;
        next = link;
      }
      if (active === next) return;
      active?.classList.remove("is-active");
      active?.removeAttribute("aria-current");
      active = next;
      active.classList.add("is-active");
      active.setAttribute("aria-current", "location");
      const panel = active.closest(".outline-rail-inner, .jump-bar");
      if (panel && panel.scrollHeight > panel.clientHeight) {
        const offset = active.getBoundingClientRect().top - panel.getBoundingClientRect().top;
        if (offset < 0 || offset + active.offsetHeight > panel.clientHeight)
          panel.scrollTop += offset - panel.clientHeight / 2;
      }
    }
    function track() {
      if (!pending) window.requestAnimationFrame(followSection);
      pending = true;
    }
    window.addEventListener("scroll", track, { passive: true });
    window.addEventListener("resize", track);
    window.addEventListener("load", track);
    track();
  }

  // Keep the document controls usable while article renderers load.
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (lightbox && !lightbox.hidden) lightbox.hidden = true;
      else if (!backdrop.hidden) toggleMenu(false);
    }
    if (event.key === "Tab" && !backdrop.hidden) {
      const items = Array.from(mobileMenu.querySelectorAll("a, button, input, summary"))
        .filter(el => el.getClientRects().length && getComputedStyle(el).visibility === "visible");
      const first = items[0], last = items[items.length - 1];
      if (first && (!items.includes(document.activeElement) ||
          (event.shiftKey ? document.activeElement === first : document.activeElement === last))) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      }
    }
  });

  const tabs = document.querySelectorAll(".home-notes button[aria-controls]");
  tabs.forEach(btn => btn.addEventListener("click", () => {
    tabs.forEach(tab => {
      tab.setAttribute("aria-pressed", String(btn === tab));
      document.getElementById(tab.getAttribute("aria-controls")).hidden = btn !== tab;
    });
  }));
})();
