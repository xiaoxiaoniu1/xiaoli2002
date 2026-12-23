/* ==========================================================================
   xiaoli2002 — Minimalist Technical Blog Client Interactions
   ========================================================================== */
(function () {
  "use strict";

  const BASE = document.body.getAttribute("data-base") || "/";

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
    if (prose && window.renderMathInElement) {
      window.renderMathInElement(prose, {
        delimiters: [
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
    if (window.hljs) {
      document.querySelectorAll(".code-block pre code").forEach((el) => {
        window.hljs.highlightElement(el);
      });
    }
    applyMermaidTheme();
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

  /* 5. Cmd+K Search Command Palette */
  const searchModal = document.getElementById("searchModal");
  const searchInput = document.getElementById("searchInput");
  const searchResults = document.getElementById("searchResults");
  let searchIndex = null;
  let returnFocus;
  let activeIdx = 0;
  let currentMatches = [];

  async function ensureSearchIndex() {
    if (searchIndex) return searchIndex;
    try {
      const resp = await fetch(`${BASE}search-index.json`);
      if (!resp.ok) throw new Error("Search index not available");
      searchIndex = await resp.json();
    } catch (_) {
      searchResults.textContent = "搜索暂时不可用，请稍后重试。";
    }
    return searchIndex;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderSearch(query) {
    if (!searchResults || !searchIndex) return;
    const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const scored = searchIndex
      .map((item) => {
        if (!terms.length) return { item, score: 1 };
        let total = 0;
        const t = item.title.toLowerCase();
        const s = (item.section || "").toLowerCase();
        const c = (item.category || "").toLowerCase();
        const h = (item.headings || []).join(" ").toLowerCase();
        const body = (item.text || "").toLowerCase();
        for (const q of terms) {
          let sc = 0;
          if (t.includes(q)) sc += 15;
          if (s.includes(q)) sc += 8;
          if (h.includes(q)) sc += 6;
          if (c.includes(q)) sc += 4;
          if (body.includes(q)) sc += 2;
          if (!sc) return { item, score: 0 };
          total += sc;
        }
        return { item, score: total };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 12);

    currentMatches = scored.map((x) => x.item);
    activeIdx = 0;
    if (!currentMatches.length) {
      searchResults.innerHTML = `<div class="search-empty">未找到包含 “${esc(query)}” 的笔记</div>`;
      return;
    }
    searchResults.innerHTML = currentMatches
      .map(
        (it, idx) => `
        <a class="search-item${idx === 0 ? " is-selected" : ""}" href="${esc(it.url)}">
          <div class="search-item-top">
            <strong>${esc(it.title)}</strong>
            <small>${esc(it.category)} · ${esc(it.section)}</small>
          </div>
          ${it.summary ? `<p>${esc(it.summary)}</p>` : ""}
        </a>`
      )
      .join("");
  }

  async function openSearch() {
    if (!searchModal || !searchInput) return;
    if (!backdrop.hidden) toggleMenu(false);
    returnFocus = document.activeElement;
    searchModal.hidden = false;
    searchModal.setAttribute("aria-hidden", "false");
    searchInput.focus();
    await ensureSearchIndex();
    renderSearch(searchInput.value);
  }

  function closeSearch() {
    if (!searchModal) return;
    searchModal.hidden = true;
    searchModal.setAttribute("aria-hidden", "true");
    returnFocus?.focus({preventScroll: true});
  }

  document.querySelectorAll("#searchTrigger, [data-open-search]").forEach((btn) => {
    btn.addEventListener("click", openSearch);
  });
  document.querySelectorAll("[data-close-search]").forEach((el) => el.addEventListener("click", closeSearch));
  searchInput?.addEventListener("input", () => renderSearch(searchInput.value));

  function syncSelection() {
    const items = searchResults?.querySelectorAll(".search-item") || [];
    items.forEach((el, idx) => {
      el.classList.toggle("is-selected", idx === activeIdx);
      if (idx === activeIdx) el.scrollIntoView({ block: "nearest" });
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && (!searchModal.hidden || !backdrop.hidden)) {
      const scope = searchModal.hidden ? mobileMenu : searchModal;
      const items = Array.from(scope.querySelectorAll("a, button, input, summary"))
        .filter((el) => el.getClientRects().length && getComputedStyle(el).visibility === "visible");
      const first = items[0], last = items[items.length - 1];
      if (first && (!items.includes(document.activeElement) ||
          (e.shiftKey ? document.activeElement === first : document.activeElement === last))) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
      }
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (searchModal?.hidden) openSearch();
      else closeSearch();
      return;
    }
    if (e.key === "Escape") {
      if (lightbox && !lightbox.hidden) {
        lightbox.hidden = true;
        return;
      }
      if (searchModal && !searchModal.hidden) {
        closeSearch();
        return;
      }
      if (!backdrop.hidden) toggleMenu(false);
    }
    if (!searchModal.hidden && document.activeElement === searchInput && currentMatches.length) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeIdx = (activeIdx + 1) % currentMatches.length;
        syncSelection();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
        syncSelection();
      } else if (e.key === "Enter" && currentMatches[activeIdx]) {
        e.preventDefault();
        location.href = currentMatches[activeIdx].url;
      }
    }
  });
})();
