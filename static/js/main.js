/* ==========================================================================
   xiaoli2002 — Minimalist Technical Blog Client Interactions
   ========================================================================== */
(function () {
  "use strict";

  const BASE = document.body.getAttribute("data-base") || "/";

  /* 1. Theme Toggle */
  const themeBtn = document.getElementById("themeToggle");
  function applyMermaidTheme() {
    if (!window.mermaid) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    window.mermaid.initialize({
      startOnLoad: false,
      theme: isDark ? "dark" : "neutral",
      fontFamily: 'Inter, "Noto Sans SC", sans-serif',
    });
    const nodes = document.querySelectorAll(".mermaid:not([data-processed])");
    if (nodes.length) {
      window.mermaid.run({ nodes }).catch(() => {});
    }
  }

  themeBtn?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("xl-theme", next);
  });

  /* 2. Mobile Sidebar Drawer & Local Directory Filter */
  const mobileBtn = document.getElementById("mobileMenuBtn");
  const docSidebar = document.getElementById("docSidebar");
  mobileBtn?.addEventListener("click", () => {
    docSidebar?.classList.toggle("is-open");
  });

  const sidebarFilter = document.getElementById("sidebarFilter");
  const sidebarNav = document.getElementById("sidebarNav");
  sidebarFilter?.addEventListener("input", () => {
    const q = sidebarFilter.value.trim().toLowerCase();
    if (!sidebarNav) return;
    sidebarNav.querySelectorAll(".side-group").forEach((group) => {
      let visibleCount = 0;
      group.querySelectorAll(".side-link").forEach((link) => {
        const match = !q || (link.textContent || "").toLowerCase().includes(q);
        link.style.display = match ? "" : "none";
        if (match) visibleCount++;
      });
      group.style.display = visibleCount > 0 ? "" : "none";
      if (q && visibleCount > 0) group.open = true;
    });
  });

  // Scroll active sidebar link into view smoothly
  const activeSideLink = sidebarNav?.querySelector(".side-link.is-active");
  if (activeSideLink) {
    activeSideLink.scrollIntoView({ block: "nearest" });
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

  /* 4. Outline Scroll-Spy */
  const tocNav = document.getElementById("tocNav");
  if (tocNav) {
    const links = Array.from(tocNav.querySelectorAll(".toc-link"));
    const targetMap = new Map();
    links.forEach((l) => {
      const id = decodeURIComponent((l.getAttribute("href") || "").slice(1));
      const el = id ? document.getElementById(id) : null;
      if (el) targetMap.set(el, l);
    });
    if (targetMap.size) {
      const obs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              links.forEach((l) => l.classList.remove("is-active"));
              targetMap.get(entry.target)?.classList.add("is-active");
            }
          });
        },
        { rootMargin: "-72px 0px -70% 0px" }
      );
      targetMap.forEach((_, el) => obs.observe(el));
    }
  }

  /* 5. Cmd+K Search Command Palette */
  const searchModal = document.getElementById("searchModal");
  const searchInput = document.getElementById("searchInput");
  const searchResults = document.getElementById("searchResults");
  let searchIndex = null;
  let activeIdx = 0;
  let currentMatches = [];

  async function ensureSearchIndex() {
    if (searchIndex) return searchIndex;
    try {
      const resp = await fetch(`${BASE}search-index.json`);
      searchIndex = await resp.json();
    } catch (_) {
      searchIndex = [];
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
  }

  document.getElementById("searchTrigger")?.addEventListener("click", openSearch);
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
    }
    if (searchModal && !searchModal.hidden && currentMatches.length) {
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
