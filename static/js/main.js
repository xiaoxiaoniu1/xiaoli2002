(function () {
  "use strict";

  const BASE = document.body.getAttribute("data-base") || "/";
  const CURRENT_ID = document.body.getAttribute("data-current-id") || "";

  /* --------------------------------------------------------------------------
   * 1. Theme Toggle + Mermaid / Syntax Highlighting / KaTeX Initialization
   * -------------------------------------------------------------------------- */
  const mermaidSources = [];
  document.querySelectorAll(".mermaid").forEach((el, idx) => {
    mermaidSources.push({ el, code: el.textContent });
    el.setAttribute("data-m-idx", String(idx));
  });

  function renderMermaid() {
    if (!window.mermaid || !mermaidSources.length) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    window.mermaid.initialize({
      startOnLoad: false,
      theme: isDark ? "dark" : "neutral",
      fontFamily: 'Inter, "Noto Sans SC", sans-serif',
    });
    mermaidSources.forEach(({ el, code }) => {
      el.removeAttribute("data-processed");
      el.textContent = code;
    });
    window.mermaid.run({ nodes: mermaidSources.map((x) => x.el) }).catch(() => {});
  }

  const themeBtn = document.getElementById("themeToggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("xl-theme", next);
      renderMermaid();
    });
  }

  window.addEventListener("load", () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
    if (window.hljs) {
      document.querySelectorAll("pre code").forEach((block) => {
        window.hljs.highlightElement(block);
      });
    }
    renderMermaid();
  });

  /* --------------------------------------------------------------------------
   * 2. Code Copy Button & Image Lightbox & Mobile Vault Drawer
   * -------------------------------------------------------------------------- */
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.innerText || "";
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = "已复制 ✓";
        setTimeout(() => {
          btn.textContent = "复制";
        }, 1600);
      } catch (_) {}
    });
  });

  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  if (lightbox && lightboxImg) {
    document.querySelectorAll(".prose img").forEach((img) => {
      img.addEventListener("click", () => {
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt;
        lightbox.hidden = false;
      });
    });
    lightbox.addEventListener("click", () => {
      lightbox.hidden = true;
    });
  }

  const mobileTreeBtn = document.getElementById("mobileTreeBtn");
  const vaultSidebar = document.getElementById("vaultSidebar");
  if (mobileTreeBtn && vaultSidebar) {
    mobileTreeBtn.addEventListener("click", () => {
      vaultSidebar.classList.toggle("is-open");
    });
  }

  /* --------------------------------------------------------------------------
   * 3. Vault Sidebar Tree Filter & Homepage Tag Filter & Scroll-Spy TOC
   * -------------------------------------------------------------------------- */
  const treeFilter = document.getElementById("treeFilter");
  if (treeFilter) {
    treeFilter.addEventListener("input", () => {
      const q = treeFilter.value.trim().toLowerCase();
      document.querySelectorAll("#vaultTree .tree-note").forEach((link) => {
        const match = !q || link.textContent.toLowerCase().includes(q);
        link.style.display = match ? "" : "none";
      });
      if (q) {
        document.querySelectorAll("#vaultTree details").forEach((d) => {
          d.open = true;
        });
      }
    });
  }

  const tagChips = document.querySelectorAll("[data-filter-tag]");
  const feedRows = document.querySelectorAll("#notesFeed .note-row");
  if (tagChips.length && feedRows.length) {
    function applyTagFilter(tag) {
      tagChips.forEach((c) => c.classList.toggle("is-active", c.getAttribute("data-filter-tag") === tag));
      feedRows.forEach((row) => {
        const rowTags = (row.getAttribute("data-tags") || "").split(",");
        row.hidden = tag !== "all" && !rowTags.includes(tag);
      });
    }
    tagChips.forEach((chip) => {
      chip.addEventListener("click", () => applyTagFilter(chip.getAttribute("data-filter-tag") || "all"));
    });
    if (location.hash.startsWith("#tag-")) {
      const targetChip = document.querySelector(location.hash);
      if (targetChip) {
        targetChip.click();
        targetChip.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }

  const tocLinks = Array.from(document.querySelectorAll("#tocNav .toc-link"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    const map = new Map();
    tocLinks.forEach((link) => {
      const id = (link.getAttribute("href") || "").slice(1);
      const sec = document.getElementById(id);
      if (sec) map.set(sec, link);
    });
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            tocLinks.forEach((l) => l.classList.remove("is-active"));
            map.get(entry.target)?.classList.add("is-active");
          }
        });
      },
      { rootMargin: "-76px 0px -68% 0px" }
    );
    map.forEach((_, sec) => observer.observe(sec));
  }

  /* --------------------------------------------------------------------------
   * 4. Cmd+K Instant Full-Text Search Command Palette
   * -------------------------------------------------------------------------- */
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

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }

  function renderSearchList(query) {
    if (!searchResults || !searchIndex) return;
    const q = query.trim().toLowerCase().replace(/^#/, "");
    const scored = searchIndex
      .map((item) => {
        if (!q) return { item, score: 1 };
        let score = 0;
        if (item.title.toLowerCase().includes(q)) score += 12;
        if ((item.tags || []).some((t) => t.toLowerCase().includes(q))) score += 9;
        if ((item.headings || []).some((h) => h.toLowerCase().includes(q))) score += 6;
        if ((item.category || "").toLowerCase().includes(q)) score += 4;
        if ((item.summary || "").toLowerCase().includes(q)) score += 4;
        if ((item.text || "").toLowerCase().includes(q)) score += 2;
        return { item, score };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 10);

    currentMatches = scored.map((x) => x.item);
    activeIdx = 0;

    if (!currentMatches.length) {
      searchResults.innerHTML = `<div class="search-empty">未找到包含 “${escapeHtml(query)}” 的公开笔记</div>`;
      return;
    }

    searchResults.innerHTML = currentMatches
      .map(
        (it, idx) => `
      <a class="search-item${idx === 0 ? " is-selected" : ""}" href="${escapeHtml(it.url)}" data-s-idx="${idx}">
        <div class="search-item-top">
          <strong>${escapeHtml(it.title)}</strong>
          <small>${escapeHtml(it.category)}</small>
        </div>
        <p>${escapeHtml(it.summary || it.section)}</p>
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
    renderSearchList(searchInput.value);
  }

  function closeSearch() {
    if (!searchModal) return;
    searchModal.hidden = true;
    searchModal.setAttribute("aria-hidden", "true");
  }

  document.getElementById("searchTrigger")?.addEventListener("click", openSearch);
  document.querySelectorAll("[data-open-search]").forEach((el) => el.addEventListener("click", openSearch));
  document.querySelectorAll("[data-close-search]").forEach((el) => el.addEventListener("click", closeSearch));

  searchInput?.addEventListener("input", () => renderSearchList(searchInput.value));

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (searchModal?.hidden) openSearch();
      else closeSearch();
      return;
    }
    if (searchModal && !searchModal.hidden) {
      if (e.key === "Escape") {
        e.preventDefault();
        closeSearch();
      } else if (e.key === "ArrowDown" && currentMatches.length) {
        e.preventDefault();
        activeIdx = (activeIdx + 1) % currentMatches.length;
        updateSelectedSearchItem();
      } else if (e.key === "ArrowUp" && currentMatches.length) {
        e.preventDefault();
        activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
        updateSelectedSearchItem();
      } else if (e.key === "Enter" && currentMatches[activeIdx]) {
        e.preventDefault();
        location.href = currentMatches[activeIdx].url;
      }
    }
  });

  function updateSelectedSearchItem() {
    const els = searchResults?.querySelectorAll(".search-item") || [];
    els.forEach((el, idx) => {
      el.classList.toggle("is-selected", idx === activeIdx);
      if (idx === activeIdx) el.scrollIntoView({ block: "nearest" });
    });
  }

  /* --------------------------------------------------------------------------
   * 5. Interactive Force-Directed Obsidian Knowledge Graph (Global & Local)
   * -------------------------------------------------------------------------- */
  async function initGraphCanvas(canvas, localCenterId) {
    if (!canvas) return;
    let raw;
    try {
      const resp = await fetch(`${BASE}graph-data.json`);
      raw = await resp.json();
    } catch (_) {
      return;
    }

    let nodes = raw.nodes || [];
    let edges = raw.edges || [];

    if (localCenterId) {
      const neighborIds = new Set([localCenterId]);
      edges.forEach((e) => {
        if (e.kind === "domain") return;
        if (e.source === localCenterId) neighborIds.add(e.target);
        if (e.target === localCenterId) neighborIds.add(e.source);
      });
      if (neighborIds.size === 1) {
        edges.forEach((e) => {
          if (e.source === localCenterId) neighborIds.add(e.target);
          if (e.target === localCenterId) neighborIds.add(e.source);
        });
      }
      nodes = nodes.filter((n) => neighborIds.has(n.id));
      edges = edges.filter((e) => neighborIds.has(e.source) && neighborIds.has(e.target));
    }

    if (!nodes.length) return;

    const ctx = canvas.getContext("2d");
    let width = 300;
    let height = 240;

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      width = Math.max(200, rect.width);
      height = Math.max(170, rect.height);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    const simNodes = nodes.map((n, idx) => {
      const angle = (2 * Math.PI * idx) / nodes.length;
      const r = n.id === localCenterId ? 0 : Math.min(width, height) * (n.kind === "hub" ? 0.2 : 0.34);
      return {
        ...n,
        x: width / 2 + Math.cos(angle) * r,
        y: height / 2 + Math.sin(angle) * r,
        vx: 0,
        vy: 0,
        radius: n.id === localCenterId ? 8 : n.kind === "hub" ? 7.5 : Math.min(7, 4.2 + (n.degree || 1) * 0.45),
      };
    });

    const nodeById = new Map(simNodes.map((n) => [n.id, n]));
    const simEdges = edges
      .map((e) => ({
        source: nodeById.get(e.source),
        target: nodeById.get(e.target),
        kind: e.kind || "wikilink",
      }))
      .filter((e) => e.source && e.target);

    let hovered = null;
    let dragged = null;
    let pointerDownPos = null;
    let cooling = 1.0;

    function stepPhysics() {
      const cx = width / 2;
      const cy = height / 2;
      for (let i = 0; i < simNodes.length; i++) {
        const a = simNodes[i];
        a.vx += (cx - a.x) * 0.0028;
        a.vy += (cy - a.y) * 0.0028;
        for (let j = i + 1; j < simNodes.length; j++) {
          const b = simNodes[j];
          let dx = a.x - b.x;
          let dy = a.y - b.y;
          let d2 = dx * dx + dy * dy + 1;
          const rep = (localCenterId ? 1350 : 2600) / d2;
          const d = Math.sqrt(d2);
          const fx = (dx / d) * rep;
          const fy = (dy / d) * rep;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      const targetLen = localCenterId ? 58 : 68;
      for (const e of simEdges) {
        const dx = e.target.x - e.source.x;
        const dy = e.target.y - e.source.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const k = e.kind === "domain" ? 0.014 : 0.032;
        const force = (dist - targetLen) * k;
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        e.source.vx += fx;
        e.source.vy += fy;
        e.target.vx -= fx;
        e.target.vy -= fy;
      }

      for (const n of simNodes) {
        if (n === dragged) continue;
        if (n.id === localCenterId) {
          n.x += (cx - n.x) * 0.15;
          n.y += (cy - n.y) * 0.15;
          continue;
        }
        n.vx *= 0.82;
        n.vy *= 0.82;
        n.x += n.vx * cooling;
        n.y += n.vy * cooling;
        const pad = 22;
        n.x = Math.max(pad, Math.min(width - pad, n.x));
        n.y = Math.max(pad, Math.min(height - pad, n.y));
      }
      cooling = Math.max(0.12, cooling * 0.992);
    }

    function draw() {
      stepPhysics();
      ctx.clearRect(0, 0, width, height);
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const connected = new Set();
      if (hovered) {
        connected.add(hovered.id);
        simEdges.forEach((e) => {
          if (e.source.id === hovered.id) connected.add(e.target.id);
          if (e.target.id === hovered.id) connected.add(e.source.id);
        });
      }

      for (const e of simEdges) {
        const active = hovered && (e.source.id === hovered.id || e.target.id === hovered.id);
        ctx.beginPath();
        ctx.moveTo(e.source.x, e.source.y);
        ctx.lineTo(e.target.x, e.target.y);
        if (active) {
          ctx.strokeStyle = isDark ? "rgba(129, 140, 248, 0.85)" : "rgba(79, 70, 229, 0.75)";
          ctx.lineWidth = 1.7;
        } else {
          ctx.strokeStyle =
            e.kind === "domain"
              ? isDark
                ? "rgba(255,255,255,0.08)"
                : "rgba(15,23,42,0.08)"
              : isDark
              ? "rgba(129,140,248,0.32)"
              : "rgba(79,70,229,0.28)";
          ctx.lineWidth = e.kind === "domain" ? 1 : 1.25;
        }
        ctx.stroke();
      }

      for (const n of simNodes) {
        const dimmed = hovered && !connected.has(n.id);
        ctx.globalAlpha = dimmed ? 0.25 : 1;

        if (n === hovered || n.id === localCenterId) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.radius + 4, 0, Math.PI * 2);
          ctx.fillStyle = isDark ? "rgba(129, 140, 248, 0.24)" : "rgba(79, 70, 229, 0.18)";
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
        ctx.fillStyle = n.color || "#4f46e5";
        ctx.fill();

        const showLabel = n.kind === "hub" || n === hovered || n.id === localCenterId || simNodes.length <= 18;
        if (showLabel) {
          ctx.font = `${n.kind === "hub" || n === hovered ? "600" : "500"} ${localCenterId ? 10.5 : 11}px Inter, "Noto Sans SC", sans-serif`;
          ctx.fillStyle = isDark ? "#e2e8f0" : "#1e293b";
          const maxChars = localCenterId ? 13 : 16;
          const short = n.label.length > maxChars ? n.label.slice(0, maxChars - 1) + "…" : n.label;
          const placeLeft = n.x > width * 0.62;
          ctx.textAlign = placeLeft ? "right" : "left";
          ctx.fillText(short, placeLeft ? n.x - n.radius - 6 : n.x + n.radius + 6, n.y + 3.5);
          ctx.textAlign = "left";
        }
      }
      ctx.globalAlpha = 1;
      requestAnimationFrame(draw);
    }

    function pickNode(clientX, clientY) {
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      for (let i = simNodes.length - 1; i >= 0; i--) {
        const n = simNodes[i];
        const dx = n.x - x;
        const dy = n.y - y;
        if (dx * dx + dy * dy <= (n.radius + 7) * (n.radius + 7)) return n;
      }
      return null;
    }

    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      if (dragged) {
        dragged.x = e.clientX - rect.left;
        dragged.y = e.clientY - rect.top;
        cooling = 0.45;
        return;
      }
      hovered = pickNode(e.clientX, e.clientY);
      canvas.style.cursor = hovered ? "pointer" : "grab";
    });

    canvas.addEventListener("pointerdown", (e) => {
      const target = pickNode(e.clientX, e.clientY);
      pointerDownPos = { x: e.clientX, y: e.clientY, node: target };
      if (target) {
        dragged = target;
        cooling = 0.5;
      }
    });

    window.addEventListener("pointerup", (e) => {
      if (pointerDownPos && pointerDownPos.node) {
        const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
        if (moved < 5 && pointerDownPos.node.url && pointerDownPos.node.id !== CURRENT_ID) {
          location.href = pointerDownPos.node.url;
        }
      }
      dragged = null;
      pointerDownPos = null;
    });

    canvas.addEventListener("pointerleave", () => {
      if (!dragged) hovered = null;
    });

    requestAnimationFrame(draw);
  }

  initGraphCanvas(document.getElementById("globalGraphCanvas"), "");
  initGraphCanvas(document.getElementById("localGraphCanvas"), CURRENT_ID);
})();
