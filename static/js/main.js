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
      window.dispatchEvent(new CustomEvent("xl-theme-change"));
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
   * 3. Vault Sidebar Tree Filter & Homepage Section Filter + Pagination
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

  const catChips = document.querySelectorAll("[data-filter-cat]");
  const feedRows = Array.from(document.querySelectorAll("#notesFeed .note-row"));
  const loadMoreBtn = document.getElementById("loadMoreBtn");
  if (catChips.length && feedRows.length) {
    let activeCat = "all";
    let visibleLimit = 20;

    function refreshFeed() {
      let matched = 0;
      feedRows.forEach((row) => {
        const ok = activeCat === "all" || row.getAttribute("data-cat") === activeCat;
        if (!ok) {
          row.hidden = true;
          return;
        }
        matched += 1;
        row.hidden = matched > visibleLimit;
      });
      if (loadMoreBtn && loadMoreBtn.parentElement) {
        const remaining = matched - visibleLimit;
        loadMoreBtn.parentElement.hidden = remaining <= 0;
        if (remaining > 0) {
          loadMoreBtn.textContent = `展开更多笔记（剩余 ${remaining} 篇）`;
        }
      }
    }

    catChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        activeCat = chip.getAttribute("data-filter-cat") || "all";
        visibleLimit = 20;
        catChips.forEach((c) => c.classList.toggle("is-active", c === chip));
        refreshFeed();
      });
    });

    loadMoreBtn?.addEventListener("click", () => {
      visibleLimit += 30;
      refreshFeed();
    });

    refreshFeed();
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
    const terms = query
      .trim()
      .toLowerCase()
      .replace(/^#/, "")
      .split(/\s+/)
      .filter(Boolean);
    const scored = searchIndex
      .map((item) => {
        if (!terms.length) return { item, score: 1 };
        let total = 0;
        const tLow = item.title.toLowerCase();
        const sLow = (item.section || "").toLowerCase();
        const cLow = (item.category || "").toLowerCase();
        const sumLow = (item.summary || "").toLowerCase();
        const txtLow = (item.text || "").toLowerCase();
        const tagStr = (item.tags || []).join(" ").toLowerCase();
        const hStr = (item.headings || []).join(" ").toLowerCase();
        for (const q of terms) {
          let s = 0;
          if (tLow.includes(q)) s += 14;
          if (sLow.includes(q)) s += 8;
          if (tagStr.includes(q)) s += 8;
          if (hStr.includes(q)) s += 6;
          if (cLow.includes(q)) s += 4;
          if (sumLow.includes(q)) s += 4;
          if (txtLow.includes(q)) s += 2;
          if (s === 0) return { item, score: 0 };
          total += s;
        }
        return { item, score: total };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 14);

    currentMatches = scored.map((x) => x.item);
    activeIdx = 0;

    if (!currentMatches.length) {
      searchResults.innerHTML = `<div class="search-empty">未找到包含 “${escapeHtml(query)}” 的笔记</div>`;
      return;
    }

    searchResults.innerHTML = currentMatches
      .map(
        (it, idx) => `
      <a class="search-item${idx === 0 ? " is-selected" : ""}" href="${escapeHtml(it.url)}" data-s-idx="${idx}">
        <div class="search-item-top">
          <strong>${escapeHtml(it.title)}</strong>
          <small>${escapeHtml(it.category)} · ${escapeHtml(it.section)}</small>
        </div>
        <p>${escapeHtml(it.summary || "")}</p>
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
   * 5. Interactive Obsidian Constellation Graph (250+ Node Zoom/Pan & 0% Idle CPU)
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
      nodes = nodes.filter((n) => neighborIds.has(n.id)).slice(0, 26);
      const kept = new Set(nodes.map((n) => n.id));
      edges = edges.filter((e) => kept.has(e.source) && kept.has(e.target));
    }

    if (!nodes.length) return;

    const ctx = canvas.getContext("2d");
    let width = 300;
    let height = 240;
    let zoom = 1;
    let panX = 0;
    let panY = 0;

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      width = Math.max(200, rect.width);
      height = Math.max(170, rect.height);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      scheduleDraw();
    }

    const hubPositions = new Map();
    const hubs = nodes.filter((n) => n.kind === "hub");
    hubs.forEach((h, idx) => {
      const a = (2 * Math.PI * idx) / Math.max(1, hubs.length) - Math.PI / 4;
      hubPositions.set(h.id, { angle: a });
    });

    const topIds = new Set(
      [...nodes]
        .filter((n) => n.kind !== "hub")
        .sort((a, b) => (b.degree || 0) - (a.degree || 0))
        .slice(0, localCenterId ? 14 : 6)
        .map((n) => n.id)
    );

    const simNodes = nodes.map((n, idx) => {
      const a = (2.39996 * idx) % (2 * Math.PI);
      const rad = n.id === localCenterId ? 0 : n.kind === "hub" ? 72 : 30 + (idx % 17) * 7.5;
      return {
        ...n,
        x: Math.cos(a) * rad,
        y: Math.sin(a) * rad,
        vx: 0,
        vy: 0,
        radius:
          n.id === localCenterId
            ? 7.5
            : n.kind === "hub"
            ? 8.5
            : Math.min(6.5, 2.7 + Math.sqrt(n.degree || 0) * 1.15),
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

    // Pre-warm 110 physics ticks synchronously so initial paint is already neatly clustered!
    const many = simNodes.length > 60;
    function stepPhysics(alpha) {
      const repStrength = localCenterId ? 1550 : many ? 480 : 1800;
      for (let i = 0; i < simNodes.length; i++) {
        const a = simNodes[i];
        const hp = !localCenterId ? hubPositions.get(a.id) : null;
        if (hp) {
          a.vx += (Math.cos(hp.angle) * 86 - a.x) * 0.032;
          a.vy += (Math.sin(hp.angle) * 72 - a.y) * 0.032;
        } else {
          a.vx += -a.x * 0.0028;
          a.vy += -a.y * 0.0028;
        }
        for (let j = i + 1; j < simNodes.length; j++) {
          const b = simNodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy + 4;
          if (many && d2 > 22000) continue;
          const rep = repStrength / d2;
          const d = Math.sqrt(d2);
          const fx = (dx / d) * rep;
          const fy = (dy / d) * rep;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      for (const e of simEdges) {
        const dx = e.target.x - e.source.x;
        const dy = e.target.y - e.source.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const rest = e.kind === "domain" ? (many ? 56 : 74) : (localCenterId ? 76 : 52);
        const k = e.kind === "domain" ? 0.022 : 0.04;
        const force = (dist - rest) * k;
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
          n.x *= 0.8;
          n.y *= 0.8;
          continue;
        }
        n.vx *= 0.78;
        n.vy *= 0.78;
        n.x += n.vx * alpha;
        n.y += n.vy * alpha;
      }
    }

    let hovered = null;
    let dragged = null;
    let panning = false;
    let lastPtr = null;
    let downPtr = null;
    let cooling = 0.35;
    let rafId = 0;

    for (let k = 0; k < 110; k++) {
      stepPhysics(0.85 * Math.pow(0.985, k));
    }

    function toScreen(wx, wy) {
      return [width / 2 + panX + wx * zoom, height / 2 + panY + wy * zoom];
    }

    function toWorld(sx, sy) {
      return [(sx - width / 2 - panX) / zoom, (sy - height / 2 - panY) / zoom];
    }

    function renderFrame() {
      rafId = 0;
      if (cooling > 0.012) {
        stepPhysics(cooling);
        cooling *= 0.94;
      }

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
        if (many && !active && e.kind === "domain" && hovered) continue;
        const [x1, y1] = toScreen(e.source.x, e.source.y);
        const [x2, y2] = toScreen(e.target.x, e.target.y);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        if (active) {
          ctx.strokeStyle = isDark ? "rgba(129, 140, 248, 0.9)" : "rgba(79, 70, 229, 0.82)";
          ctx.lineWidth = 1.65;
        } else {
          ctx.strokeStyle =
            e.kind === "domain"
              ? isDark
                ? "rgba(255,255,255,0.055)"
                : "rgba(15,23,42,0.06)"
              : isDark
              ? "rgba(129,140,248,0.25)"
              : "rgba(79,70,229,0.22)";
          ctx.lineWidth = e.kind === "domain" ? 0.8 : 1.15;
        }
        ctx.stroke();
      }

      const pendingLabels = [];
      for (const n of simNodes) {
        const [sx, sy] = toScreen(n.x, n.y);
        if (sx < -40 || sx > width + 40 || sy < -40 || sy > height + 40) continue;
        const dimmed = hovered && !connected.has(n.id);
        ctx.globalAlpha = dimmed ? 0.18 : 1;

        const r = n.radius * Math.pow(zoom, 0.35);
        if (n === hovered || n.id === localCenterId || n.kind === "hub") {
          ctx.beginPath();
          ctx.arc(sx, sy, r + 3.5, 0, Math.PI * 2);
          ctx.fillStyle = isDark ? "rgba(129, 140, 248, 0.2)" : "rgba(79, 70, 229, 0.14)";
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fillStyle = n.color || "#4f46e5";
        ctx.fill();

        const showLabel =
          n.kind === "hub" ||
          n === hovered ||
          n.id === localCenterId ||
          (hovered && connected.has(n.id) && n.kind !== "hub" && connected.size <= 16) ||
          (!hovered && topIds.has(n.id));

        if (showLabel) {
          const prio = n === hovered ? 4 : n.id === localCenterId ? 3 : n.kind === "hub" ? 2 : 1;
          pendingLabels.push({ n, sx, sy, r, prio });
        }
      }

      ctx.globalAlpha = 1;
      pendingLabels.sort((a, b) => b.prio - a.prio || (b.n.degree || 0) - (a.n.degree || 0));
      const placedBoxes = [];

      for (const item of pendingLabels) {
        const { n, sx, sy, r, prio } = item;
        const fontSize = localCenterId ? 10.5 : prio >= 2 ? 11.5 : 10.8;
        ctx.font = `${prio >= 2 ? "600" : "500"} ${fontSize}px Inter, "Noto Sans SC", sans-serif`;
        const maxChars = localCenterId ? 12 : 15;
        const short = n.label.length > maxChars ? n.label.slice(0, maxChars - 1) + "…" : n.label;
        const tw = ctx.measureText(short).width;
        const th = fontSize + 4;
        const placeLeft = sx > width * 0.6;
        const tx = placeLeft ? sx - r - 6 - tw : sx + r + 6;
        const ty = sy - th / 2;

        if (prio < 4) {
          const collides = placedBoxes.some(
            (b) => tx < b.x + b.w + 4 && tx + tw + 4 > b.x && ty < b.y + b.h + 2 && ty + th + 2 > b.y
          );
          if (collides) continue;
        }
        placedBoxes.push({ x: tx, y: ty, w: tw, h: th });

        ctx.fillStyle = isDark ? "rgba(18, 21, 28, 0.78)" : "rgba(255, 255, 255, 0.82)";
        ctx.fillRect(tx - 3, ty, tw + 6, th);
        ctx.fillStyle = isDark ? "#eceff4" : "#18181b";
        ctx.textAlign = "left";
        ctx.fillText(short, tx, sy + 3.5);
      }

      if (cooling > 0.012 || dragged) {
        scheduleDraw();
      }
    }

    function scheduleDraw() {
      if (!rafId) rafId = requestAnimationFrame(renderFrame);
    }

    function pickNode(clientX, clientY) {
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      for (let i = simNodes.length - 1; i >= 0; i--) {
        const n = simNodes[i];
        const [nx, ny] = toScreen(n.x, n.y);
        const hit = n.radius * Math.pow(zoom, 0.35) + 6;
        if ((nx - sx) * (nx - sx) + (ny - sy) * (ny - sy) <= hit * hit) return n;
      }
      return null;
    }

    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      if (dragged) {
        const [wx, wy] = toWorld(e.clientX - rect.left, e.clientY - rect.top);
        dragged.x = wx;
        dragged.y = wy;
        cooling = 0.25;
        scheduleDraw();
        return;
      }
      if (panning && lastPtr) {
        panX += e.clientX - lastPtr.x;
        panY += e.clientY - lastPtr.y;
        lastPtr = { x: e.clientX, y: e.clientY };
        scheduleDraw();
        return;
      }
      const nextHover = pickNode(e.clientX, e.clientY);
      if (nextHover !== hovered) {
        hovered = nextHover;
        canvas.style.cursor = hovered ? "pointer" : "grab";
        scheduleDraw();
      }
    });

    canvas.addEventListener("pointerdown", (e) => {
      const target = pickNode(e.clientX, e.clientY);
      downPtr = { x: e.clientX, y: e.clientY, node: target };
      lastPtr = { x: e.clientX, y: e.clientY };
      if (target) {
        dragged = target;
        cooling = 0.25;
      } else {
        panning = true;
      }
      scheduleDraw();
    });

    window.addEventListener("pointerup", (e) => {
      if (downPtr && downPtr.node) {
        const moved = Math.hypot(e.clientX - downPtr.x, e.clientY - downPtr.y);
        if (moved < 5 && downPtr.node.url && downPtr.node.id !== CURRENT_ID) {
          location.href = downPtr.node.url;
        }
      }
      dragged = null;
      panning = false;
      downPtr = null;
      lastPtr = null;
    });

    canvas.addEventListener("pointerleave", () => {
      if (!dragged && hovered) {
        hovered = null;
        scheduleDraw();
      }
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        zoom = Math.max(0.5, Math.min(2.8, zoom * factor));
        scheduleDraw();
      },
      { passive: false }
    );

    window.addEventListener("resize", resize);
    window.addEventListener("xl-theme-change", scheduleDraw);
    resize();
  }

  initGraphCanvas(document.getElementById("globalGraphCanvas"), "");
  initGraphCanvas(document.getElementById("localGraphCanvas"), CURRENT_ID);
})();
