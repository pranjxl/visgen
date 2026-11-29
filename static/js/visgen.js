/* visgen front-end helpers: masonry grid, copy-to-clipboard, generate timer. */
(function () {
  "use strict";

  // ---------- Masonry: each card goes into the currently shortest column ----------
  function columnCount() {
    const w = window.innerWidth;
    return w < 640 ? 2 : w < 1024 ? 3 : w < 1536 ? 4 : 5;
  }

  function build(grid) {
    const n = columnCount();
    const cards = grid._cards || [];
    grid.innerHTML = "";
    grid.style.gridTemplateColumns = "repeat(" + n + ", minmax(0, 1fr))";
    grid._cols = [];
    grid._heights = [];
    grid._cards = [];
    for (let i = 0; i < n; i++) {
      const col = document.createElement("div");
      col.className = "flex flex-col gap-3 min-w-0";
      grid.appendChild(col);
      grid._cols.push(col);
      grid._heights.push(0);
    }
    cards.forEach(function (c) { place(grid, c); });
  }

  function place(grid, card) {
    const ratio = (parseFloat(card.dataset.h) || 1) / (parseFloat(card.dataset.w) || 1);
    const i = grid._heights.indexOf(Math.min.apply(null, grid._heights));
    grid._cols[i].appendChild(card);
    grid._heights[i] += ratio + 0.05;
    grid._cards.push(card);
  }

  function absorb(grid) {
    if (!grid._cols) build(grid);
    const inbox = document.getElementById(grid.dataset.inbox);
    if (!inbox) return;
    inbox.querySelectorAll(".card").forEach(function (c) { place(grid, c); });
    const empty = document.getElementById("grid-empty");
    if (empty) empty.hidden = grid._cards.length > 0;
  }

  function absorbAll() { document.querySelectorAll(".masonry").forEach(absorb); }

  let resizeTimer;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      document.querySelectorAll(".masonry").forEach(function (g) {
        if (g._cols && g._cols.length !== columnCount()) build(g);
      });
    }, 150);
  });

  document.addEventListener("DOMContentLoaded", absorbAll);
  document.addEventListener("htmx:afterSettle", absorbAll);

  // ---------- Copy buttons: <button data-copy="#selector or literal text"> ----------
  document.addEventListener("click", function (e) {
    const btn = e.target.closest("[data-copy]");
    if (!btn) return;
    const src = btn.dataset.copy;
    const el = src.startsWith("#") ? document.querySelector(src) : null;
    const text = el ? (el.value || el.textContent).trim() : src;
    const done = function () {
      const label = btn.dataset.label || btn.textContent;
      btn.dataset.label = label;
      btn.textContent = "Copied!";
      setTimeout(function () { btn.textContent = label; }, 1500);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done);
    } else {  // http:// on a LAN address has no clipboard API
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      done();
    }
  });

  // ---------- Generate page: elapsed timer while waiting ----------
  let timer;
  document.addEventListener("htmx:beforeRequest", function (e) {
    const out = document.getElementById("gen-elapsed");
    if (!out || e.detail.elt.id !== "gen-form") return;
    const start = Date.now();
    out.textContent = "0s";
    timer = setInterval(function () {
      out.textContent = Math.round((Date.now() - start) / 1000) + "s";
    }, 1000);
  });
  document.addEventListener("htmx:afterRequest", function () { clearInterval(timer); });

  // Ctrl/Cmd + Enter submits the generate form.
  document.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && e.target.id === "gen-prompt") {
      e.preventDefault();
      htmx.trigger("#gen-form", "submit");
    }
  });

  // "Surprise me" fills the prompt box with a random dataset prompt.
  document.addEventListener("click", function (e) {
    if (!e.target.closest("#surprise")) return;
    fetch("/api/random-prompt").then(function (r) { return r.json(); }).then(function (d) {
      const box = document.getElementById("gen-prompt");
      box.value = d.prompt;
      box.focus();
    });
  });
})();
