document.addEventListener("DOMContentLoaded", function () {
  if (window.mermaid && document.querySelector(".mermaid")) {
    window.mermaid.initialize({ startOnLoad: true, theme: "neutral" });
  }

  document.querySelectorAll('a[href^="#"]').forEach(function (link) {
    link.addEventListener("click", function (event) {
      var target = document.querySelector(link.getAttribute("href"));
      if (!target) return;
      event.preventDefault();
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
});
