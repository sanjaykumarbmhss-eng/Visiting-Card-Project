/* Global SmartBiz helpers: TypingDots component, CSRF, toasts, loading state, and PWA prompt */

class TypingDotsElement extends HTMLElement {
  static get observedAttributes() {
    return ["message"];
  }

  connectedCallback() {
    this._render();
  }

  attributeChangedCallback() {
    this._render();
  }

  _render() {
    const msg = this.getAttribute("message") || "";
    this.setAttribute("role", "status");
    this.setAttribute("aria-live", "polite");
    this.className = "typing-dots-wrap";
    this.innerHTML =
      `<span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span>` +
      (msg ? `<span class="typing-dots-msg"></span>` : "");
    const msgEl = this.querySelector(".typing-dots-msg");
    if (msgEl) msgEl.textContent = msg;
  }
}

if (window.customElements && !window.customElements.get("typing-dots")) {
  window.customElements.define("typing-dots", TypingDotsElement);
}

window.SmartBiz = (() => {
  let inlineHideTimer = null;

  function TypingDots(message = "Loading...") {
    const el = document.createElement("typing-dots");
    if (message) el.setAttribute("message", message);
    return el;
  }

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function showLoading(message = "Processing...") {
    const overlay = document.getElementById("globalLoadingOverlay");
    const dots = document.getElementById("globalTypingDots");
    if (dots) dots.setAttribute("message", message);
    if (overlay) {
      overlay.setAttribute("aria-hidden", "false");
      overlay.classList.add("show");
    }
  }

  function hideLoading() {
    const overlay = document.getElementById("globalLoadingOverlay");
    if (overlay) {
      overlay.classList.remove("show");
      overlay.setAttribute("aria-hidden", "true");
    }
  }

  function showInlineLoading(message = "Loading...", autoHideMs = 0) {
    const bar = document.getElementById("inlineGlobalStatus");
    if (!bar) return;
    clearTimeout(inlineHideTimer);
    const msgEl = bar.querySelector(".typing-dots-msg");
    if (msgEl) msgEl.textContent = message;
    bar.classList.remove("d-none");
    requestAnimationFrame(() => bar.classList.add("show"));
    if (autoHideMs > 0) {
      inlineHideTimer = setTimeout(() => hideInlineLoading(), autoHideMs);
    }
  }

  function hideInlineLoading() {
    const bar = document.getElementById("inlineGlobalStatus");
    if (!bar) return;
    clearTimeout(inlineHideTimer);
    bar.classList.remove("show");
    setTimeout(() => {
      if (!bar.classList.contains("show")) bar.classList.add("d-none");
    }, 180);
  }

  function showToast(message, variant = "primary") {
    const container = document.getElementById("toastContainer");
    if (!container) return;

    const wrapper = document.createElement("div");
    wrapper.className = `toast align-items-center text-bg-${variant} border-0`;
    wrapper.setAttribute("role", "alert");
    wrapper.setAttribute("aria-live", "assertive");
    wrapper.setAttribute("aria-atomic", "true");
    wrapper.innerHTML = `
      <div class="d-flex">
        <div class="toast-body">${escapeHtml(message)}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
      </div>
    `;
    container.appendChild(wrapper);
    const toast = new bootstrap.Toast(wrapper, { delay: 4500 });
    wrapper.addEventListener("hidden.bs.toast", () => wrapper.remove());
    toast.show();
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  const numberFormatter = new Intl.NumberFormat("en-US");
  const activeCounterFrames = new WeakMap();

  function _renderOdometer(el, target, delay) {
    const formatted = numberFormatter.format(target);
    el.setAttribute("aria-label", formatted);

    const prevFormatted = el.dataset.odoValue || "0".repeat(formatted.length);
    const paddedPrev = prevFormatted.padStart(formatted.length, "0");

    const wrap = document.createElement("span");
    wrap.className = "sb-odo";
    wrap.setAttribute("aria-hidden", "true");

    const strips = [];
    for (let i = 0; i < formatted.length; i++) {
      const ch = formatted[i];
      if (ch >= "0" && ch <= "9") {
        const digitWin = document.createElement("span");
        digitWin.className = "sb-odo-digit";

        const strip = document.createElement("span");
        strip.className = "sb-odo-strip";
        for (let d = 0; d <= 9; d++) {
          const cell = document.createElement("span");
          cell.textContent = String(d);
          strip.appendChild(cell);
        }

        const prevCh = paddedPrev[i];
        const startDigit = prevCh >= "0" && prevCh <= "9" ? Number(prevCh) : 0;
        strip.style.transitionDelay = `${delay + i * 70}ms`;
        strip.style.transform = `translateY(-${startDigit * 1.15}em)`;

        digitWin.appendChild(strip);
        wrap.appendChild(digitWin);
        strips.push({ strip, targetDigit: Number(ch) });
      } else {
        const sep = document.createElement("span");
        sep.className = "sb-odo-sep";
        sep.textContent = ch;
        wrap.appendChild(sep);
      }
    }

    el.textContent = "";
    el.appendChild(wrap);
    el.dataset.currentValue = String(target);
    el.dataset.odoValue = formatted;

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        strips.forEach(({ strip, targetDigit }) => {
          strip.style.transform = `translateY(-${targetDigit * 1.15}em)`;
        });
      });
    });
  }

  function animateCounter(el, nextTarget, { duration = 3000, delay = 0, mode = "odometer" } = {}) {
    if (!el) return;
    const target = Number(nextTarget);
    if (!Number.isFinite(target)) return;

    const prevFrame = activeCounterFrames.get(el);
    if (prevFrame) cancelAnimationFrame(prevFrame);

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion || duration <= 0) {
      el.dataset.currentValue = String(target);
      el.dataset.odoValue = numberFormatter.format(target);
      el.textContent = numberFormatter.format(target);
      return;
    }

    const effectiveMode = el.dataset.counterMode || mode;
    if (effectiveMode === "odometer") {
      _renderOdometer(el, target, delay);
      return;
    }

    const startValue = el.dataset.currentValue !== undefined ? Number(el.dataset.currentValue) : 0;
    if (startValue === target && el.dataset.countedOnce === "1") {
      el.textContent = numberFormatter.format(target);
      return;
    }
    el.dataset.countedOnce = "1";

    let startTime = null;
    function step(timestamp) {
      if (startTime === null) startTime = timestamp + delay;
      if (timestamp < startTime) {
        const id = requestAnimationFrame(step);
        activeCounterFrames.set(el, id);
        return;
      }
      const progress = Math.min(1, (timestamp - startTime) / duration);
      // Cubic ease-out interpolation: starts smoothly, gradually slows down
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = Math.round(startValue + (target - startValue) * eased);
      el.dataset.currentValue = String(current);
      el.textContent = numberFormatter.format(current);

      if (progress < 1) {
        const id = requestAnimationFrame(step);
        activeCounterFrames.set(el, id);
      } else {
        el.dataset.currentValue = String(target);
        el.textContent = numberFormatter.format(target);
        activeCounterFrames.delete(el);
      }
    }

    const id = requestAnimationFrame(step);
    activeCounterFrames.set(el, id);
  }

  function getTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function getChartTheme() {
    const dark = getTheme() === "dark";
    return {
      textColor: dark ? "#CBD5E1" : "#475569",
      gridColor: dark ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 23, 42, 0.06)",
      tooltipBg: dark ? "#1E293B" : "#0F172A",
      borderColor: dark ? "#111827" : "#FFFFFF",
    };
  }

  return {
    TypingDots,
    animateCounter,
    getTheme,
    getChartTheme,
    getCsrfToken,
    showLoading,
    hideLoading,
    showInlineLoading,
    hideInlineLoading,
    showToast,
    escapeHtml,
  };
})();

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) {
    window.lucide.createIcons();
  }

  // Light / Dark Theme Toggle
  const themeBtn = document.getElementById("themeToggleBtn");
  const syncThemeIcons = (theme) => {
    if (!themeBtn) return;
    const moon = themeBtn.querySelector(".theme-icon-moon");
    const sun = themeBtn.querySelector(".theme-icon-sun");
    if (moon && sun) {
      moon.classList.toggle("d-none", theme === "dark");
      sun.classList.toggle("d-none", theme !== "dark");
    }
    themeBtn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
  };
  syncThemeIcons(window.SmartBiz.getTheme());

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = window.SmartBiz.getTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("smartbiz_theme", next);
      } catch (e) {}
      syncThemeIcons(next);
      window.dispatchEvent(new CustomEvent("smartbiz:themechange", { detail: { theme: next } }));
    });
  }

  // Slim collapsible desktop sidebar
  const collapseBtn = document.getElementById("sidebarCollapseBtn");
  if (localStorage.getItem("smartbiz_sidebar_collapsed") === "1") {
    document.body.classList.add("sidebar-collapsed");
    if (collapseBtn) collapseBtn.setAttribute("aria-expanded", "false");
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      const collapsed = document.body.classList.toggle("sidebar-collapsed");
      localStorage.setItem("smartbiz_sidebar_collapsed", collapsed ? "1" : "0");
      collapseBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    });
  }

  // Efficient scroll-triggered reveal animations via IntersectionObserver
  const revealNodes = document.querySelectorAll("[data-reveal]");
  if (revealNodes.length) {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion || !("IntersectionObserver" in window)) {
      revealNodes.forEach((el) => el.classList.add("is-revealed"));
    } else {
      const observer = new IntersectionObserver(
        (entries, obs) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("is-revealed");
              obs.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
      );
      revealNodes.forEach((el) => observer.observe(el));
    }
  }

  // Trigger staggered 3s count-up once when KPI counters enter viewport
  const counterNodes = document.querySelectorAll("[data-count-up]");
  if (counterNodes.length) {
    const triggerCounter = (el) => {
      if (el.dataset.countedTriggered === "1") return;
      el.dataset.countedTriggered = "1";
      const target = Number(el.dataset.target ?? el.textContent.replace(/,/g, ""));
      const delay = Number(el.dataset.countDelay || 0);
      window.SmartBiz.animateCounter(el, target, { duration: 3000, delay });
    };

    if (!("IntersectionObserver" in window)) {
      counterNodes.forEach(triggerCounter);
    } else {
      const counterObserver = new IntersectionObserver(
        (entries, obs) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              triggerCounter(entry.target);
              obs.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.1 }
      );
      counterNodes.forEach((el) => counterObserver.observe(el));
    }
  }

  // Register Service Worker
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker
      .register("/service-worker.js", { scope: "/" })
      .catch((err) => console.warn("ServiceWorker registration failed:", err));
  }

  // PWA Add-to-Home-Screen prompt
  let deferredPrompt = null;
  const installBanner = document.getElementById("pwaInstallBanner");
  const installBtn = document.getElementById("pwaInstallBtn");
  const dismissBtn = document.getElementById("pwaDismissBtn");

  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredPrompt = e;
    if (installBanner && !localStorage.getItem("smartbiz_pwa_dismissed")) {
      installBanner.classList.remove("d-none");
    }
  });

  if (installBtn) {
    installBtn.addEventListener("click", async () => {
      if (!deferredPrompt) return;
      deferredPrompt.prompt();
      await deferredPrompt.userChoice;
      deferredPrompt = null;
      if (installBanner) installBanner.classList.add("d-none");
    });
  }

  if (dismissBtn) {
    dismissBtn.addEventListener("click", () => {
      localStorage.setItem("smartbiz_pwa_dismissed", "1");
      if (installBanner) installBanner.classList.add("d-none");
    });
  }

  // Unified TypingDots loading state for forms (with duplicate-submit prevention) & async/export links
  document.querySelectorAll("form[data-loading-message]").forEach((form) => {
    form.addEventListener("submit", () => {
      if (form.dataset.submitting === "1") return;
      form.dataset.submitting = "1";
      const submitBtn = form.querySelector('button[type="submit"]');
      if (submitBtn) submitBtn.disabled = true;
      window.SmartBiz.showInlineLoading(form.dataset.loadingMessage || "Loading...");
    });
  });

  document.querySelectorAll("a[data-loading-message]").forEach((link) => {
    link.addEventListener("click", () => {
      const autoHide = Number(link.dataset.loadingAutoHide || 0);
      window.SmartBiz.showInlineLoading(link.dataset.loadingMessage || "Loading...", autoHide);
    });
  });

  // Swipe-friendly mobile offcanvas drawer gesture
  const mobileDrawerEl = document.getElementById("mobileSidebarDrawer");
  if (mobileDrawerEl && window.bootstrap) {
    let touchStartX = 0;
    let touchStartY = 0;
    document.addEventListener(
      "touchstart",
      (e) => {
        if (!e.touches.length) return;
        touchStartX = e.touches[0].clientX;
        touchStartY = e.touches[0].clientY;
      },
      { passive: true }
    );
    document.addEventListener(
      "touchend",
      (e) => {
        if (!e.changedTouches.length || window.innerWidth >= 992) return;
        const dx = e.changedTouches[0].clientX - touchStartX;
        const dy = Math.abs(e.changedTouches[0].clientY - touchStartY);
        if (dy > 50) return;
        const drawer = bootstrap.Offcanvas.getOrCreateInstance(mobileDrawerEl);
        if (touchStartX < 36 && dx > 65) drawer.show();
        else if (dx < -65 && mobileDrawerEl.classList.contains("show")) drawer.hide();
      },
      { passive: true }
    );
  }
});
