"use strict";
(() => {
/* theme: follows the system until toggled; not persisted */
const root = document.documentElement;
const themeButton = document.querySelector("#theme-toggle");
function isDark() {
  const forced = root.dataset.theme;
  return forced ? forced === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function syncThemeButton() {
  const dark = isDark();
  themeButton.textContent = dark ? "라이트" : "다크";
  themeButton.setAttribute("aria-label", dark ? "라이트 모드로 전환" : "다크 모드로 전환");
}
themeButton.addEventListener("click", () => { root.dataset.theme = isDark() ? "light" : "dark"; syncThemeButton(); });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncThemeButton);
syncThemeButton();
})();
