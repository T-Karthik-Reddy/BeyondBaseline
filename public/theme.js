// Runs before the first paint so a saved theme does not flash. A separate file, because the
// security policy does not allow inline scripts.
(function () {
  try {
    var pref = localStorage.getItem('bb-theme');
    if (pref === 'light' || pref === 'dark') document.documentElement.dataset.theme = pref;
  } catch (e) {}
})();
