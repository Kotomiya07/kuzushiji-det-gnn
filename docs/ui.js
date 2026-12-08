(() => {
  'use strict';

  const rail = document.getElementById('controlRail');
  const tabs = Array.from(document.querySelectorAll('.dock-tab[data-tab-target]'));
  const panelPairs = [
    { panel: document.getElementById('dockPanelSource'), tabId: 'dockTabSource' },
    { panel: document.getElementById('dockPanelParams'), tabId: 'dockTabParams' },
  ];

  function syncTabPanelSemantics(isMobileTabs) {
    for (const { panel, tabId } of panelPairs) {
      if (!panel) continue;
      if (isMobileTabs) {
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', tabId);
      } else {
        panel.removeAttribute('role');
        panel.removeAttribute('aria-labelledby');
      }
    }
  }

  const mobileTabsQuery = window.matchMedia('(max-width: 639px) and (min-height: 541px)');
  syncTabPanelSemantics(mobileTabsQuery.matches);
  if (typeof mobileTabsQuery.addEventListener === 'function') {
    mobileTabsQuery.addEventListener('change', (e) => syncTabPanelSemantics(e.matches));
  } else if (typeof mobileTabsQuery.addListener === 'function') {
    mobileTabsQuery.addListener((e) => syncTabPanelSemantics(e.matches));
  }

  function activateTab(targetName, moveFocus = false) {
    if (!rail) return;
    rail.dataset.activeTab = targetName;
    for (const tab of tabs) {
      const active = tab.dataset.tabTarget === targetName;
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) {
        tab.focus();
      }
    }
  }

  const sourceTabs = Array.from(document.querySelectorAll('.source-tab[data-source-tab]'));
  const sourcePanes = Array.from(document.querySelectorAll('[data-source-pane]'));

  function activateSourceTab(mode, moveFocus = false) {
    if (!sourceTabs.some((tab) => tab.dataset.sourceTab === mode)) return;
    rail.dataset.sourceMode = mode;
    for (const pane of sourcePanes) {
      pane.hidden = pane.dataset.sourcePane !== mode;
    }
    for (const tab of sourceTabs) {
      const active = tab.dataset.sourceTab === mode;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) tab.focus();
    }
  }

  function bindTabKeys(group, targetKey, activate) {
    group.forEach((tab, idx) => {
      tab.addEventListener('click', () => activate(tab.dataset[targetKey]));
      tab.addEventListener('keydown', (e) => {
        let nextIdx;
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % group.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + group.length) % group.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = group.length - 1;
        else return;
        e.preventDefault();
        activate(group[nextIdx].dataset[targetKey], true);
      });
    });
  }

  bindTabKeys(tabs, 'tabTarget', activateTab);
  bindTabKeys(sourceTabs, 'sourceTab', activateSourceTab);
  window.KuzushijiUI = { activateDockTab: activateTab, activateSourceTab };

  // Custom studio range slider fill sync (compositor-only transform: scaleX)
  const threshSlider = document.getElementById('threshSlider');
  const sliderControl = document.getElementById('sliderControl');
  function syncSliderFill() {
    if (!threshSlider || !sliderControl) return;
    const min = parseFloat(threshSlider.min) || 0.1;
    const max = parseFloat(threshSlider.max) || 0.9;
    const val = parseFloat(threshSlider.value);
    const ratio = Math.max(0, Math.min(1, (val - min) / (max - min)));
    sliderControl.style.setProperty('--slider-ratio', ratio.toFixed(4));
  }
  if (threshSlider && sliderControl) {
    syncSliderFill();
    threshSlider.addEventListener('input', syncSliderFill);
    threshSlider.addEventListener('change', syncSliderFill);
  }

  // Model specification native modal dialog
  const specDialog = document.getElementById('specDialog');
  const specOpenBtn = document.getElementById('specOpenBtn');
  const specCloseBtn = document.getElementById('specCloseBtn');

  if (specDialog && specOpenBtn && specCloseBtn) {
    specOpenBtn.addEventListener('click', () => specDialog.showModal());
    specCloseBtn.addEventListener('click', () => specDialog.close());
    specDialog.addEventListener('close', () => specOpenBtn.focus());

    let pressedBackdrop = false;
    specDialog.addEventListener('pointerdown', (e) => {
      pressedBackdrop = e.target === specDialog;
    });
    specDialog.addEventListener('click', (e) => {
      if (pressedBackdrop && e.target === specDialog) {
        specDialog.close();
      }
      pressedBackdrop = false;
    });
  }
})();
