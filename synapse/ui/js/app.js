/**
 * Synapse Review Cockpit — Vanilla JS Client Shell
 */

(function () {
  'use strict';

  // State
  const state = {
    activeTab: 'pending',
    paletteOpen: false,
    rejectModalOpen: false,
  };

  // DOM Elements
  const tabPending = document.getElementById('tab-pending');
  const tabLedger = document.getElementById('tab-ledger');
  const panelPending = document.getElementById('panel-pending');
  const panelLedger = document.getElementById('panel-ledger');

  const paletteOverlay = document.getElementById('command-palette-overlay');
  const paletteInput = document.getElementById('palette-search-input');
  const searchTrigger = document.getElementById('btn-search-trigger');

  const rejectOverlay = document.getElementById('reject-dialog-overlay');
  const btnCancelReject = document.getElementById('btn-cancel-reject');

  // Tab switching
  function switchTab(tab) {
    state.activeTab = tab;
    if (tab === 'pending') {
      tabPending.classList.add('active');
      tabPending.setAttribute('aria-selected', 'true');
      tabLedger.classList.remove('active');
      tabLedger.setAttribute('aria-selected', 'false');
      panelPending.classList.remove('hidden');
      panelLedger.classList.add('hidden');
    } else {
      tabLedger.classList.add('active');
      tabLedger.setAttribute('aria-selected', 'true');
      tabPending.classList.remove('active');
      tabPending.setAttribute('aria-selected', 'false');
      panelLedger.classList.remove('hidden');
      panelPending.classList.add('hidden');
    }
  }

  if (tabPending && tabLedger) {
    tabPending.addEventListener('click', () => switchTab('pending'));
    tabLedger.addEventListener('click', () => switchTab('ledger'));
  }

  // Command palette
  function openPalette() {
    state.paletteOpen = true;
    if (paletteOverlay) {
      paletteOverlay.classList.remove('hidden');
      if (paletteInput) {
        paletteInput.focus();
        paletteInput.select();
      }
    }
  }

  function closePalette() {
    state.paletteOpen = false;
    if (paletteOverlay) {
      paletteOverlay.classList.add('hidden');
    }
  }

  if (searchTrigger) {
    searchTrigger.addEventListener('click', openPalette);
  }

  if (paletteOverlay) {
    paletteOverlay.addEventListener('click', (e) => {
      if (e.target === paletteOverlay) closePalette();
    });
  }

  // Reject modal
  function closeRejectModal() {
    state.rejectModalOpen = false;
    if (rejectOverlay) {
      rejectOverlay.classList.add('hidden');
    }
  }

  if (btnCancelReject) {
    btnCancelReject.addEventListener('click', closeRejectModal);
  }

  if (rejectOverlay) {
    rejectOverlay.addEventListener('click', (e) => {
      if (e.target === rejectOverlay) closeRejectModal();
    });
  }

  // Keyboard shortcut listener
  window.addEventListener('keydown', (e) => {
    // Cmd+K or Ctrl+K -> Command palette
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (state.paletteOpen) {
        closePalette();
      } else {
        openPalette();
      }
      return;
    }

    // Escape -> Close overlays
    if (e.key === 'Escape') {
      if (state.paletteOpen) {
        closePalette();
        e.preventDefault();
      }
      if (state.rejectModalOpen) {
        closeRejectModal();
        e.preventDefault();
      }
    }
  });

  console.log('Synapse Cockpit UI shell initialized.');
})();
