/**
 * Synapse Review Cockpit — Vanilla JS Client Shell & State Router
 * Implements Flow 1: Agent Branch Review & Clean Merge (Single-Keystroke A/R)
 */

(function () {
  'use strict';

  // State Store
  const state = {
    vaultPath: '',
    branches: [],
    selectedIndex: -1,
    selectedBranch: null,
    activeDiff: null,
    activeTab: 'pending',
    inspectorTab: 'graph',
    paletteOpen: false,
    rejectModalOpen: false,
    diffMode: localStorage.getItem('synapse_diff_mode') || 'split',
    lastMerge: null,
    undoTimeout: null,
    activeFileIndex: 0,
    inConflict: false,
    conflictPayload: null,
    policyModalOpen: false,
    activePolicy: null,
  };

  // DOM Cache
  const el = {
    // Tabs & Panels
    tabPending: document.getElementById('tab-pending'),
    tabLedger: document.getElementById('tab-ledger'),
    panelPending: document.getElementById('panel-pending'),
    panelLedger: document.getElementById('panel-ledger'),
    tabGraph: document.getElementById('tab-graph'),
    tabPlayground: document.getElementById('tab-playground'),
    panelGraph: document.getElementById('panel-graph'),
    panelPlayground: document.getElementById('panel-playground'),
    btnCopyContext: document.getElementById('btn-copy-context'),
    pendingCounter: document.getElementById('pending-counter'),
    pendingQueue: document.getElementById('pending-queue'),
    pendingEmpty: document.getElementById('pending-empty'),
    vaultPathText: document.getElementById('vault-path-text'),

    // Center Stage Banner & Actions
    activeAgentBadge: document.getElementById('active-agent-badge'),
    activeBranchName: document.getElementById('active-branch-name'),
    activeCommitSha: document.getElementById('active-commit-sha'),
    btnMerge: document.getElementById('btn-merge'),
    btnReject: document.getElementById('btn-reject'),
    btnOpenObsidian: document.getElementById('btn-open-obsidian'),

    // Provenance Card
    provenanceCard: document.getElementById('provenance-card'),
    provenanceConfidence: document.getElementById('provenance-confidence'),
    provenanceReasoningText: document.getElementById('provenance-reasoning-text'),

    // Diff Viewport
    diffStage: document.getElementById('diff-stage'),
    diffContainer: document.getElementById('diff-container'),
    diffFilename: document.getElementById('diff-filename'),
    diffStats: document.getElementById('diff-stats'),
    btnModeSplit: document.getElementById('btn-mode-split'),
    btnModeUnified: document.getElementById('btn-mode-unified'),
    frontmatterContainer: document.getElementById('frontmatter-container'),
    diffLines: document.getElementById('diff-lines'),

    // Conflict Viewport
    conflictStage: document.getElementById('conflict-stage'),

    // Right Rail Note Inspector
    metaNoteId: document.getElementById('meta-note-id'),
    metaNoteStatus: document.getElementById('meta-note-status'),
    metaSourceAgent: document.getElementById('meta-source-agent'),
    metaConfidence: document.getElementById('meta-confidence'),
    metaNoteTags: document.getElementById('meta-note-tags'),
    metaNoteSummary: document.getElementById('meta-note-summary'),

    // Bottom Status Tray
    trayHeadSha: document.getElementById('tray-head-sha'),
    trayUnmergedCount: document.getElementById('tray-unmerged-count'),

    // Command Palette Modal
    paletteOverlay: document.getElementById('command-palette-overlay'),
    paletteSearchInput: document.getElementById('palette-search-input'),
    paletteResults: document.getElementById('palette-results'),
    searchTrigger: document.getElementById('btn-search-trigger'),

    // Policy Modal
    policyOverlay: document.getElementById('policy-modal-overlay'),
    policyTitle: document.getElementById('policy-modal-title'),
    policyBadge: document.getElementById('policy-modal-badge'),
    policyContent: document.getElementById('policy-modal-content'),
    btnClosePolicy: document.getElementById('btn-close-policy'),

    // Reject Modal
    rejectOverlay: document.getElementById('reject-dialog-overlay'),
    rejectBranchName: document.getElementById('reject-branch-name'),
    btnCancelReject: document.getElementById('btn-cancel-reject'),
    btnConfirmReject: document.getElementById('btn-confirm-reject'),

    // Undo Toast
    undoToast: document.getElementById('undo-toast'),
    toastMessage: document.getElementById('toast-message'),
    btnUndoAction: document.getElementById('btn-undo-action'),

    // ARIA Live Announcers
    ariaPolite: document.getElementById('aria-announcer-polite'),
    ariaAssertive: document.getElementById('aria-announcer-assertive'),
  };

  /**
   * Screen reader announcement helper.
   */
  function announce(message, priority = 'polite') {
    const target = priority === 'assertive' ? el.ariaAssertive : el.ariaPolite;
    if (target) {
      target.textContent = '';
      setTimeout(() => {
        target.textContent = message;
      }, 50);
    }
  }

  /**
   * Tab switching: Pending Branches vs Session Ledger.
   */
  function switchTab(tab) {
    state.activeTab = tab;
    if (tab === 'pending') {
      if (el.tabPending) {
        el.tabPending.classList.add('active');
        el.tabPending.setAttribute('aria-selected', 'true');
      }
      if (el.tabLedger) {
        el.tabLedger.classList.remove('active');
        el.tabLedger.setAttribute('aria-selected', 'false');
      }
      if (el.panelPending) el.panelPending.classList.remove('hidden');
      if (el.panelLedger) el.panelLedger.classList.add('hidden');
    } else {
      if (el.tabLedger) {
        el.tabLedger.classList.add('active');
        el.tabLedger.setAttribute('aria-selected', 'true');
      }
      if (el.tabPending) {
        el.tabPending.classList.remove('active');
        el.tabPending.setAttribute('aria-selected', 'false');
      }
      if (el.panelLedger) el.panelLedger.classList.remove('hidden');
      if (el.panelPending) el.panelPending.classList.add('hidden');
      fetchLedger();
    }
  }

  /**
   * Inspector Tab switching: Topology & Inspector vs Retrieval Playground.
   */
  function switchInspectorTab(tab) {
    state.inspectorTab = tab;
    if (tab === 'graph') {
      if (el.tabGraph) {
        el.tabGraph.classList.add('active');
        el.tabGraph.setAttribute('aria-selected', 'true');
      }
      if (el.tabPlayground) {
        el.tabPlayground.classList.remove('active');
        el.tabPlayground.setAttribute('aria-selected', 'false');
      }
      if (el.panelGraph) el.panelGraph.classList.remove('hidden');
      if (el.panelPlayground) el.panelPlayground.classList.add('hidden');
    } else {
      if (el.tabPlayground) {
        el.tabPlayground.classList.add('active');
        el.tabPlayground.setAttribute('aria-selected', 'true');
      }
      if (el.tabGraph) {
        el.tabGraph.classList.remove('active');
        el.tabGraph.setAttribute('aria-selected', 'false');
      }
      if (el.panelPlayground) el.panelPlayground.classList.remove('hidden');
      if (el.panelGraph) el.panelGraph.classList.add('hidden');

      const playgroundInput = document.getElementById('playground-search-input');
      if (playgroundInput) {
        playgroundInput.focus();
      }
    }
  }

  /**
   * Set Diff View Mode: 'split' or 'unified'.
   */
  function setDiffMode(mode) {
    state.diffMode = mode;
    localStorage.setItem('synapse_diff_mode', mode);

    if (el.btnModeSplit) {
      if (mode === 'split') {
        el.btnModeSplit.classList.add('active');
        el.btnModeSplit.setAttribute('aria-pressed', 'true');
      } else {
        el.btnModeSplit.classList.remove('active');
        el.btnModeSplit.setAttribute('aria-pressed', 'false');
      }
    }

    if (el.btnModeUnified) {
      if (mode === 'unified') {
        el.btnModeUnified.classList.add('active');
        el.btnModeUnified.setAttribute('aria-pressed', 'true');
      } else {
        el.btnModeUnified.classList.remove('active');
        el.btnModeUnified.setAttribute('aria-pressed', 'false');
      }
    }

    if (state.activeDiff) {
      renderActiveDiff();
    }
  }

  /**
   * Fetch initial server status (vault path, etc.)
   */
  async function fetchServerStatus() {
    try {
      const res = await fetch('/api/status');
      if (!res.ok) return;
      const data = await res.json();
      if (data.vault_path) {
        state.vaultPath = data.vault_path;
        if (el.vaultPathText) el.vaultPathText.textContent = data.vault_path;
      }
    } catch (err) {
      console.warn('Could not fetch server status:', err);
    }
  }

  /**
   * Fetch pending agent branches from /api/pending.
   */
  async function fetchPendingBranches(targetBranchToSelect) {
    try {
      const res = await fetch('/api/pending');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const branches = await res.json();
      state.branches = Array.isArray(branches) ? branches : (branches.branches || []);

      updatePendingCounters();
      renderPendingQueue();

      if (state.branches.length === 0) {
        renderEmptyState();
      } else {
        let selectIdx = 0;
        if (targetBranchToSelect) {
          const found = state.branches.findIndex((b) => b.branch === targetBranchToSelect);
          if (found >= 0) selectIdx = found;
        } else if (state.selectedBranch) {
          const found = state.branches.findIndex((b) => b.branch === state.selectedBranch);
          if (found >= 0) selectIdx = found;
        }
        selectBranch(selectIdx);
      }
    } catch (err) {
      console.error('Error fetching pending branches:', err);
    }
  }

  /**
   * Update unmerged / pending counters in UI.
   */
  function updatePendingCounters() {
    const count = state.branches.length;
    if (el.pendingCounter) el.pendingCounter.textContent = String(count);
    if (el.trayUnmergedCount) el.trayUnmergedCount.textContent = String(count);
  }

  /**
   * Render pending queue list in Left Rail.
   */
  function renderPendingQueue() {
    if (!el.pendingQueue) return;

    if (state.branches.length === 0) {
      el.pendingQueue.innerHTML = `
        <div class="empty-state" id="pending-empty">
          <div class="empty-state-title">Vault in Sync</div>
          <div class="empty-state-desc">No unmerged agent branches currently pending review.</div>
        </div>
      `;
      return;
    }

    el.pendingQueue.innerHTML = '';
    state.branches.forEach((b, idx) => {
      const item = document.createElement('div');
      item.className = `branch-item ${idx === state.selectedIndex ? 'active' : ''}`;
      item.setAttribute('role', 'listitem');
      item.setAttribute('tabindex', '0');
      item.dataset.index = String(idx);

      const shortSha = (b.commit_sha || '').slice(0, 7);
      const agentLabel = b.agent_id || 'agent';
      const modifiedDisplay = b.files_touched && b.files_touched.length > 0
        ? b.files_touched[0]
        : (b.branch || 'unnamed');

      item.innerHTML = `
        <div class="branch-item-header">
          <span class="agent-badge">${escapeHtml(agentLabel)}</span>
          <span class="badge-tag" style="font-size: 10px;">${shortSha}</span>
        </div>
        <div class="branch-item-title" title="${escapeHtml(modifiedDisplay)}">${escapeHtml(modifiedDisplay)}</div>
        <div class="branch-item-meta">
          <span>+${b.insertions || 0} / -${b.deletions || 0}</span>
          <span>•</span>
          <span title="${escapeHtml(b.timestamp || '')}">${formatRelativeTime(b.timestamp)}</span>
        </div>
      `;

      item.addEventListener('click', () => selectBranch(idx));
      item.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectBranch(idx);
        }
      });

      el.pendingQueue.appendChild(item);
    });
  }

  /**
   * Select a branch by index, highlight item, and fetch its diff.
   */
  function selectBranch(index) {
    if (index < 0 || index >= state.branches.length) return;

    state.selectedIndex = index;
    state.selectedBranch = state.branches[index].branch;
    state.activeFileIndex = 0;

    // Reset conflict stage if previously active
    if (state.inConflict) {
      state.inConflict = false;
      state.conflictPayload = null;
      if (el.conflictStage) el.conflictStage.classList.add('hidden');
      if (el.diffStage) el.diffStage.classList.remove('hidden');
      if (el.provenanceCard) el.provenanceCard.classList.remove('hidden');
    }

    // Update active highlight in queue
    if (el.pendingQueue) {
      const items = el.pendingQueue.querySelectorAll('.branch-item');
      items.forEach((item, idx) => {
        if (idx === index) {
          item.classList.add('active');
          item.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        } else {
          item.classList.remove('active');
        }
      });
    }

    const b = state.branches[index];
    if (el.activeAgentBadge) el.activeAgentBadge.textContent = b.agent_id || 'agent';
    if (el.activeBranchName) el.activeBranchName.textContent = b.branch || 'agent/...';
    if (el.activeCommitSha) el.activeCommitSha.textContent = (b.commit_sha || 'HEAD').slice(0, 7);

    if (el.btnMerge) {
      el.btnMerge.disabled = false;
      el.btnMerge.removeAttribute('aria-disabled');
    }
    if (el.btnReject) {
      el.btnReject.disabled = false;
      el.btnReject.removeAttribute('aria-disabled');
    }

    fetchDiff(state.selectedBranch);
  }

  /**
   * Fetch diff payload from /api/diff?branch=...
   */
  async function fetchDiff(branchName) {
    try {
      if (el.diffLines) {
        el.diffLines.innerHTML = `
          <div class="empty-state" style="padding: var(--space-8);">
            <div class="empty-state-desc">Loading diff...</div>
          </div>
        `;
      }

      const res = await fetch(`/api/diff?branch=${encodeURIComponent(branchName)}`);
      if (!res.ok) {
        throw new Error(`Failed to load diff: HTTP ${res.status}`);
      }
      const data = await res.json();
      state.activeDiff = data;

      renderActiveDiff();
      updateRightRailMetadata(data);

      // Trigger topological knowledge graph visualization
      const files = data.files && data.files.length > 0
        ? data.files
        : [{ path: (data.modified_files && data.modified_files[0]) || '' }];
      const activeFile = files[state.activeFileIndex] || files[0];
      const activeNotePath = (activeFile && activeFile.path) || (data.modified_files && data.modified_files[0]);
      if (activeNotePath && window.GraphExplorer && window.GraphExplorer.loadGraphForNote) {
        window.GraphExplorer.loadGraphForNote(activeNotePath, 2);
      }
    } catch (err) {
      console.error('Error fetching diff:', err);
      if (el.diffLines) {
        el.diffLines.innerHTML = `
          <div class="empty-state" style="padding: var(--space-8);">
            <div class="empty-state-title" style="color: var(--git-removed-text);">Error Loading Diff</div>
            <div class="empty-state-desc">${escapeHtml(err.message)}</div>
          </div>
        `;
      }
    }
  }

  /**
   * Render the active diff payload using window.DiffViewer.
   */
  function renderActiveDiff() {
    if (!state.activeDiff) return;
    const diff = state.activeDiff;

    // Header filename & stats
    const files = diff.files && diff.files.length > 0
      ? diff.files
      : [{
          path: (diff.modified_files && diff.modified_files[0]) || 'Note',
          hunks: diff.hunks || [],
        }];

    const activeFile = files[state.activeFileIndex] || files[0];
    const filename = activeFile.path || (diff.modified_files && diff.modified_files[0]) || 'Note';

    if (el.diffFilename) {
      el.diffFilename.textContent = filename;
      el.diffFilename.title = filename;
    }

    // Update Obsidian link
    if (el.btnOpenObsidian) {
      const vaultParam = encodeURIComponent(state.vaultPath.split(/[\\/]/).pop() || 'vault');
      const fileParam = encodeURIComponent(filename);
      el.btnOpenObsidian.href = `obsidian://open?vault=${vaultParam}&file=${fileParam}`;
      el.btnOpenObsidian.style.display = 'inline-flex';
    }

    // Provenance reasoning
    if (window.DiffViewer && window.DiffViewer.formatReasoning) {
      const reasoningHtml = window.DiffViewer.formatReasoning(diff.reasoning);
      if (el.provenanceReasoningText) el.provenanceReasoningText.innerHTML = reasoningHtml;
    } else if (el.provenanceReasoningText) {
      el.provenanceReasoningText.textContent = diff.reasoning || 'No explicit reasoning recorded.';
    }

    // Delegate rendering to DiffViewer
    if (window.DiffViewer && window.DiffViewer.renderDiff) {
      window.DiffViewer.renderDiff(
        diff,
        state.diffMode,
        state.activeFileIndex,
        el.diffLines,
        el.frontmatterContainer
      );
    }

    // Calculate diff stats
    let additions = 0;
    let deletions = 0;
    for (const h of activeFile.hunks || []) {
      for (const line of h.lines || []) {
        if (line.op === '+') additions++;
        if (line.op === '-') deletions++;
      }
    }
    if (el.diffStats) {
      el.diffStats.textContent = `+${additions} / -${deletions}`;
    }
  }

  /**
   * Update Right Rail metadata fields from diff content.
   */
  function updateRightRailMetadata(diffData) {
    if (!diffData) return;

    const files = diffData.files || [];
    const activeFile = files[state.activeFileIndex] || files[0];
    const newLines = (activeFile && activeFile.new_lines) || diffData.new_lines || [];

    // Parse YAML metadata
    const yaml = {};
    let inBlock = false;
    for (const line of newLines) {
      const trimmed = line.trim();
      if (trimmed === '---') {
        if (!inBlock) {
          inBlock = true;
          continue;
        } else break;
      }
      if (!inBlock) continue;
      const colonIdx = trimmed.indexOf(':');
      if (colonIdx > 0 && !trimmed.startsWith('-')) {
        const k = trimmed.slice(0, colonIdx).trim();
        const v = trimmed.slice(colonIdx + 1).trim();
        yaml[k] = v;
      }
    }

    const currentBranch = state.branches[state.selectedIndex];

    if (el.metaNoteId) el.metaNoteId.textContent = yaml.id || (activeFile && activeFile.path) || '—';
    if (el.metaNoteStatus) el.metaNoteStatus.textContent = yaml.status || 'draft';
    if (el.metaSourceAgent) el.metaSourceAgent.textContent = yaml.source_agent || (currentBranch && currentBranch.agent_id) || 'agent';
    if (el.metaConfidence) {
      const conf = yaml.confidence || 'high';
      el.metaConfidence.textContent = conf;
      if (el.provenanceConfidence) el.provenanceConfidence.textContent = `Confidence: ${conf}`;
    }
    if (el.metaNoteTags) el.metaNoteTags.textContent = yaml.tags || '—';
  }

  /**
   * Render High-Contrast "Vault in Sync" empty state.
   */
  function renderEmptyState() {
    state.selectedIndex = -1;
    state.selectedBranch = null;
    state.activeDiff = null;

    if (el.activeAgentBadge) el.activeAgentBadge.textContent = 'synapse';
    if (el.activeBranchName) el.activeBranchName.textContent = 'No branch selected';
    if (el.activeCommitSha) el.activeCommitSha.textContent = 'HEAD';

    if (el.btnMerge) {
      el.btnMerge.disabled = true;
      el.btnMerge.setAttribute('aria-disabled', 'true');
    }
    if (el.btnReject) {
      el.btnReject.disabled = true;
      el.btnReject.setAttribute('aria-disabled', 'true');
    }
    if (el.btnOpenObsidian) el.btnOpenObsidian.style.display = 'none';

    if (el.diffFilename) el.diffFilename.textContent = 'No file selected';
    if (el.diffStats) el.diffStats.textContent = '+0 / -0';

    if (el.provenanceReasoningText) {
      el.provenanceReasoningText.textContent = 'All agent branches have been reviewed and merged into main.';
    }

    if (el.frontmatterContainer) {
      el.frontmatterContainer.innerHTML = '';
      el.frontmatterContainer.classList.add('hidden');
    }

    if (el.diffLines) {
      el.diffLines.innerHTML = `
        <div class="empty-state" style="padding: var(--space-12);">
          <div class="empty-state-title" style="font-size: 18px; margin-bottom: var(--space-2); color: var(--git-added-text);">
            ✓ Vault in Sync
          </div>
          <div class="empty-state-desc" style="max-width: 320px; font-size: 13px; line-height: 20px;">
            All pending agent proposals have been reviewed. Local Git worktree is synchronized with main.
          </div>
        </div>
      `;
    }

    if (el.metaNoteId) el.metaNoteId.textContent = '—';
    if (el.metaNoteStatus) el.metaNoteStatus.textContent = '—';
    if (el.metaSourceAgent) el.metaSourceAgent.textContent = '—';
    if (el.metaConfidence) el.metaConfidence.textContent = '—';
    if (el.metaNoteTags) el.metaNoteTags.textContent = '—';
    if (el.metaNoteSummary) el.metaNoteSummary.textContent = '—';

    if (window.GraphExplorer && window.GraphExplorer.loadGraphForNote) {
      window.GraphExplorer.loadGraphForNote(null);
    }
  }

  /**
   * Action: Approve & Merge ([A])
   * Fast-forward merge via POST /api/merge.
   * Updates UI in <100ms, advances to next branch, displays 5s undo snackbar.
   */
  async function executeMerge() {
    if (state.selectedIndex < 0 || !state.selectedBranch) return;

    const branchToMerge = state.selectedBranch;
    const mergeIndex = state.selectedIndex;

    if (el.btnMerge) el.btnMerge.disabled = true;

    try {
      const res = await fetch('/api/merge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch: branchToMerge }),
      });

      const data = await res.json();

      if (res.status === 200 && data.status === 'merged') {
        state.lastMerge = {
          branch: branchToMerge,
          commit: data.commit,
          prev_commit: data.prev_commit,
          timestamp: Date.now(),
        };

        // 1. Announce to screen reader
        announce(`Branch ${branchToMerge} merged to main`, 'polite');

        // 2. Show 5-second undo toast
        showUndoToast(branchToMerge, data.prev_commit);

        // 3. Update pending branches list
        state.branches.splice(mergeIndex, 1);
        updatePendingCounters();
        renderPendingQueue();

        // 4. Auto-advance to next pending branch
        if (state.branches.length === 0) {
          renderEmptyState();
        } else {
          const nextIndex = mergeIndex < state.branches.length ? mergeIndex : state.branches.length - 1;
          selectBranch(nextIndex);
        }
      } else if (res.status === 409) {
        announce(`Merge conflict detected on ${branchToMerge}`, 'assertive');
        state.inConflict = true;
        state.conflictPayload = data;

        // Transition Center Stage to 3-Way Conflict Resolver
        if (el.diffStage) el.diffStage.classList.add('hidden');
        if (el.provenanceCard) el.provenanceCard.classList.add('hidden');
        if (el.conflictStage) el.conflictStage.classList.remove('hidden');

        // Disable standard merge/reject buttons while conflict resolution is active
        if (el.btnMerge) el.btnMerge.disabled = true;
        if (el.btnReject) el.btnReject.disabled = true;

        if (window.ConflictResolver && window.ConflictResolver.initConflict) {
          window.ConflictResolver.initConflict(data, {
            container: el.conflictStage,
            vaultPath: state.vaultPath,
            onCommitSuccess: (commitResult) => {
              announce(`Branch ${branchToMerge} conflict resolved and merged to main`, 'polite');
              showUndoToast(branchToMerge, commitResult.commit);

              state.inConflict = false;
              state.conflictPayload = null;
              if (el.conflictStage) el.conflictStage.classList.add('hidden');
              if (el.diffStage) el.diffStage.classList.remove('hidden');
              if (el.provenanceCard) el.provenanceCard.classList.remove('hidden');

              // Remove resolved branch from queue
              state.branches.splice(mergeIndex, 1);
              updatePendingCounters();
              renderPendingQueue();

              if (state.branches.length === 0) {
                renderEmptyState();
              } else {
                const nextIndex = mergeIndex < state.branches.length ? mergeIndex : state.branches.length - 1;
                selectBranch(nextIndex);
              }
            },
            onAbort: () => {
              state.inConflict = false;
              state.conflictPayload = null;
              if (el.conflictStage) el.conflictStage.classList.add('hidden');
              if (el.diffStage) el.diffStage.classList.remove('hidden');
              if (el.provenanceCard) el.provenanceCard.classList.remove('hidden');
              if (el.btnMerge) el.btnMerge.disabled = false;
              if (el.btnReject) el.btnReject.disabled = false;
            },
          });
        }
      } else {
        throw new Error(data.error || `Merge failed (HTTP ${res.status})`);
      }
    } catch (err) {
      console.error('Merge error:', err);
      announce(`Merge failed: ${err.message}`, 'assertive');
      alert(`Merge error: ${err.message}`);
      if (el.btnMerge) el.btnMerge.disabled = false;
    }
  }

  /**
   * Display 5-second undo snackbar with countdown.
   */
  function showUndoToast(branchName, prevCommit) {
    if (!el.undoToast) return;

    if (state.undoTimeout) {
      clearTimeout(state.undoTimeout);
      state.undoTimeout = null;
    }

    if (el.toastMessage) {
      const shortBranch = branchName.replace(/^agent\//, '');
      el.toastMessage.textContent = `Merged ${shortBranch} to main`;
    }

    el.undoToast.classList.remove('hidden');

    state.undoTimeout = setTimeout(() => {
      hideUndoToast();
    }, 5000);
  }

  function hideUndoToast() {
    if (state.undoTimeout) {
      clearTimeout(state.undoTimeout);
      state.undoTimeout = null;
    }
    if (el.undoToast) {
      el.undoToast.classList.add('hidden');
    }
  }

  /**
   * Roll back recent merge via POST /api/undo.
   */
  async function executeUndo() {
    if (!state.lastMerge) return;

    const undoTarget = state.lastMerge;
    hideUndoToast();

    try {
      const res = await fetch('/api/undo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_commit: undoTarget.prev_commit,
          branch: undoTarget.branch,
        }),
      });

      const data = await res.json();
      if (res.ok && data.status === 'undone') {
        announce(`Merge undone. Branch ${undoTarget.branch} restored.`, 'polite');
        state.lastMerge = null;
        await fetchPendingBranches(undoTarget.branch);
      } else {
        throw new Error(data.error || 'Failed to rollback merge');
      }
    } catch (err) {
      console.error('Undo error:', err);
      announce(`Undo failed: ${err.message}`, 'assertive');
      alert(`Could not undo merge: ${err.message}`);
    }
  }

  /**
   * Action: Reject / Discard ([R])
   * Opens micro-confirmation modal.
   */
  function promptReject() {
    if (state.selectedIndex < 0 || !state.selectedBranch) return;

    state.rejectModalOpen = true;
    if (el.rejectBranchName) el.rejectBranchName.textContent = state.selectedBranch;
    if (el.rejectOverlay) el.rejectOverlay.classList.remove('hidden');
    if (el.btnConfirmReject) el.btnConfirmReject.focus();
  }

  function closeRejectModal() {
    state.rejectModalOpen = false;
    if (el.rejectOverlay) el.rejectOverlay.classList.add('hidden');
    if (el.btnReject) el.btnReject.focus();
  }

  /**
   * Confirm discard: calls POST /api/reject and removes branch cleanly.
   */
  async function confirmReject() {
    if (!state.selectedBranch) return;

    const branchToReject = state.selectedBranch;
    const rejectIndex = state.selectedIndex;

    closeRejectModal();

    try {
      const res = await fetch('/api/reject', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch: branchToReject }),
      });

      const data = await res.json();
      if (res.ok && data.status === 'rejected') {
        announce(`Branch ${branchToReject} discarded`, 'polite');

        state.branches.splice(rejectIndex, 1);
        updatePendingCounters();
        renderPendingQueue();

        if (state.branches.length === 0) {
          renderEmptyState();
        } else {
          const nextIndex = rejectIndex < state.branches.length ? rejectIndex : state.branches.length - 1;
          selectBranch(nextIndex);
        }
      } else {
        throw new Error(data.error || 'Failed to discard branch');
      }
    } catch (err) {
      console.error('Reject error:', err);
      announce(`Discard failed: ${err.message}`, 'assertive');
      alert(`Could not discard branch: ${err.message}`);
    }
  }

  /**
   * Policy Document Content & Compliance Routing
   */
  const POLICIES = {
    privacy: {
      title: 'Privacy Policy',
      badge: 'Local-First / GDPR',
      content: `
        <h2>1. Core Local-First Architecture</h2>
        <p>Synapse operates 100% on your local device (<code>localhost</code>). Maintainers run no central servers, collect zero telemetry, and possess no access to your Obsidian vaults, markdown notes, embeddings, or queries.</p>
        <h2>2. Zero Telemetry & Offline Fonts</h2>
        <p>Zero tracking cookies, zero analytics beacons, zero tracking pixels. Offline typography (<em>Instrument Sans</em>, <em>Plus Jakarta Sans</em>, <em>Geist Mono</em>) is bundled locally as <code>.woff2</code> assets inside <code>synapse/ui/fonts/</code> per Munich Regional Court (Case No. 3 O 17493/20). Zero network calls are made to Google Fonts.</p>
        <h2>3. Local Storage Paths</h2>
        <ul>
          <li><strong>Vault Notes:</strong> Local disk only at configured <code>vault_path/*.md</code></li>
          <li><strong>Vector Store:</strong> Embedded LanceDB at <code>~/.synapse/lancedb/</code></li>
          <li><strong>Graph Store:</strong> Embedded SQLite at <code>~/.synapse/graph.db</code></li>
          <li><strong>Session Ledger:</strong> Append-only log at <code>~/.synapse/ledger.jsonl</code></li>
        </ul>
        <h2>4. BYOK Cloud Boundaries</h2>
        <p>Local models (Ollama, LM Studio) keep 100% of data offline. Cloud models (Claude Code, OpenAI) receive note snippets directly from client agents under your personal Bring-Your-Own-Key credentials. Synapse does not proxy or broker keys.</p>
        <h2>5. Browser Storage</h2>
        <p>Browser <code>localStorage</code> is used solely for functional preferences (diff mode, panel layouts) under ePrivacy Art. 5(3).</p>
        <h2>6. Purge Instructions</h2>
        <p>Purge all generated vector tables, graph databases, and session ledgers at any time via the unified CLI command: <code>synapse purge</code> or by removing the <code>~/.synapse/</code> cache directory.</p>
      `,
    },
    terms: {
      title: 'Terms of Service & License',
      badge: 'Apache-2.0',
      content: `
        <h2>1. Open Source License Grant</h2>
        <p>Distributed under the Apache License, Version 2.0. Copyright &copy; 2026 WantedChip. Perpetual, worldwide, royalty-free open-source license.</p>
        <h2>2. Git Merge Review Responsibility</h2>
        <p>Synapse automates branch staging in isolated <code>.synapse/worktree</code>. The user retains sole and exclusive review authority over all git merges into the vault.</p>
        <p>Maintainers assume no liability for unvetted merges. Users are solely responsible for maintaining regular backups of their Obsidian vaults prior to executing autonomous agent workflows.</p>
        <h2>3. As-Is Warranty Disclaimer</h2>
        <p>The software is provided "AS IS", WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied, including, without limitation, any warranties of title, non-infringement, merchantability, or fitness for a particular purpose.</p>
      `,
    },
    'ai-security': {
      title: 'Third-Party AI Advisory',
      badge: 'Security / BYOK',
      content: `
        <h2>1. Protecting API Keys</h2>
        <p>Never commit API keys into Obsidian vault notes or git repositories. Store credentials in environment variables (e.g., <code>ANTHROPIC_API_KEY</code>) or client manifests (<code>claude_desktop.json</code>).</p>
        <h2>2. Cloud Model Transmission Boundaries</h2>
        <p>When using cloud agents (Claude Code, Cursor, Codex), note excerpts retrieved by MCP tools (<code>search_vault</code>, <code>get_note</code>, <code>get_graph_context</code>) are transmitted to third-party AI providers under your credentials. For 100% offline isolation, configure local Ollama models (<code>http://localhost:11434</code>).</p>
        <h2>3. Excluding Confidential Notes</h2>
        <p>Exclude folders in <code>config/synapse.yaml</code> (e.g., <code>exclude_folders: [".git", ".obsidian", "Private"]</code>) or add <code>synapse_ignore: true</code> to note YAML frontmatter to prevent indexing.</p>
      `,
    },
  };

  function openPolicyModal(policyName, updateHash = true) {
    const key = (policyName === 'ai-advisory' || policyName === 'ai-security') ? 'ai-security' : policyName;
    const policy = POLICIES[key];
    if (!policy) return;

    state.policyModalOpen = true;
    state.activePolicy = key;

    if (el.policyTitle) el.policyTitle.textContent = policy.title;
    if (el.policyBadge) el.policyBadge.textContent = policy.badge;
    if (el.policyContent) el.policyContent.innerHTML = policy.content;

    if (el.policyOverlay) {
      el.policyOverlay.classList.remove('hidden');
      el.policyOverlay.setAttribute('aria-hidden', 'false');
    }

    if (updateHash) {
      const targetHash = '#/' + key;
      if (window.location.hash !== targetHash) {
        window.location.hash = targetHash;
      }
    }

    announce(`Opened ${policy.title} modal`, 'polite');
  }

  function closePolicyModal(clearHash = true) {
    if (!state.policyModalOpen) return;
    state.policyModalOpen = false;
    state.activePolicy = null;

    if (el.policyOverlay) {
      el.policyOverlay.classList.add('hidden');
      el.policyOverlay.setAttribute('aria-hidden', 'true');
    }

    if (clearHash) {
      if (window.location.hash && (window.location.hash.startsWith('#/') || window.location.hash.startsWith('#'))) {
        history.pushState(null, '', window.location.pathname + window.location.search);
      }
    }

    announce('Closed policy modal', 'polite');
  }

  function handleHashRoute() {
    const raw = window.location.hash || '';
    const clean = raw.replace(/^#\/?/, '').toLowerCase();
    if (clean === 'privacy') {
      openPolicyModal('privacy', false);
    } else if (clean === 'terms') {
      openPolicyModal('terms', false);
    } else if (clean === 'ai-security' || clean === 'ai-advisory') {
      openPolicyModal('ai-security', false);
    } else {
      if (state.policyModalOpen) {
        closePolicyModal(false);
      }
    }
  }

  /**
   * Command Palette (Cmd+K)
   */
  function openPalette() {
    state.paletteOpen = true;
    if (el.paletteOverlay) {
      el.paletteOverlay.classList.remove('hidden');
      if (el.paletteSearchInput) {
        el.paletteSearchInput.value = '';
        el.paletteSearchInput.focus();
        renderPaletteResults('');
      }
    }
  }

  function closePalette() {
    state.paletteOpen = false;
    if (el.paletteOverlay) el.paletteOverlay.classList.add('hidden');
  }

  function renderPaletteResults(query) {
    if (!el.paletteResults) return;
    const cleanQ = (query || '').toLowerCase().trim();

    const items = [];

    // Commands
    items.push({
      title: 'Approve & Fast-Forward Merge',
      desc: 'Merge active agent branch into main (Key: A)',
      action: () => executeMerge(),
    });
    items.push({
      title: 'Reject & Discard Branch',
      desc: 'Permanently delete active agent branch (Key: R)',
      action: () => promptReject(),
    });
    items.push({
      title: 'Toggle Split / Side-by-Side Diff View',
      desc: 'Switch diff layout to side-by-side mode',
      action: () => setDiffMode('split'),
    });
    items.push({
      title: 'Toggle Unified / Inline Diff View',
      desc: 'Switch diff layout to single inline stream',
      action: () => setDiffMode('unified'),
    });
    items.push({
      title: 'Refresh Pending Branches',
      desc: 'Reload unmerged agent branch queue from local git',
      action: () => fetchPendingBranches(),
    });

    // Branches matching query
    state.branches.forEach((b, idx) => {
      items.push({
        title: `Jump to Branch: ${b.branch}`,
        desc: `Author: ${b.agent_id} • +${b.insertions} / -${b.deletions}`,
        action: () => selectBranch(idx),
      });
    });

    const filtered = cleanQ
      ? items.filter((it) => it.title.toLowerCase().includes(cleanQ) || it.desc.toLowerCase().includes(cleanQ))
      : items;

    if (filtered.length === 0) {
      el.paletteResults.innerHTML = `
        <div class="empty-state" style="padding: var(--space-4);">
          <div class="empty-state-desc">No matching commands or notes found.</div>
        </div>
      `;
      return;
    }

    el.paletteResults.innerHTML = '';
    filtered.forEach((it, idx) => {
      const row = document.createElement('div');
      row.className = `palette-item ${idx === 0 ? 'selected' : ''}`;
      row.setAttribute('role', 'option');
      row.innerHTML = `
        <div>
          <div style="font-weight: 500; color: var(--text-primary);">${escapeHtml(it.title)}</div>
          <div style="font-size: 11px; color: var(--text-muted);">${escapeHtml(it.desc)}</div>
        </div>
      `;
      row.addEventListener('click', () => {
        closePalette();
        it.action();
      });
      el.paletteResults.appendChild(row);
    });
  }

  /**
   * Fetch Session Ledger for the Ledger Tab.
   */
  async function fetchLedger() {
    if (window.LedgerTimeline && typeof window.LedgerTimeline.fetchEvents === 'function') {
      await window.LedgerTimeline.fetchEvents();
      return;
    }
    if (!el.panelLedger) return;
    try {
      const res = await fetch('/api/ledger?limit=30');
      if (!res.ok) return;
      const data = await res.json();
      const events = Array.isArray(data) ? data : (data.events || []);
      const container = document.getElementById('ledger-timeline');
      if (!container) return;

      if (events.length === 0) {
        container.innerHTML = `
          <div class="empty-state" id="ledger-empty">
            <div class="empty-state-title">Ledger Synchronized</div>
            <div class="empty-state-desc">No tool execution events recorded in session ledger.</div>
          </div>
        `;
        return;
      }

      container.innerHTML = '';
      for (const ev of events) {
        const item = document.createElement('div');
        item.className = 'ledger-item';
        item.innerHTML = `
          <div class="ledger-item-header">
            <span class="agent-badge">${escapeHtml(ev.agent_id || 'system')}</span>
            <span>${escapeHtml(formatRelativeTime(ev.timestamp))}</span>
          </div>
          <div style="color: var(--text-primary); margin: 2px 0;"><strong>${escapeHtml(ev.tool_name || 'event')}</strong></div>
          <div style="color: var(--text-muted); font-size: 11px;">${escapeHtml(ev.result_summary || 'executed')}</div>
        `;
        container.appendChild(item);
      }
    } catch (err) {
      console.warn('Could not load ledger events:', err);
    }
  }

  /**
   * Relative time formatting helper.
   */
  function formatRelativeTime(isoString) {
    if (!isoString) return '';
    try {
      const then = new Date(isoString).getTime();
      const now = Date.now();
      const diffSec = Math.floor((now - then) / 1000);
      if (diffSec < 60) return `${Math.max(1, diffSec)}s ago`;
      const diffMin = Math.floor(diffSec / 60);
      if (diffMin < 60) return `${diffMin}m ago`;
      const diffHours = Math.floor(diffMin / 60);
      if (diffHours < 24) return `${diffHours}h ago`;
      return `${Math.floor(diffHours / 24)}d ago`;
    } catch (_) {
      return '';
    }
  }

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // --- Keyboard Navigation & Event Listeners ---

  function setupEventListeners() {
    // Tab switching
    if (el.tabPending) el.tabPending.addEventListener('click', () => switchTab('pending'));
    if (el.tabLedger) el.tabLedger.addEventListener('click', () => switchTab('ledger'));

    // Inspector Tabs (Topology vs Retrieval Playground)
    if (el.tabGraph) el.tabGraph.addEventListener('click', () => switchInspectorTab('graph'));
    if (el.tabPlayground) el.tabPlayground.addEventListener('click', () => switchInspectorTab('playground'));

    // Merge and Reject buttons
    if (el.btnMerge) el.btnMerge.addEventListener('click', executeMerge);
    if (el.btnReject) el.btnReject.addEventListener('click', promptReject);
    if (el.btnUndoAction) el.btnUndoAction.addEventListener('click', executeUndo);

    // Reject Dialog controls
    if (el.btnCancelReject) el.btnCancelReject.addEventListener('click', closeRejectModal);
    if (el.btnConfirmReject) el.btnConfirmReject.addEventListener('click', confirmReject);
    if (el.rejectOverlay) {
      el.rejectOverlay.addEventListener('click', (e) => {
        if (e.target === el.rejectOverlay) closeRejectModal();
      });
    }

    // Diff mode toggle buttons
    if (el.btnModeSplit) el.btnModeSplit.addEventListener('click', () => setDiffMode('split'));
    if (el.btnModeUnified) el.btnModeUnified.addEventListener('click', () => setDiffMode('unified'));

    // Command palette search
    if (el.searchTrigger) el.searchTrigger.addEventListener('click', openPalette);
    if (el.paletteOverlay) {
      el.paletteOverlay.addEventListener('click', (e) => {
        if (e.target === el.paletteOverlay) closePalette();
      });
    }
    if (el.paletteSearchInput) {
      el.paletteSearchInput.addEventListener('input', (e) => {
        renderPaletteResults(e.target.value);
      });
    }

    // Policy modal controls & Hash Router
    if (el.btnClosePolicy) el.btnClosePolicy.addEventListener('click', () => closePolicyModal(true));
    if (el.policyOverlay) {
      el.policyOverlay.addEventListener('click', (e) => {
        if (e.target === el.policyOverlay) closePolicyModal(true);
      });
    }
    window.addEventListener('hashchange', handleHashRoute);

    // Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
      // 1. Command Palette: Cmd+K / Ctrl+K
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (state.paletteOpen) {
          closePalette();
        } else {
          openPalette();
        }
        return;
      }

      // 2. Escape: Dismiss overlays
      if (e.key === 'Escape') {
        if (state.policyModalOpen) {
          closePolicyModal(true);
          e.preventDefault();
          return;
        }
        if (state.paletteOpen) {
          closePalette();
          e.preventDefault();
          return;
        }
        if (state.rejectModalOpen) {
          closeRejectModal();
          e.preventDefault();
          return;
        }
      }

      // 3. Modal-specific keys: Enter inside Reject Modal
      if (state.rejectModalOpen) {
        if (e.key === 'Enter') {
          e.preventDefault();
          confirmReject();
          return;
        }
      }

      // 4. Modal-specific keys: Enter inside Command Palette
      if (state.paletteOpen) {
        if (e.key === 'Enter') {
          const selected = el.paletteResults.querySelector('.palette-item.selected');
          if (selected) {
            e.preventDefault();
            selected.click();
            return;
          }
        } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
          const items = Array.from(el.paletteResults.querySelectorAll('.palette-item'));
          if (items.length > 0) {
            e.preventDefault();
            const currIdx = items.findIndex((it) => it.classList.contains('selected'));
            const nextIdx = e.key === 'ArrowDown'
              ? (currIdx + 1) % items.length
              : (currIdx - 1 + items.length) % items.length;
            items.forEach((it, idx) => it.classList.toggle('selected', idx === nextIdx));
            items[nextIdx].scrollIntoView({ block: 'nearest' });
            return;
          }
        }
        return;
      }

      // Ignore single-keystroke review shortcuts when focus is inside text inputs/textareas
      const activeTag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
      if (activeTag === 'input' || activeTag === 'textarea' || document.activeElement.isContentEditable) {
        return;
      }

      // If in conflict resolution mode, guard review shortcuts and handle Esc
      if (state.inConflict) {
        if (e.key === 'Escape') {
          e.preventDefault();
          const btnAbort = document.getElementById('conflict-btn-abort');
          if (btnAbort) btnAbort.click();
        }
        return;
      }

      // Review Cockpit Single-Keystroke Shortcuts
      if (e.key === 'a' || e.key === 'A') {
        e.preventDefault();
        executeMerge();
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        promptReject();
      } else if (e.key === 'u' || e.key === 'U') {
        if (!el.undoToast.classList.contains('hidden')) {
          e.preventDefault();
          executeUndo();
        }
      } else if (e.key === 'j' || e.key === 'J' || e.key === 'ArrowDown') {
        e.preventDefault();
        if (state.branches.length > 0) {
          const nextIdx = Math.min(state.selectedIndex + 1, state.branches.length - 1);
          selectBranch(nextIdx);
        }
      } else if (e.key === 'k' || e.key === 'K' || e.key === 'ArrowUp') {
        e.preventDefault();
        if (state.branches.length > 0) {
          const prevIdx = Math.max(state.selectedIndex - 1, 0);
          selectBranch(prevIdx);
        }
      }
    });
  }

  /**
   * Handle node selection from Topological Knowledge Graph.
   */
  function handleGraphNodeSelect(node) {
    if (!node) return;
    if (el.metaNoteId) el.metaNoteId.textContent = (node.frontmatter && node.frontmatter.id) || node.id || '—';
    if (el.metaNoteStatus) el.metaNoteStatus.textContent = node.status || (node.frontmatter && node.frontmatter.status) || 'draft';
    if (el.metaSourceAgent) el.metaSourceAgent.textContent = (node.frontmatter && node.frontmatter.source_agent) || 'agent';
    if (el.metaConfidence) el.metaConfidence.textContent = (node.frontmatter && node.frontmatter.confidence) || 'high';

    const tags = (node.tags && node.tags.length) ? node.tags : (node.frontmatter && node.frontmatter.tags);
    if (el.metaNoteTags) {
      el.metaNoteTags.textContent = Array.isArray(tags) ? tags.join(', ') : (tags || '—');
    }

    if (el.metaNoteSummary) {
      const summaryText = (node.frontmatter && (node.frontmatter.summary || node.frontmatter.description)) ||
                          node.title || node.id;
      el.metaNoteSummary.textContent = summaryText;
    }
  }

  // Initialization
  async function init() {
    setupEventListeners();
    setDiffMode(state.diffMode);

    if (window.GraphExplorer && window.GraphExplorer.init) {
      window.GraphExplorer.init({
        canvas: document.getElementById('graph-canvas'),
        viewport: document.getElementById('graph-viewport'),
        emptyBadge: document.getElementById('graph-empty-badge'),
        legend: document.getElementById('graph-legend'),
        onNodeSelect: handleGraphNodeSelect,
        onNodeDoubleClick: (node) => {
          console.log('Topological graph re-centered on:', node.id);
        },
      });
    }

    if (window.LedgerTimeline && window.LedgerTimeline.init) {
      window.LedgerTimeline.init({
        container: document.getElementById('ledger-timeline'),
        filterContainer: document.getElementById('ledger-filter-bar'),
        copyBtn: el.btnCopyContext,
      });
    }

    if (window.RetrievalPlayground && window.RetrievalPlayground.init) {
      window.RetrievalPlayground.init({
        input: document.getElementById('playground-search-input'),
        clearBtn: document.getElementById('playground-clear-btn'),
        topKSelect: document.getElementById('playground-top-k'),
      });
    }

    await fetchServerStatus();
    await fetchPendingBranches();
    handleHashRoute();
    console.log('Synapse Review Cockpit client router initialized.');
  }

  // Expose test handles to window
  window.__synapse_state = state;
  window.__synapse_executeMerge = executeMerge;
  window.__synapse_promptReject = promptReject;
  window.__synapse_selectBranch = selectBranch;
  window.__synapse_setDiffMode = setDiffMode;
  window.__synapse_executeUndo = executeUndo;
  window.__synapse_switchTab = switchTab;
  window.__synapse_switchInspectorTab = switchInspectorTab;
  window.__synapse_openPolicy = openPolicyModal;
  window.__synapse_closePolicy = closePolicyModal;
  window.__synapse_handleHashRoute = handleHashRoute;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
