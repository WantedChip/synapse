/**
 * Synapse Review Cockpit — 3-Way In-Browser Git Conflict Triage & Hunk Resolution
 * Implements Flow 2: 3-Way Git Merge Conflict Resolution
 *
 * Responsibilities:
 * - Detect merge conflict response (HTTP 409) from POST /api/merge
 * - Render prominent amber conflict alert banner (#F59E0B) across Center Stage
 * - 3-Way side-by-side inspection:
 *     Left: Vault main content (Ours)
 *     Center: Target resolution editor buffer (Editable)
 *     Right: Agent branch proposed content (Theirs)
 * - Per-hunk resolution controls: [Keep Vault Main], [Accept Agent], and inline direct text editing
 * - Resolution state tracking and validation: disable [Commit Resolution] until all hunks handled
 * - Submission to POST /api/resolve_conflict
 * - Obsidian deep link escape hatch: obsidian://open?vault=...&file=...
 */

(function () {
  'use strict';

  function escapeHtml(str) {
    if (!str && str !== 0) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  /**
   * Parse conflict text containing <<<<<<<, =======, >>>>>>> markers into structured hunks.
   */
  function parseConflictContent(conflictText) {
    if (!conflictText) return [];
    const lines = conflictText.split(/\r?\n/);
    const hunks = [];
    let inConflict = false;
    let inTheirs = false;
    let oursBuf = [];
    let theirsBuf = [];
    let cleanBuf = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.startsWith('<<<<<<<')) {
        if (cleanBuf.length > 0) {
          hunks.push({ type: 'clean', content: cleanBuf.join('\n') + '\n' });
          cleanBuf = [];
        }
        inConflict = true;
        inTheirs = false;
        oursBuf = [];
        theirsBuf = [];
      } else if (line.startsWith('=======') && inConflict) {
        inTheirs = true;
      } else if (line.startsWith('>>>>>>>') && inConflict) {
        hunks.push({
          type: 'conflict',
          ours: oursBuf.join('\n') + (oursBuf.length > 0 ? '\n' : ''),
          theirs: theirsBuf.join('\n') + (theirsBuf.length > 0 ? '\n' : ''),
        });
        inConflict = false;
        inTheirs = false;
        oursBuf = [];
        theirsBuf = [];
      } else {
        if (inConflict) {
          if (inTheirs) {
            theirsBuf.push(line);
          } else {
            oursBuf.push(line);
          }
        } else {
          cleanBuf.push(line);
        }
      }
    }

    if (cleanBuf.length > 0) {
      const endsWithNewline = conflictText.endsWith('\n') || conflictText.endsWith('\r\n');
      hunks.push({
        type: 'clean',
        content: cleanBuf.join('\n') + (endsWithNewline ? '\n' : ''),
      });
    }

    return hunks;
  }

  /**
   * Generates Obsidian desktop deep link for escape hatch.
   */
  function getObsidianUri(vaultPath, filePath) {
    const vaultName = vaultPath ? vaultPath.split(/[\\/]/).filter(Boolean).pop() : 'vault';
    const encodedVault = encodeURIComponent(vaultName || 'vault');
    const cleanFile = (filePath || '').replace(/^[\\/]+/, '');
    const encodedFile = encodeURIComponent(cleanFile);
    return `obsidian://open?vault=${encodedVault}&file=${encodedFile}`;
  }

  /**
   * Combines clean blocks and resolved hunk buffers into a single string.
   */
  function assembleResolvedContent(fileObj) {
    if (!fileObj || !fileObj.hunks) return '';
    let result = '';
    for (const h of fileObj.hunks) {
      if (h.type === 'clean') {
        result += h.content || '';
      } else if (h.type === 'conflict') {
        result += h.currentResolution !== undefined ? h.currentResolution : '';
      }
    }
    return result;
  }

  /**
   * Check if all conflict hunks across all files in state are resolved.
   */
  function checkAllResolved(state) {
    if (!state || !state.files || state.files.length === 0) return false;
    for (const fileObj of state.files) {
      if (!fileObj.hunks || fileObj.hunks.length === 0) return false;
      for (const h of fileObj.hunks) {
        if (h.type === 'conflict') {
          if (h.status === 'unresolved' || h.status === undefined) {
            return false;
          }
        }
      }
    }
    return true;
  }

  /**
   * ConflictResolver State & Controller
   */
  let currentConflictState = null;

  function renderConflictInterface(container) {
    if (!container || !currentConflictState) return;

    const state = currentConflictState;
    const activeFile = state.files[state.activeFileIndex] || state.files[0];
    const obsidianUri = getObsidianUri(state.vaultPath, activeFile ? activeFile.file : '');

    const totalHunks = activeFile ? activeFile.hunks.filter((h) => h.type === 'conflict').length : 0;
    const resolvedHunks = activeFile
      ? activeFile.hunks.filter((h) => h.type === 'conflict' && h.status !== 'unresolved').length
      : 0;
    const isReady = checkAllResolved(state);

    let html = '';

    // 1. Prominent Amber Conflict Alert Banner
    html += `
      <div class="conflict-alert-banner" id="conflict-alert-banner">
        <div class="conflict-banner-main">
          <div class="conflict-banner-icon" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
              <line x1="12" y1="9" x2="12" y2="13"/>
              <line x1="12" y1="17" x2="12.01" y2="17"/>
            </svg>
          </div>
          <div class="conflict-banner-info">
            <div class="conflict-banner-title">
              Merge Conflict Detected: <span class="badge-tag" style="color: var(--git-staged-text); background-color: var(--bg-surface-card);">${escapeHtml(state.branch)}</span>
            </div>
            <div class="conflict-banner-desc">
              Automatic fast-forward merge failed due to overlapping edits with <code>${escapeHtml(state.baseBranch)}</code>.
              Review and resolve each conflicting hunk below, or open the note directly in Obsidian.
            </div>
          </div>
        </div>
        <div class="conflict-banner-actions">
          <a class="btn btn-ghost conflict-obsidian-link" id="conflict-btn-obsidian" href="${obsidianUri}" target="_blank" rel="noopener noreferrer" title="Open Conflicted File in Obsidian Desktop">
            <span>Resolve in Obsidian</span>
          </a>
          <button type="button" class="btn btn-ghost" id="conflict-btn-abort" title="Cancel and Return to Diff View">
            <span>Abort</span>
          </button>
          <button type="button" class="btn btn-approve" id="conflict-btn-commit" ${isReady ? '' : 'disabled'} title="Commit 3-Way Merge Resolution">
            <span>Commit Resolution</span>
          </button>
        </div>
      </div>
    `;

    // 2. Toolbar & File Header
    html += `
      <div class="conflict-toolbar">
        <div class="conflict-file-info">
          <span class="conflict-file-badge">Conflicted File:</span>
          <span class="conflict-filename">${escapeHtml(activeFile ? activeFile.file : 'Note')}</span>
          <span class="badge-tag" id="conflict-hunks-counter">${resolvedHunks} of ${totalHunks} hunks resolved</span>
        </div>
        <div class="conflict-bulk-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="btn-keep-all-main" title="Keep all vault main lines in this file">
            Keep All Vault Main
          </button>
          <button type="button" class="btn btn-ghost btn-sm" id="btn-accept-all-agent" title="Accept all agent lines in this file">
            Accept All Agent
          </button>
        </div>
      </div>
    `;

    // 3. 3-Way Panes Column Header
    html += `
      <div class="conflict-3way-header">
        <div class="col-header col-main">
          <span class="col-title">Vault Main (${escapeHtml(state.baseBranch)})</span>
          <span class="col-tag">Ours</span>
        </div>
        <div class="col-header col-resolution">
          <span class="col-title">Target Resolution Editor</span>
          <span class="col-tag">Resolution Buffer</span>
        </div>
        <div class="col-header col-agent">
          <span class="col-title">Agent Proposal</span>
          <span class="col-tag">Theirs</span>
        </div>
      </div>
    `;

    // 4. Hunks Container
    html += `<div id="conflict-hunks-list">`;
    if (activeFile && activeFile.hunks && activeFile.hunks.length > 0) {
      let conflictHunkCount = 0;
      for (let i = 0; i < activeFile.hunks.length; i++) {
        const hunk = activeFile.hunks[i];
        if (hunk.type === 'clean') {
          const lineCount = (hunk.content.match(/\n/g) || []).length || 1;
          html += `
            <div class="conflict-clean-hunk">
              <div class="clean-hunk-label">
                <span class="clean-icon">✓</span> Clean Content (${lineCount} line${lineCount === 1 ? '' : 's'})
              </div>
              <pre class="clean-hunk-code"><code>${escapeHtml(hunk.content)}</code></pre>
            </div>
          `;
        } else if (hunk.type === 'conflict') {
          conflictHunkCount++;
          const statusClass = hunk.status !== 'unresolved' ? 'status-resolved' : 'status-unresolved';
          let statusText = 'Unresolved';
          if (hunk.status === 'ours') statusText = 'Resolved (Vault Main)';
          else if (hunk.status === 'theirs') statusText = 'Resolved (Agent)';
          else if (hunk.status === 'custom') statusText = 'Resolved (Custom)';

          html += `
            <div class="conflict-hunk-block ${hunk.status !== 'unresolved' ? 'resolved' : ''}" id="conflict-hunk-${i}" data-hunk-index="${i}">
              <div class="conflict-hunk-header">
                <div class="hunk-title-wrap">
                  <span class="hunk-num">Conflict Hunk #${conflictHunkCount}</span>
                  <span class="hunk-status-badge ${statusClass}" id="hunk-badge-${i}">${statusText}</span>
                </div>
                <div class="hunk-controls">
                  <button type="button" class="btn-hunk btn-keep-main" data-hunk-index="${i}" title="Keep Vault Main lines">
                    Keep Vault Main
                  </button>
                  <button type="button" class="btn-hunk btn-accept-agent" data-hunk-index="${i}" title="Accept Agent Proposed lines">
                    Accept Agent
                  </button>
                </div>
              </div>
              <div class="conflict-3way-grid">
                <!-- Left Pane: Vault Main -->
                <div class="pane-column pane-main">
                  <div class="pane-label">Vault Main</div>
                  <pre class="pane-content"><code>${escapeHtml(hunk.ours || '')}</code></pre>
                </div>
                <!-- Center Pane: Target Resolution Buffer -->
                <div class="pane-column pane-resolution">
                  <div class="pane-label">Resolution Buffer (Directly Editable)</div>
                  <textarea class="pane-textarea" id="textarea-hunk-${i}" data-hunk-index="${i}" placeholder="Click 'Keep Vault Main', 'Accept Agent', or synthesize custom edit here...">${escapeHtml(hunk.currentResolution || '')}</textarea>
                </div>
                <!-- Right Pane: Agent Branch -->
                <div class="pane-column pane-agent">
                  <div class="pane-label">Agent Branch</div>
                  <pre class="pane-content"><code>${escapeHtml(hunk.theirs || '')}</code></pre>
                </div>
              </div>
            </div>
          `;
        }
      }
    } else {
      html += `
        <div class="empty-state" style="padding: var(--space-8);">
          <div class="empty-state-desc">No conflicting hunks detected for this file.</div>
        </div>
      `;
    }
    html += `</div>`;

    // 5. Completion Footer
    const remaining = totalHunks - resolvedHunks;
    html += `
      <div class="conflict-footer" id="conflict-footer">
        <div class="conflict-progress ${isReady ? 'all-resolved' : ''}" id="conflict-progress-text">
          ${
            isReady
              ? '✓ All conflicting hunks resolved. Ready to commit resolution.'
              : `⚠️ ${remaining} unresolved conflict hunk${remaining === 1 ? '' : 's'} remaining.`
          }
        </div>
        <div class="conflict-footer-actions">
          <button type="button" class="btn btn-approve" id="conflict-btn-commit-bottom" ${isReady ? '' : 'disabled'}>
            Commit Resolution
          </button>
        </div>
      </div>
    `;

    container.innerHTML = html;
    bindConflictEvents(container);
  }

  /**
   * Binds interaction events for per-hunk buttons, textareas, and commit actions.
   */
  function bindConflictEvents(container) {
    if (!container || !currentConflictState) return;

    // Abort button
    const btnAbort = container.querySelector('#conflict-btn-abort');
    if (btnAbort) {
      btnAbort.addEventListener('click', () => {
        if (currentConflictState && currentConflictState.callbacks.onAbort) {
          currentConflictState.callbacks.onAbort();
        }
      });
    }

    // Commit buttons (top & bottom)
    const btnCommitTop = container.querySelector('#conflict-btn-commit');
    const btnCommitBottom = container.querySelector('#conflict-btn-commit-bottom');

    const handleCommit = () => {
      commitResolution();
    };

    if (btnCommitTop) btnCommitTop.addEventListener('click', handleCommit);
    if (btnCommitBottom) btnCommitBottom.addEventListener('click', handleCommit);

    // Bulk actions
    const btnKeepAll = container.querySelector('#btn-keep-all-main');
    if (btnKeepAll) {
      btnKeepAll.addEventListener('click', () => {
        const fileObj = currentConflictState.files[currentConflictState.activeFileIndex];
        if (!fileObj || !fileObj.hunks) return;
        fileObj.hunks.forEach((h, idx) => {
          if (h.type === 'conflict') {
            resolveHunk(idx, 'ours');
          }
        });
        updateUiState(container);
      });
    }

    const btnAcceptAll = container.querySelector('#btn-accept-all-agent');
    if (btnAcceptAll) {
      btnAcceptAll.addEventListener('click', () => {
        const fileObj = currentConflictState.files[currentConflictState.activeFileIndex];
        if (!fileObj || !fileObj.hunks) return;
        fileObj.hunks.forEach((h, idx) => {
          if (h.type === 'conflict') {
            resolveHunk(idx, 'theirs');
          }
        });
        updateUiState(container);
      });
    }

    // Per-hunk buttons
    container.querySelectorAll('.btn-keep-main').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        const hunkIndex = parseInt(e.currentTarget.getAttribute('data-hunk-index'), 10);
        resolveHunk(hunkIndex, 'ours');
        updateUiState(container);
      });
    });

    container.querySelectorAll('.btn-accept-agent').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        const hunkIndex = parseInt(e.currentTarget.getAttribute('data-hunk-index'), 10);
        resolveHunk(hunkIndex, 'theirs');
        updateUiState(container);
      });
    });

    // Textarea direct input
    container.querySelectorAll('.pane-textarea').forEach((ta) => {
      ta.addEventListener('input', (e) => {
        const hunkIndex = parseInt(e.currentTarget.getAttribute('data-hunk-index'), 10);
        const val = e.currentTarget.value;
        const fileObj = currentConflictState.files[currentConflictState.activeFileIndex];
        if (!fileObj || !fileObj.hunks[hunkIndex]) return;

        const hunk = fileObj.hunks[hunkIndex];
        hunk.currentResolution = val;
        hunk.status = val.length > 0 ? 'custom' : 'unresolved';

        updateHunkDom(container, hunkIndex, hunk);
        updateProgressDom(container);
      });
    });
  }

  /**
   * Apply resolution choice to a specific hunk.
   */
  function resolveHunk(hunkIndex, choice, customValue) {
    if (!currentConflictState) return;
    const fileObj = currentConflictState.files[currentConflictState.activeFileIndex];
    if (!fileObj || !fileObj.hunks[hunkIndex]) return;

    const hunk = fileObj.hunks[hunkIndex];
    if (hunk.type !== 'conflict') return;

    if (choice === 'ours') {
      hunk.currentResolution = hunk.ours || '';
      hunk.status = 'ours';
    } else if (choice === 'theirs') {
      hunk.currentResolution = hunk.theirs || '';
      hunk.status = 'theirs';
    } else if (choice === 'custom') {
      hunk.currentResolution = customValue !== undefined ? customValue : '';
      hunk.status = 'custom';
    }
  }

  /**
   * Update DOM representation of a single hunk without re-rendering entire tree.
   */
  function updateHunkDom(container, hunkIndex, hunk) {
    const block = container.querySelector(`#conflict-hunk-${hunkIndex}`);
    const badge = container.querySelector(`#hunk-badge-${hunkIndex}`);
    const ta = container.querySelector(`#textarea-hunk-${hunkIndex}`);

    if (block) {
      if (hunk.status !== 'unresolved') block.classList.add('resolved');
      else block.classList.remove('resolved');
    }

    if (badge) {
      if (hunk.status === 'ours') {
        badge.textContent = 'Resolved (Vault Main)';
        badge.className = 'hunk-status-badge status-resolved';
      } else if (hunk.status === 'theirs') {
        badge.textContent = 'Resolved (Agent)';
        badge.className = 'hunk-status-badge status-resolved';
      } else if (hunk.status === 'custom') {
        badge.textContent = 'Resolved (Custom)';
        badge.className = 'hunk-status-badge status-resolved';
      } else {
        badge.textContent = 'Unresolved';
        badge.className = 'hunk-status-badge status-unresolved';
      }
    }

    if (ta && ta.value !== hunk.currentResolution) {
      ta.value = hunk.currentResolution || '';
    }
  }

  /**
   * Update overall progress indicators and commit button states.
   */
  function updateProgressDom(container) {
    if (!currentConflictState || !container) return;

    const state = currentConflictState;
    const activeFile = state.files[state.activeFileIndex];
    const totalHunks = activeFile ? activeFile.hunks.filter((h) => h.type === 'conflict').length : 0;
    const resolvedHunks = activeFile
      ? activeFile.hunks.filter((h) => h.type === 'conflict' && h.status !== 'unresolved').length
      : 0;
    const remaining = totalHunks - resolvedHunks;
    const isReady = checkAllResolved(state);

    const counter = container.querySelector('#conflict-hunks-counter');
    if (counter) {
      counter.textContent = `${resolvedHunks} of ${totalHunks} hunks resolved`;
    }

    const progressText = container.querySelector('#conflict-progress-text');
    if (progressText) {
      if (isReady) {
        progressText.className = 'conflict-progress all-resolved';
        progressText.textContent = '✓ All conflicting hunks resolved. Ready to commit resolution.';
      } else {
        progressText.className = 'conflict-progress';
        progressText.textContent = `⚠️ ${remaining} unresolved conflict hunk${remaining === 1 ? '' : 's'} remaining.`;
      }
    }

    const btnCommitTop = container.querySelector('#conflict-btn-commit');
    const btnCommitBottom = container.querySelector('#conflict-btn-commit-bottom');

    if (btnCommitTop) {
      btnCommitTop.disabled = !isReady;
    }
    if (btnCommitBottom) {
      btnCommitBottom.disabled = !isReady;
    }
  }

  /**
   * Synchronize DOM across all hunks and toolbar.
   */
  function updateUiState(container) {
    if (!currentConflictState || !container) return;
    const activeFile = currentConflictState.files[currentConflictState.activeFileIndex];
    if (activeFile && activeFile.hunks) {
      activeFile.hunks.forEach((h, idx) => {
        if (h.type === 'conflict') {
          updateHunkDom(container, idx, h);
        }
      });
    }
    updateProgressDom(container);
  }

  /**
   * Send resolved files to POST /api/resolve_conflict.
   */
  async function commitResolution() {
    if (!currentConflictState) return;
    const state = currentConflictState;
    if (!checkAllResolved(state)) {
      alert('Please resolve all conflicting hunks before committing.');
      return;
    }

    const resolvedFiles = {};
    for (const f of state.files) {
      resolvedFiles[f.file] = assembleResolvedContent(f);
    }

    const container = state.container;
    const btnCommitTop = container ? container.querySelector('#conflict-btn-commit') : null;
    const btnCommitBottom = container ? container.querySelector('#conflict-btn-commit-bottom') : null;

    if (btnCommitTop) {
      btnCommitTop.disabled = true;
      btnCommitTop.textContent = 'Committing...';
    }
    if (btnCommitBottom) {
      btnCommitBottom.disabled = true;
      btnCommitBottom.textContent = 'Committing...';
    }

    try {
      const res = await fetch('/api/resolve_conflict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          branch: state.branch,
          resolved_files: resolvedFiles,
        }),
      });

      const data = await res.json();
      if (res.status === 200 && data.status === 'resolved') {
        if (state.callbacks && state.callbacks.onCommitSuccess) {
          state.callbacks.onCommitSuccess(data);
        }
      } else {
        throw new Error(data.error || `Conflict resolution failed (HTTP ${res.status})`);
      }
    } catch (err) {
      console.error('Commit conflict resolution error:', err);
      alert(`Failed to commit conflict resolution: ${err.message}`);
      if (btnCommitTop) {
        btnCommitTop.disabled = false;
        btnCommitTop.textContent = 'Commit Resolution';
      }
      if (btnCommitBottom) {
        btnCommitBottom.disabled = false;
        btnCommitBottom.textContent = 'Commit Resolution';
      }
    }
  }

  /**
   * Initialize a conflict resolution session.
   *
   * @param {Object} conflictPayload - Response from POST /api/merge (status 409)
   * @param {Object} options - { container, vaultPath, onCommitSuccess, onAbort }
   */
  function initConflict(conflictPayload, options) {
    if (!conflictPayload) return;
    const opts = options || {};

    const rawConflicts = conflictPayload.conflicts || [];
    const files = [];

    for (const item of rawConflicts) {
      let hunks = [];
      if (item.hunks && item.hunks.length > 0) {
        hunks = item.hunks.map((h) => {
          if (h.type === 'clean') {
            return { type: 'clean', content: h.content || '' };
          }
          return {
            type: 'conflict',
            ours: h.ours || '',
            theirs: h.theirs || '',
            status: 'unresolved',
            currentResolution: '',
          };
        });
      } else if (item.conflict_content) {
        const parsed = parseConflictContent(item.conflict_content);
        hunks = parsed.map((h) => {
          if (h.type === 'clean') {
            return { type: 'clean', content: h.content || '' };
          }
          return {
            type: 'conflict',
            ours: h.ours || '',
            theirs: h.theirs || '',
            status: 'unresolved',
            currentResolution: '',
          };
        });
      } else {
        // Fallback: entire file treated as single conflict
        hunks = [
          {
            type: 'conflict',
            ours: item.our_content || '',
            theirs: item.their_content || '',
            status: 'unresolved',
            currentResolution: '',
          },
        ];
      }

      files.push({
        file: item.file,
        conflict_content: item.conflict_content || '',
        hunks,
        base_content: item.base_content || '',
        our_content: item.our_content || '',
        their_content: item.their_content || '',
      });
    }

    currentConflictState = {
      branch: conflictPayload.branch || '',
      baseBranch: conflictPayload.base_branch || 'main',
      vaultPath: opts.vaultPath || '',
      files,
      activeFileIndex: 0,
      container: opts.container,
      callbacks: {
        onCommitSuccess: opts.onCommitSuccess || null,
        onAbort: opts.onAbort || null,
      },
    };

    if (opts.container) {
      renderConflictInterface(opts.container);
    }

    return currentConflictState;
  }

  // Public Module API
  window.ConflictResolver = {
    parseConflictContent,
    assembleResolvedContent,
    checkAllResolved,
    getObsidianUri,
    resolveHunk,
    commitResolution,
    initConflict,
    getState: () => currentConflictState,
  };

  console.log('Synapse Conflict Resolver (conflict.js) loaded.');
})();
