/**
 * Synapse Session Ledger Timeline & Context Brief Generator (v0.5.5)
 *
 * Implements Interaction Flow 4:
 * - Fetches append-only ledger events from GET /api/ledger.
 * - Groups events by Agent ID and Session ID into structured session cards.
 * - Provides high-contrast filter pills (All Agents, claude-code, codex, local-ollama).
 * - Implements 1-click "Copy Context Brief" button for LLM cold-start re-hydration.
 * - Strict zero external CDN dependencies, High-Contrast Swiss design system.
 */

(function () {
  'use strict';

  // Constants
  const PREDEFINED_AGENTS = ['all', 'claude-code', 'codex', 'local-ollama'];
  const MAX_TOKEN_BUDGET = 500;
  const CHARS_PER_TOKEN = 3.8;

  // State
  const state = {
    events: [],
    groupedSessions: [],
    activeFilter: 'all',
    isLoading: false,
    lastBrief: '',
    expandedSessions: new Set(),
  };

  /**
   * Escape HTML to prevent injection in user/agent content.
   */
  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  /**
   * Format relative time string from ISO timestamp.
   */
  function formatRelativeTime(isoString) {
    if (!isoString) return '';
    try {
      const then = new Date(isoString).getTime();
      if (isNaN(then)) return '';
      const now = Date.now();
      const diffSec = Math.floor((now - then) / 1000);
      if (diffSec < 0) return 'just now';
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

  /**
   * Format ISO timestamp to compact display time (HH:MM:SS).
   */
  function formatTimeOnly(isoString) {
    if (!isoString) return '';
    try {
      const dt = new Date(isoString);
      if (isNaN(dt.getTime())) return '';
      return dt.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    } catch (_) {
      return '';
    }
  }

  /**
   * Normalize note title from path or wikilink.
   */
  function normalizeNoteTitle(raw) {
    if (!raw) return '';
    let s = String(raw).trim();
    if (s.startsWith('[[') && s.endsWith(']]')) {
      s = s.slice(2, -2).trim();
    }
    if (s.includes('|')) {
      s = s.split('|')[0].trim();
    }
    if (s.toLowerCase().endsWith('.md')) {
      s = s.slice(0, -3);
    }
    // Return basename
    const parts = s.split(/[\\/]/);
    return parts[parts.length - 1] || s;
  }

  /**
   * Group flat chronological events by (agent_id, session_id).
   * Preserves reverse-chronological order of sessions (most recent activity first)
   * while sorting events within each session chronologically.
   */
  function groupEvents(events) {
    if (!Array.isArray(events) || events.length === 0) {
      return [];
    }

    const sessionMap = new Map();

    for (const ev of events) {
      const agentId = ev.agent_id || 'system';
      const sessionId = ev.session_id || 'default';
      const key = `${agentId}::${sessionId}`;

      if (!sessionMap.has(key)) {
        sessionMap.set(key, {
          key: key,
          agent_id: agentId,
          session_id: sessionId,
          events: [],
          latestTimestamp: ev.timestamp || '',
          earliestTimestamp: ev.timestamp || '',
          notesRead: new Set(),
          notesStaged: new Set(),
          toolsUsed: new Set(),
        });
      }

      const group = sessionMap.get(key);
      group.events.push(ev);

      // Track timestamps
      if (ev.timestamp) {
        if (!group.latestTimestamp || ev.timestamp > group.latestTimestamp) {
          group.latestTimestamp = ev.timestamp;
        }
        if (!group.earliestTimestamp || ev.timestamp < group.earliestTimestamp) {
          group.earliestTimestamp = ev.timestamp;
        }
      }

      // Track tools
      if (ev.tool_name) {
        group.toolsUsed.add(ev.tool_name);
      }

      // Track read notes
      const p = ev.parameters || {};
      for (const k of ['note_path', 'path', 'note', 'target_note']) {
        if (p[k] && typeof p[k] === 'string') {
          group.notesRead.add(normalizeNoteTitle(p[k]));
        }
      }

      // Track staged notes
      if (ev.tool_name === 'capture_thought' || ev.tool_name === 'propose_edit') {
        const staged = p.note_path || p.target_note || p.path;
        if (staged) group.notesStaged.add(normalizeNoteTitle(staged));
      }
    }

    // Convert map to array and sort sessions by latest activity descending
    const sessions = Array.from(sessionMap.values());
    sessions.sort((a, b) => {
      const tA = a.latestTimestamp ? new Date(a.latestTimestamp).getTime() : 0;
      const tB = b.latestTimestamp ? new Date(b.latestTimestamp).getTime() : 0;
      return tB - tA;
    });

    // Sort events within each session chronologically (oldest to newest)
    for (const s of sessions) {
      s.events.sort((a, b) => {
        const tA = a.timestamp ? new Date(a.timestamp).getTime() : 0;
        const tB = b.timestamp ? new Date(b.timestamp).getTime() : 0;
        return tA - tB;
      });
    }

    return sessions;
  }

  /**
   * Estimate token count using ~3.8 chars/token heuristic.
   */
  function estimateTokens(text) {
    if (!text || !text.trim()) return 0;
    return Math.max(1, Math.ceil(text.length / CHARS_PER_TOKEN));
  }

  /**
   * Format recent session activity into an LLM-optimized context brief prompt string.
   * Adheres strictly to MAX_TOKEN_BUDGET (500 tokens).
   */
  function generateContextBrief(events, activeBranches) {
    const rawEvents = Array.isArray(events) ? events : state.events;
    const branches = Array.isArray(activeBranches) ? activeBranches : [];

    // 1. Active Branches
    let activeBranchesStr = 'None';
    if (branches.length > 0) {
      activeBranchesStr = branches
        .slice(0, 3)
        .map((b) => {
          const name = b.branch || b;
          const filesCount = b.files_changed || (b.files_touched && b.files_touched.length) || 1;
          const countLabel = filesCount === 1 ? '1 note staged' : `${filesCount} notes staged`;
          return `\`${name}\` (${countLabel})`;
        })
        .join(', ');
      if (branches.length > 3) {
        activeBranchesStr += ` (+${branches.length - 3} more)`;
      }
    }

    // 2. Recently Read / Searched Notes
    const readNotesSeen = new Set();
    const readNotesList = [];

    // 3. Recent Staged Changes
    const stagedChangesSeen = new Set();
    const stagedChangesList = [];

    // 4. Chronological activity entries
    const activityEntries = [];

    for (const ev of rawEvents) {
      const p = ev.parameters || {};

      // Read notes
      for (const k of ['note_path', 'path', 'note', 'target_note']) {
        if (p[k] && typeof p[k] === 'string') {
          const norm = normalizeNoteTitle(p[k]);
          if (norm && !readNotesSeen.has(norm.toLowerCase())) {
            readNotesSeen.add(norm.toLowerCase());
            readNotesList.push(norm);
          }
        }
      }
      if (p.query && typeof p.query === 'string' && ev.tool_name === 'search_vault') {
        const queryTerm = `search: "${p.query.slice(0, 30)}"`;
        if (!readNotesSeen.has(queryTerm.toLowerCase())) {
          readNotesSeen.add(queryTerm.toLowerCase());
          readNotesList.push(queryTerm);
        }
      }

      // Staged changes
      if (ev.tool_name === 'capture_thought' || ev.tool_name === 'propose_edit') {
        const note = normalizeNoteTitle(p.note_path || p.target_note || p.path || 'Note');
        const desc = p.thought ? `thought on [[${note}]]` : `edit to [[${note}]]`;
        if (!stagedChangesSeen.has(desc.toLowerCase())) {
          stagedChangesSeen.add(desc.toLowerCase());
          stagedChangesList.push(desc);
        }
      } else if (ev.tool_name === 'merge_branch') {
        const branchName = p.branch || 'branch';
        const desc = `merged \`${branchName}\``;
        if (!stagedChangesSeen.has(desc.toLowerCase())) {
          stagedChangesSeen.add(desc.toLowerCase());
          stagedChangesList.push(desc);
        }
      }

      // Activity summary line
      if (activityEntries.length < 8) {
        const agent = ev.agent_id || 'system';
        const tool = ev.tool_name || 'event';
        const summary = ev.result_summary || 'executed';
        activityEntries.push(`- \`${agent}\`: \`${tool}\` — ${summary}`);
      }
    }

    const formattedReadNotes = readNotesList.slice(0, 6).map((n) => (n.startsWith('search:') ? n : `\`[[${n}]]\``));
    const readNotesStr = formattedReadNotes.length > 0 ? formattedReadNotes.join(', ') : 'None';

    const formattedStaged = stagedChangesList.slice(0, 4);
    const stagedStr = formattedStaged.length > 0 ? formattedStaged.join(', ') : 'None';

    const header = '### Synapse Context Brief';
    let brief =
      `${header}\n` +
      `- **Active Branches:** ${activeBranchesStr}\n` +
      `- **Recently Read Notes:** ${readNotesStr}\n` +
      `- **Recent Staged Changes:** ${stagedStr}`;

    if (activityEntries.length > 0) {
      brief += `\n\n**Recent Activity Timeline:**\n${activityEntries.join('\n')}`;
    }

    // Strictly enforce MAX_TOKEN_BUDGET
    while (estimateTokens(brief) > MAX_TOKEN_BUDGET && activityEntries.length > 1) {
      activityEntries.pop();
      brief =
        `${header}\n` +
        `- **Active Branches:** ${activeBranchesStr}\n` +
        `- **Recently Read Notes:** ${readNotesStr}\n` +
        `- **Recent Staged Changes:** ${stagedStr}\n\n` +
        `**Recent Activity Timeline:**\n${activityEntries.join('\n')}`;
    }

    state.lastBrief = brief;
    return brief;
  }

  /**
   * Copy string to clipboard with fallback for non-secure / restricted environments.
   */
  async function copyToClipboard(text) {
    if (!text) return false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {
        // Fall back to document.execCommand
      }
    }

    try {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.left = '-9999px';
      textarea.style.top = '0';
      textarea.setAttribute('readonly', '');
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      const success = document.execCommand('copy');
      document.body.removeChild(textarea);
      return success;
    } catch (err) {
      console.error('Clipboard copy fallback failed:', err);
      return false;
    }
  }

  /**
   * Fetch chronological events from GET /api/ledger.
   */
  async function fetchEvents(options = {}) {
    const limit = options.limit || 50;
    state.isLoading = true;

    try {
      const url = `/api/ledger?limit=${encodeURIComponent(limit)}&reverse=true`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      const events = Array.isArray(data) ? data : data.events || [];
      state.events = events;
      state.groupedSessions = groupEvents(events);
      state.isLoading = false;

      renderFilterPills();
      renderTimeline();
      return events;
    } catch (err) {
      console.error('Failed to fetch ledger events:', err);
      state.isLoading = false;
      renderError(err.message);
      return [];
    }
  }

  /**
   * Render High-Contrast filter pills into #ledger-filter-bar.
   */
  function renderFilterPills(filterContainer) {
    const container = filterContainer || document.getElementById('ledger-filter-bar');
    if (!container) return;

    // Collect all unique agents present in events
    const discoveredAgents = new Set(PREDEFINED_AGENTS);
    for (const ev of state.events) {
      if (ev.agent_id && ev.agent_id.trim()) {
        discoveredAgents.add(ev.agent_id.trim().toLowerCase());
      }
    }

    const agentsList = Array.from(discoveredAgents);

    container.innerHTML = '';
    for (const agentId of agentsList) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `filter-pill ${state.activeFilter === agentId ? 'active' : ''}`;
      btn.dataset.agent = agentId;

      const label = agentId === 'all' ? 'All Agents' : agentId;
      btn.textContent = label;
      btn.setAttribute('aria-pressed', state.activeFilter === agentId ? 'true' : 'false');

      btn.addEventListener('click', () => {
        setFilter(agentId);
      });

      container.appendChild(btn);
    }
  }

  /**
   * Set agent filter and re-render timeline.
   */
  function setFilter(agentId) {
    state.activeFilter = agentId || 'all';

    const container = document.getElementById('ledger-filter-bar');
    if (container) {
      const pills = container.querySelectorAll('.filter-pill');
      pills.forEach((p) => {
        const matches = p.dataset.agent === state.activeFilter;
        p.classList.toggle('active', matches);
        p.setAttribute('aria-pressed', matches ? 'true' : 'false');
      });
    }

    renderTimeline();
  }

  /**
   * Render high-contrast chronological timeline grouped cleanly by session.
   */
  function renderTimeline(timelineContainer) {
    const container = timelineContainer || document.getElementById('ledger-timeline');
    if (!container) return;

    if (state.isLoading) {
      container.innerHTML = `
        <div class="empty-state" style="padding: var(--space-4);">
          <div class="empty-state-desc">Loading audit timeline...</div>
        </div>
      `;
      return;
    }

    // Filter sessions by active agent filter
    const activeSessions = state.groupedSessions.filter((s) => {
      if (state.activeFilter === 'all') return true;
      return s.agent_id.toLowerCase() === state.activeFilter.toLowerCase();
    });

    if (activeSessions.length === 0) {
      const filterMsg = state.activeFilter === 'all'
        ? 'No tool execution events recorded in session ledger.'
        : `No activity found for agent "${escapeHtml(state.activeFilter)}".`;

      container.innerHTML = `
        <div class="empty-state" id="ledger-empty">
          <div class="empty-state-title">Ledger Synchronized</div>
          <div class="empty-state-desc">${filterMsg}</div>
        </div>
      `;
      return;
    }

    container.innerHTML = '';

    for (const session of activeSessions) {
      const sessionCard = document.createElement('div');
      sessionCard.className = 'ledger-session-card';
      sessionCard.dataset.sessionKey = session.key;
      sessionCard.dataset.agentId = session.agent_id;
      sessionCard.dataset.sessionId = session.session_id;

      // Expand first 2 sessions by default, or respect user toggle
      const isExpanded = state.expandedSessions.has(session.key) ||
        (state.expandedSessions.size === 0 && container.children.length < 2);

      const relTime = formatRelativeTime(session.latestTimestamp);
      const eventCountLabel = session.events.length === 1 ? '1 event' : `${session.events.length} events`;

      sessionCard.innerHTML = `
        <div class="ledger-session-header" role="button" tabindex="0" aria-expanded="${isExpanded ? 'true' : 'false'}">
          <div class="session-identity">
            <span class="agent-badge ${escapeHtml(session.agent_id)}">${escapeHtml(session.agent_id)}</span>
            <span class="ledger-session-id" title="${escapeHtml(session.session_id)}">${escapeHtml(session.session_id)}</span>
          </div>
          <div class="session-meta">
            <span class="badge-tag">${escapeHtml(eventCountLabel)}</span>
            <span class="session-time" title="${escapeHtml(session.latestTimestamp)}">${escapeHtml(relTime)}</span>
            <span class="session-chevron ${isExpanded ? 'open' : ''}">▼</span>
          </div>
        </div>
        <div class="session-events ${isExpanded ? '' : 'hidden'}">
          ${renderSessionEventsHtml(session.events)}
        </div>
      `;

      // Header click toggles expand/collapse
      const headerEl = sessionCard.querySelector('.ledger-session-header');
      const eventsEl = sessionCard.querySelector('.session-events');
      const chevronEl = sessionCard.querySelector('.session-chevron');

      const toggleExpand = () => {
        const currentlyExpanded = !eventsEl.classList.contains('hidden');
        if (currentlyExpanded) {
          eventsEl.classList.add('hidden');
          chevronEl.classList.remove('open');
          headerEl.setAttribute('aria-expanded', 'false');
          state.expandedSessions.delete(session.key);
        } else {
          eventsEl.classList.remove('hidden');
          chevronEl.classList.add('open');
          headerEl.setAttribute('aria-expanded', 'true');
          state.expandedSessions.add(session.key);
        }
      };

      headerEl.addEventListener('click', toggleExpand);
      headerEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          toggleExpand();
        }
      });

      container.appendChild(sessionCard);
    }
  }

  /**
   * Generate HTML for events within a session.
   */
  function renderSessionEventsHtml(events) {
    if (!events || events.length === 0) return '';

    return events
      .map((ev) => {
        const toolName = ev.tool_name || 'event';
        const summary = ev.result_summary || 'executed';
        const timeStr = formatTimeOnly(ev.timestamp);
        const relStr = formatRelativeTime(ev.timestamp);
        const params = ev.parameters || {};

        // Extract key target (note, branch, or query)
        let targetDetail = '';
        if (params.note_path || params.target_note || params.path) {
          const noteTitle = normalizeNoteTitle(params.note_path || params.target_note || params.path);
          targetDetail = `<span class="event-target-tag">[[${escapeHtml(noteTitle)}]]</span>`;
        } else if (params.branch) {
          targetDetail = `<span class="event-target-tag">branch: ${escapeHtml(params.branch)}</span>`;
        } else if (params.query) {
          targetDetail = `<span class="event-target-tag">query: "${escapeHtml(params.query.slice(0, 24))}"</span>`;
        }

        return `
          <div class="ledger-event-row" data-tool="${escapeHtml(toolName)}">
            <div class="event-top">
              <span class="tool-badge ${escapeHtml(toolName)}">${escapeHtml(toolName)}</span>
              <span class="event-time" title="${escapeHtml(ev.timestamp || '')}">${escapeHtml(timeStr || relStr)}</span>
            </div>
            <div class="event-summary">${escapeHtml(summary)}</div>
            ${targetDetail ? `<div class="event-target-row">${targetDetail}</div>` : ''}
          </div>
        `;
      })
      .join('');
  }

  /**
   * Render error state into timeline.
   */
  function renderError(message) {
    const container = document.getElementById('ledger-timeline');
    if (!container) return;
    container.innerHTML = `
      <div class="empty-state" style="padding: var(--space-4);">
        <div class="empty-state-title" style="color: var(--git-removed-text);">Error Loading Ledger</div>
        <div class="empty-state-desc">${escapeHtml(message)}</div>
      </div>
    `;
  }

  /**
   * Action handler: Copy Context Brief.
   * Compiles recent session activity and writes to clipboard.
   */
  async function handleCopyContextBrief(btnElement) {
    const btn = btnElement || document.getElementById('btn-copy-context');
    const originalHtml = btn ? btn.innerHTML : '';

    // Fetch active branches if available via global app state
    let activeBranches = [];
    if (window.__synapse_state && window.__synapse_state.branches) {
      activeBranches = window.__synapse_state.branches;
    }

    const brief = generateContextBrief(state.events, activeBranches);
    const success = await copyToClipboard(brief);

    if (btn) {
      if (success) {
        btn.innerHTML = '<span>✓ Copied Brief!</span>';
        btn.classList.add('btn-copied');
      } else {
        btn.innerHTML = '<span>Error Copying</span>';
      }

      setTimeout(() => {
        btn.innerHTML = originalHtml;
        btn.classList.remove('btn-copied');
      }, 2000);
    }

    // Screen reader announcement
    const announcer = document.getElementById('aria-announcer-polite');
    if (announcer) {
      announcer.textContent = 'Context brief copied to clipboard.';
    }

    return success;
  }

  /**
   * Initialize Ledger module.
   */
  function init(options = {}) {
    const copyBtn = options.copyBtn || document.getElementById('btn-copy-context');
    if (copyBtn) {
      copyBtn.addEventListener('click', () => handleCopyContextBrief(copyBtn));
    }

    const filterContainer = options.filterContainer || document.getElementById('ledger-filter-bar');
    if (filterContainer) {
      renderFilterPills(filterContainer);
    }

    console.log('Synapse Session Ledger module initialized.');
  }

  // Public module API
  window.LedgerTimeline = {
    init,
    fetchEvents,
    groupEvents,
    generateContextBrief,
    copyContextBrief: handleCopyContextBrief,
    setFilter,
    renderTimeline,
    renderFilterPills,
    state,
    PREDEFINED_AGENTS,
  };
})();
