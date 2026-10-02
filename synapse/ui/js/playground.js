/**
 * Synapse Retrieval Playground & Score Breakdown Explorer (v0.5.5)
 *
 * Implements Interaction Flow 5:
 * - Instant debounced query execution against POST /api/search.
 * - Comprehensive score breakdown cards:
 *   - Final fused rank and combined RRF score.
 *   - Vector similarity score breakdown.
 *   - BM25 lexical score breakdown.
 *   - Graph adjacency boost bonus.
 *   - Note status tags (draft, reviewed, superseded).
 * - Interactive synchronization with Note Inspector and Knowledge Graph.
 * - Strict zero external CDN dependencies, High-Contrast Swiss design system.
 */

(function () {
  'use strict';

  // State
  const state = {
    query: '',
    topK: 10,
    tag: null,
    results: [],
    selectedResult: null,
    isSearching: false,
    debounceMs: 250,
    debounceTimer: null,
    lastSearchTimeMs: 0,
  };

  /**
   * Escape HTML to prevent injection in query results.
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
   * Format score as 4 decimal places or dash.
   */
  function formatScore(val) {
    if (val === null || val === undefined) return '—';
    const num = Number(val);
    if (isNaN(num)) return '—';
    return num.toFixed(4);
  }

  /**
   * Execute search request against POST /api/search (with fallback to /api/query).
   */
  async function executeSearch(rawQuery, customTopK, customTag) {
    const queryStr = typeof rawQuery === 'string' ? rawQuery.trim() : state.query.trim();
    const topKVal = typeof customTopK === 'number' ? customTopK : state.topK;
    const tagVal = customTag !== undefined ? customTag : state.tag;

    state.query = queryStr;
    state.topK = topKVal;
    state.tag = tagVal;

    const resultsContainer = document.getElementById('playground-results');
    const countEl = document.getElementById('playground-results-count');
    const timingEl = document.getElementById('playground-timing');

    if (!queryStr) {
      state.results = [];
      state.selectedResult = null;
      renderInitialEmptyState(resultsContainer);
      if (countEl) countEl.textContent = '0 results';
      if (timingEl) timingEl.textContent = '';
      return [];
    }

    state.isSearching = true;
    renderLoadingState(resultsContainer);

    const startTime = performance.now();

    try {
      let res = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: queryStr,
          top_k: topKVal,
          tag: tagVal || undefined,
        }),
      });

      // Fallback to /api/query if /api/search is not available
      if (res.status === 404) {
        res = await fetch('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query: queryStr,
            top_k: topKVal,
            tag: tagVal || undefined,
          }),
        });
      }

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${res.status}`);
      }

      const data = await res.json();
      const endTime = performance.now();
      const latencyMs = Math.round(endTime - startTime);
      state.lastSearchTimeMs = latencyMs;

      const rawResults = Array.isArray(data.results) ? data.results : Array.isArray(data) ? data : [];
      state.results = rawResults;
      state.isSearching = false;

      renderResults(rawResults, latencyMs);

      // Screen reader announcement
      const announcer = document.getElementById('aria-announcer-polite');
      if (announcer) {
        announcer.textContent = `Found ${rawResults.length} search results for "${queryStr}" in ${latencyMs}ms.`;
      }

      return rawResults;
    } catch (err) {
      console.error('Playground search error:', err);
      state.isSearching = false;
      renderErrorState(resultsContainer, err.message);
      return [];
    }
  }

  /**
   * Render initial empty state.
   */
  function renderInitialEmptyState(container) {
    if (!container) return;
    container.innerHTML = `
      <div class="empty-state" id="playground-empty">
        <div class="empty-state-title">Retrieval Diagnostics</div>
        <div class="empty-state-desc">
          Enter a search query to test hybrid RRF ranking, vector similarity, BM25 scores, and graph boosts.
        </div>
      </div>
    `;
  }

  /**
   * Render loading state.
   */
  function renderLoadingState(container) {
    if (!container) return;
    container.innerHTML = `
      <div class="empty-state" style="padding: var(--space-6);">
        <div class="empty-state-desc" style="color: var(--accent-synapse);">
          Executing hybrid search across vector and lexical indices...
        </div>
      </div>
    `;
  }

  /**
   * Render error state.
   */
  function renderErrorState(container, message) {
    if (!container) return;
    container.innerHTML = `
      <div class="empty-state" style="padding: var(--space-6);">
        <div class="empty-state-title" style="color: var(--git-removed-text);">Search Error</div>
        <div class="empty-state-desc">${escapeHtml(message)}</div>
      </div>
    `;
  }

  /**
   * Render search results into #playground-results.
   */
  function renderResults(results, latencyMs) {
    const container = document.getElementById('playground-results');
    const countEl = document.getElementById('playground-results-count');
    const timingEl = document.getElementById('playground-timing');

    if (countEl) {
      countEl.textContent = `${results.length} result${results.length === 1 ? '' : 's'}`;
    }
    if (timingEl && latencyMs !== undefined) {
      timingEl.textContent = `${latencyMs}ms`;
    }

    if (!container) return;

    if (!results || results.length === 0) {
      container.innerHTML = `
        <div class="empty-state" style="padding: var(--space-6);">
          <div class="empty-state-title">No Matching Notes</div>
          <div class="empty-state-desc">
            No notes matched query "${escapeHtml(state.query)}". Try adjusting keywords or clearing tag filters.
          </div>
        </div>
      `;
      return;
    }

    container.innerHTML = '';

    results.forEach((item, idx) => {
      const rank = idx + 1;
      const card = document.createElement('div');
      card.className = `playground-result-card ${state.selectedResult === item ? 'selected' : ''}`;
      card.dataset.index = String(idx);
      card.dataset.notePath = item.note_path || '';
      card.setAttribute('role', 'listitem');
      card.setAttribute('tabindex', '0');

      // Status badge class
      const rawStatus = (item.status || 'draft').toLowerCase();
      let statusClass = 'status-draft';
      if (rawStatus === 'reviewed') statusClass = 'status-reviewed';
      else if (rawStatus === 'superseded') statusClass = 'status-superseded';

      // Tooltip for superseded
      const statusTitle =
        rawStatus === 'superseded'
          ? 'Note knowledge has been superseded by newer verified evidence'
          : `Status: ${rawStatus}`;

      // Format scores
      const finalScoreStr = formatScore(item.score);
      const vectorScoreStr = formatScore(item.vector_score);
      const bm25ScoreStr = formatScore(item.bm25_score);
      const graphBoostNum = Number(item.graph_boost || 0);
      const graphBoostStr = graphBoostNum > 0 ? `+${formatScore(graphBoostNum)}` : formatScore(graphBoostNum);

      const headerDisplay = item.header_path ? escapeHtml(item.header_path) : escapeHtml(item.note_path);
      const snippetHtml = item.content_snippet
        ? `<div class="result-snippet">${escapeHtml(item.content_snippet.slice(0, 160))}</div>`
        : '';

      card.innerHTML = `
        <div class="result-card-header">
          <div class="rank-and-title">
            <span class="rank-badge" title="Fused Rank #${rank}">#${rank}</span>
            <span class="result-note-title" title="${escapeHtml(item.note_path)}">${escapeHtml(item.note_path)}</span>
          </div>
          <span class="status-tag ${statusClass}" title="${escapeHtml(statusTitle)}">${escapeHtml(rawStatus)}</span>
        </div>

        ${item.header_path && item.header_path !== item.note_path ? `<div class="result-header-path">${headerDisplay}</div>` : ''}

        <div class="score-breakdown-grid" aria-label="Score Decomposition">
          <div class="score-pill total" title="Combined Reciprocal Rank Fusion Score">
            <span class="score-pill-label">Composite</span>
            <span class="score-pill-value composite">${finalScoreStr}</span>
          </div>
          <div class="score-pill" title="Vector Embedding Cosine Similarity">
            <span class="score-pill-label">Vector</span>
            <span class="score-pill-value">${vectorScoreStr}</span>
          </div>
          <div class="score-pill" title="BM25 Lexical Keyword Match Score">
            <span class="score-pill-label">BM25</span>
            <span class="score-pill-value">${bm25ScoreStr}</span>
          </div>
          <div class="score-pill ${graphBoostNum > 0 ? 'boosted' : ''}" title="Graph Adjacency Topological Boost">
            <span class="score-pill-label">Graph</span>
            <span class="score-pill-value graph">${graphBoostStr}</span>
          </div>
        </div>

        ${snippetHtml}
      `;

      // Click to select & inspect
      const selectThisResult = () => selectResult(item, card);
      card.addEventListener('click', selectThisResult);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectThisResult();
        }
      });

      container.appendChild(card);
    });
  }

  /**
   * Action handler: select result card, synchronize with Note Inspector,
   * retrieval score fields, and Topological Graph Explorer.
   */
  function selectResult(item, cardEl) {
    if (!item) return;

    state.selectedResult = item;

    // Highlight card
    const container = document.getElementById('playground-results');
    if (container) {
      const cards = container.querySelectorAll('.playground-result-card');
      cards.forEach((c) => c.classList.remove('selected'));
    }
    if (cardEl) {
      cardEl.classList.add('selected');
    }

    // Synchronize Right Rail Score decomposition section (#retrieval-scores)
    const scoreVector = document.getElementById('score-vector');
    const scoreBm25 = document.getElementById('score-bm25');
    const scoreGraph = document.getElementById('score-graph');
    const scoreComposite = document.getElementById('score-composite');

    if (scoreVector) scoreVector.textContent = formatScore(item.vector_score);
    if (scoreBm25) scoreBm25.textContent = formatScore(item.bm25_score);
    if (scoreGraph) {
      const gb = Number(item.graph_boost || 0);
      scoreGraph.textContent = gb > 0 ? `+${formatScore(gb)}` : formatScore(gb);
    }
    if (scoreComposite) scoreComposite.textContent = formatScore(item.score);

    // Synchronize Note Inspector metadata if present
    const metaNoteId = document.getElementById('meta-note-id');
    const metaNoteStatus = document.getElementById('meta-note-status');
    const metaSummary = document.getElementById('meta-note-summary');

    if (metaNoteId) metaNoteId.textContent = item.note_path || '—';
    if (metaNoteStatus) metaNoteStatus.textContent = item.status || 'draft';
    if (metaSummary && item.content_snippet) {
      metaSummary.textContent = item.content_snippet.slice(0, 140);
    }

    // Center/highlight Topological Graph on note if available
    if (item.note_path && window.GraphExplorer && typeof window.GraphExplorer.loadGraphForNote === 'function') {
      window.GraphExplorer.loadGraphForNote(item.note_path, 2);
    }

    // Screen reader announcement
    const announcer = document.getElementById('aria-announcer-polite');
    if (announcer) {
      announcer.textContent = `Selected result ${item.note_path} with composite score ${formatScore(item.score)}`;
    }
  }

  /**
   * Clear search input and restore empty state.
   */
  function clearSearch() {
    state.query = '';
    state.results = [];
    state.selectedResult = null;

    const input = document.getElementById('playground-search-input');
    const clearBtn = document.getElementById('playground-clear-btn');
    const countEl = document.getElementById('playground-results-count');
    const timingEl = document.getElementById('playground-timing');
    const container = document.getElementById('playground-results');

    if (input) {
      input.value = '';
      input.focus();
    }
    if (clearBtn) clearBtn.classList.add('hidden');
    if (countEl) countEl.textContent = '0 results';
    if (timingEl) timingEl.textContent = '';

    renderInitialEmptyState(container);
  }

  /**
   * Debounced input event handler.
   */
  function handleInput(e) {
    const val = (e.target.value || '').trim();
    state.query = val;

    const clearBtn = document.getElementById('playground-clear-btn');
    if (clearBtn) {
      clearBtn.classList.toggle('hidden', val.length === 0);
    }

    if (state.debounceTimer) {
      clearTimeout(state.debounceTimer);
    }

    if (val.length === 0) {
      clearSearch();
      return;
    }

    state.debounceTimer = setTimeout(() => {
      executeSearch(val, state.topK, state.tag);
    }, state.debounceMs);
  }

  /**
   * Initialize Retrieval Playground module.
   */
  function init(options = {}) {
    const input = options.input || document.getElementById('playground-search-input');
    const clearBtn = options.clearBtn || document.getElementById('playground-clear-btn');
    const topKSelect = options.topKSelect || document.getElementById('playground-top-k');

    if (input) {
      input.addEventListener('input', handleInput);
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          if (state.debounceTimer) clearTimeout(state.debounceTimer);
          executeSearch(input.value, state.topK, state.tag);
        } else if (e.key === 'Escape') {
          e.preventDefault();
          clearSearch();
        }
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener('click', clearSearch);
    }

    if (topKSelect) {
      topKSelect.addEventListener('change', (e) => {
        const val = parseInt(e.target.value, 10);
        if (!isNaN(val) && val > 0) {
          state.topK = val;
          if (state.query) {
            executeSearch(state.query, state.topK, state.tag);
          }
        }
      });
    }

    console.log('Synapse Retrieval Playground module initialized.');
  }

  // Public module API
  window.RetrievalPlayground = {
    init,
    executeSearch,
    renderResults,
    selectResult,
    clearSearch,
    handleInput,
    formatScore,
    state,
  };
})();
