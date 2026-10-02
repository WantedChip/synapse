/**
 * Synapse Review Cockpit — Visual Diff Viewer
 * Handles unified & side-by-side diff rendering, YAML frontmatter inspection,
 * and agent reasoning presentation.
 */

(function () {
  'use strict';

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
   * Parse YAML frontmatter key-value pairs from lines between --- delimiters.
   */
  function parseYamlBlock(lines) {
    const data = {};
    if (!lines || lines.length === 0) return data;

    let inBlock = false;
    let currentKey = null;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (line === '---') {
        if (!inBlock) {
          inBlock = true;
          continue;
        } else {
          break; // Closing ---
        }
      }
      if (!inBlock) continue;

      const colonIdx = line.indexOf(':');
      if (colonIdx > 0 && !line.startsWith('-')) {
        currentKey = line.slice(0, colonIdx).trim();
        const val = line.slice(colonIdx + 1).trim();
        data[currentKey] = val;
      } else if (line.startsWith('- ') && currentKey) {
        const item = line.slice(2).trim();
        if (Array.isArray(data[currentKey])) {
          data[currentKey].push(item);
        } else if (data[currentKey] === '') {
          data[currentKey] = [item];
        } else {
          data[currentKey] = [data[currentKey], item];
        }
      }
    }
    return data;
  }

  /**
   * Extract frontmatter diff comparing old and new lines.
   */
  function detectFrontmatterChanges(oldLines, newLines) {
    const oldYaml = parseYamlBlock(oldLines || []);
    const newYaml = parseYamlBlock(newLines || []);
    const changes = [];

    const allKeys = Array.from(new Set([...Object.keys(oldYaml), ...Object.keys(newYaml)]));
    for (const key of allKeys) {
      const oldVal = oldYaml[key];
      const newVal = newYaml[key];
      const oldStr = Array.isArray(oldVal) ? oldVal.join(', ') : (oldVal !== undefined ? String(oldVal) : null);
      const newStr = Array.isArray(newVal) ? newVal.join(', ') : (newVal !== undefined ? String(newVal) : null);

      if (oldStr !== newStr) {
        changes.push({
          key,
          oldValue: oldStr,
          newValue: newStr,
          changed: true,
        });
      }
    }

    return changes;
  }

  /**
   * Render YAML frontmatter comparison card.
   */
  function renderFrontmatterCard(changes) {
    if (!changes || changes.length === 0) return '';

    let rowsHtml = '';
    for (const ch of changes) {
      const oldDisplay = ch.oldValue !== null
        ? `<span class="frontmatter-val-old">${escapeHtml(ch.oldValue)}</span>`
        : '<span class="frontmatter-val-old"><em>none</em></span>';
      const newDisplay = ch.newValue !== null
        ? `<span class="frontmatter-val-new">${escapeHtml(ch.newValue)}</span>`
        : '<span class="frontmatter-val-new"><em>removed</em></span>';

      rowsHtml += `
        <div class="frontmatter-row changed">
          <span class="frontmatter-field-key">${escapeHtml(ch.key)}:</span>
          <span class="frontmatter-field-val">${oldDisplay} &rarr; ${newDisplay}</span>
        </div>
      `;
    }

    return `
      <div class="frontmatter-card">
        <div class="frontmatter-card-header">
          <span>YAML Frontmatter Updates</span>
          <span class="badge-tag">${changes.length} field${changes.length === 1 ? '' : 's'} changed</span>
        </div>
        <div class="frontmatter-rows">
          ${rowsHtml}
        </div>
      </div>
    `;
  }

  /**
   * Render side-by-side (split) diff view into container.
   */
  function renderSplitDiff(hunks, container) {
    if (!hunks || hunks.length === 0) {
      container.innerHTML = `
        <div class="empty-state" style="padding: var(--space-8);">
          <div class="empty-state-desc">No line differences detected in this file.</div>
        </div>
      `;
      return;
    }

    const splitWrapper = document.createElement('div');
    splitWrapper.className = 'diff-split-container';

    // Header with column labels
    const splitHeader = document.createElement('div');
    splitHeader.className = 'diff-split-header';
    splitHeader.innerHTML = `
      <div class="diff-split-col-title">Base (main)</div>
      <div class="diff-split-col-title">Proposed (agent branch)</div>
    `;
    splitWrapper.appendChild(splitHeader);

    for (const hunk of hunks) {
      // Hunk header
      const hunkHeader = document.createElement('div');
      hunkHeader.className = 'diff-hunk-header';
      hunkHeader.textContent = hunk.header || `@@ -${hunk.old_start},${hunk.old_count} +${hunk.new_start},${hunk.new_count} @@`;
      splitWrapper.appendChild(hunkHeader);

      let oldLine = hunk.old_start;
      let newLine = hunk.new_start;

      // Group consecutive deletions and additions
      let i = 0;
      const lines = hunk.lines || [];
      while (i < lines.length) {
        const line = lines[i];

        if (line.op === ' ') {
          // Unchanged line on both sides
          const row = document.createElement('div');
          row.className = 'diff-split-row';

          const left = document.createElement('div');
          left.className = 'diff-split-pane';
          left.innerHTML = `
            <span class="diff-gutter">${oldLine}</span>
            <span class="diff-content">${escapeHtml(line.text)}</span>
          `;

          const right = document.createElement('div');
          right.className = 'diff-split-pane';
          right.innerHTML = `
            <span class="diff-gutter">${newLine}</span>
            <span class="diff-content">${escapeHtml(line.text)}</span>
          `;

          row.appendChild(left);
          row.appendChild(right);
          splitWrapper.appendChild(row);

          oldLine++;
          newLine++;
          i++;
        } else {
          // Collect deletions and additions
          const deletions = [];
          const additions = [];

          while (i < lines.length && (lines[i].op === '-' || lines[i].op === '+')) {
            if (lines[i].op === '-') {
              deletions.push(lines[i]);
            } else {
              additions.push(lines[i]);
            }
            i++;
          }

          const maxPairs = Math.max(deletions.length, additions.length);
          for (let p = 0; p < maxPairs; p++) {
            const row = document.createElement('div');
            row.className = 'diff-split-row';

            const left = document.createElement('div');
            if (p < deletions.length) {
              left.className = 'diff-split-pane line-removed';
              left.innerHTML = `
                <span class="diff-gutter">${oldLine}</span>
                <span class="diff-content">${escapeHtml(deletions[p].text)}</span>
              `;
              oldLine++;
            } else {
              left.className = 'diff-split-pane line-empty';
              left.innerHTML = '<span class="diff-gutter"></span><span class="diff-content"></span>';
            }

            const right = document.createElement('div');
            if (p < additions.length) {
              right.className = 'diff-split-pane line-added';
              right.innerHTML = `
                <span class="diff-gutter">${newLine}</span>
                <span class="diff-content">${escapeHtml(additions[p].text)}</span>
              `;
              newLine++;
            } else {
              right.className = 'diff-split-pane line-empty';
              right.innerHTML = '<span class="diff-gutter"></span><span class="diff-content"></span>';
            }

            row.appendChild(left);
            row.appendChild(right);
            splitWrapper.appendChild(row);
          }
        }
      }
    }

    container.innerHTML = '';
    container.appendChild(splitWrapper);
  }

  /**
   * Render unified (inline) diff view into container.
   */
  function renderUnifiedDiff(hunks, container) {
    if (!hunks || hunks.length === 0) {
      container.innerHTML = `
        <div class="empty-state" style="padding: var(--space-8);">
          <div class="empty-state-desc">No line differences detected in this file.</div>
        </div>
      `;
      return;
    }

    const unifiedWrapper = document.createElement('div');
    unifiedWrapper.className = 'diff-unified-container';

    for (const hunk of hunks) {
      const hunkHeader = document.createElement('div');
      hunkHeader.className = 'diff-hunk-header';
      hunkHeader.textContent = hunk.header || `@@ -${hunk.old_start},${hunk.old_count} +${hunk.new_start},${hunk.new_count} @@`;
      unifiedWrapper.appendChild(hunkHeader);

      let oldLine = hunk.old_start;
      let newLine = hunk.new_start;

      for (const line of hunk.lines || []) {
        const lineEl = document.createElement('div');
        let gutterOld = '';
        let gutterNew = '';
        let opClass = '';
        let prefix = ' ';

        if (line.op === '-') {
          opClass = 'line-removed';
          prefix = '-';
          gutterOld = String(oldLine++);
        } else if (line.op === '+') {
          opClass = 'line-added';
          prefix = '+';
          gutterNew = String(newLine++);
        } else {
          gutterOld = String(oldLine++);
          gutterNew = String(newLine++);
        }

        lineEl.className = `diff-line ${opClass}`;
        lineEl.innerHTML = `
          <span class="diff-gutter">${gutterOld}</span>
          <span class="diff-gutter">${gutterNew}</span>
          <span class="diff-prefix">${prefix}</span>
          <span class="diff-content">${escapeHtml(line.text)}</span>
        `;
        unifiedWrapper.appendChild(lineEl);
      }
    }

    container.innerHTML = '';
    container.appendChild(unifiedWrapper);
  }

  /**
   * Format agent reasoning markdown text into clean HTML.
   */
  function formatReasoning(text) {
    if (!text || !text.trim()) {
      return 'No explicit reasoning recorded for this session.';
    }

    // Strip leading ## Why or ## Context headings if redundant
    let cleaned = text.replace(/^#+\s*(Why|Agent Reasoning|Reasoning)\s*/i, '').trim();

    // Convert bullet points and paragraphs
    const paragraphs = cleaned.split(/\n\s*\n/);
    const htmlParts = [];

    for (const p of paragraphs) {
      const trimmed = p.trim();
      if (!trimmed) continue;

      if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
        const items = trimmed.split(/\n[-*]\s+/).filter(Boolean);
        const lis = items.map((it) => `<li>${escapeHtml(it.replace(/^[-*]\s+/, ''))}</li>`).join('');
        htmlParts.push(`<ul>${lis}</ul>`);
      } else {
        htmlParts.push(`<p>${escapeHtml(trimmed)}</p>`);
      }
    }

    return htmlParts.join('');
  }

  // Public DiffViewer Module
  window.DiffViewer = {
    detectFrontmatterChanges,
    renderFrontmatterCard,
    renderSplitDiff,
    renderUnifiedDiff,
    formatReasoning,

    /**
     * Complete diff rendering pipeline for a given diff payload.
     */
    renderDiff(diffData, mode, activeFileIndex, container, frontmatterContainer) {
      if (!diffData) {
        if (container) {
          container.innerHTML = `
            <div class="empty-state" style="padding: var(--space-8);">
              <div class="empty-state-desc">Select an agent branch to load its side-by-side or unified diff.</div>
            </div>
          `;
        }
        if (frontmatterContainer) {
          frontmatterContainer.classList.add('hidden');
          frontmatterContainer.innerHTML = '';
        }
        return;
      }

      const files = diffData.files && diffData.files.length > 0
        ? diffData.files
        : [{
            path: (diffData.modified_files && diffData.modified_files[0]) || 'Modified Note',
            hunks: diffData.hunks || [],
            old_lines: diffData.old_lines || [],
            new_lines: diffData.new_lines || [],
          }];

      const fileIdx = Math.max(0, Math.min(activeFileIndex || 0, files.length - 1));
      const activeFile = files[fileIdx];

      // 1. Detect and render YAML frontmatter changes
      const fmChanges = detectFrontmatterChanges(activeFile.old_lines, activeFile.new_lines);
      if (frontmatterContainer) {
        if (fmChanges.length > 0) {
          frontmatterContainer.innerHTML = renderFrontmatterCard(fmChanges);
          frontmatterContainer.classList.remove('hidden');
        } else {
          frontmatterContainer.innerHTML = '';
          frontmatterContainer.classList.add('hidden');
        }
      }

      // 2. Render diff hunks
      if (container) {
        if (mode === 'unified') {
          renderUnifiedDiff(activeFile.hunks, container);
        } else {
          renderSplitDiff(activeFile.hunks, container);
        }
      }

      return {
        activeFile,
        frontmatterChanges: fmChanges,
      };
    },
  };

  console.log('Synapse Diff Viewer (diff.js) loaded.');
})();
