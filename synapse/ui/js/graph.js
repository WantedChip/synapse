/**
 * Synapse Topological Knowledge Graph Visualizer
 *
 * Implements Sub-phase v0.5.4:
 * Interactive HTML5 Canvas force-directed graph visualizer rendering
 * note topology, 1-hop and 2-hop relationships, link degree centrality,
 * interactive hover/click/double-click/drag controls, and bounded physics
 * cooling within <= 800ms.
 *
 * ZERO EXTERNAL NETWORK / CDN DEPENDENCIES:
 * Uses a standalone, bundled canvas force-directed physics engine.
 */

(function () {
  'use strict';

  // Strict physics simulation configuration constants
  const SIMULATION_CONFIG = {
    velocityDecay: 0.4,       // Aggressive velocity damping
    alphaDecay: 0.05,         // Aggressive thermal cooling rate
    alphaMin: 0.001,          // Threshold for complete equilibrium rest
    maxDurationMs: 800,       // Strict upper bound for physics simulation (<= 800ms)
    linkDistance: 48,         // Optimal resting spring distance for hairlines
    linkStrength: 0.65,       // Spring elasticity
    chargeStrength: -130,     // Many-body Coulomb repulsion strength
    centerStrength: 0.08,     // Weak gravitational centering pull
    collidePadding: 4,        // Minimum separation between node boundaries
    substepsPerFrame: 3,      // Numerical integration sub-steps per frame (~750ms total)
  };

  // High-Contrast Swiss Design Tokens (WCAG 2.2 AAA / Developer Utility)
  const THEME = {
    bgCanvas: '#090A0C',
    edgeHairline: '#222630',
    edgeHighlight: '#38BDF8',
    nodeActive: '#38BDF8',      // Electric Synaptic Blue
    nodeActiveHalo: 'rgba(56, 189, 248, 0.4)',
    node1Hop: '#E2E8F0',        // Elevated High-Contrast Zinc
    node2Hop: '#64748B',        // Muted Zinc
    nodeTag: '#F59E0B',         // Amber for Tag Entities
    nodeSelectedRing: '#FFFFFF',
    textPrimary: '#F4F4F6',
    textSecondary: '#9E9EAD',
    textMuted: '#636A7B',
    fontMono: '10px "Geist Mono", monospace',
    fontBody: '11px "Plus Jakarta Sans", sans-serif',
  };

  /**
   * Standalone 2D Force-Directed Simulation Engine
   * Implements Verlet integration, Coulomb repulsion, Hooke springs, and anti-overlap collision.
   */
  class ForceSimulation {
    constructor(nodes, edges, options = {}) {
      this.nodes = nodes || [];
      this.edges = edges || [];
      this.width = options.width || 288;
      this.height = options.height || 240;

      // Parameters
      this.velocityDecay = options.velocityDecay !== undefined ? options.velocityDecay : SIMULATION_CONFIG.velocityDecay;
      this.alphaDecay = options.alphaDecay !== undefined ? options.alphaDecay : SIMULATION_CONFIG.alphaDecay;
      this.alphaMin = options.alphaMin !== undefined ? options.alphaMin : SIMULATION_CONFIG.alphaMin;
      this.maxDurationMs = options.maxDurationMs !== undefined ? options.maxDurationMs : SIMULATION_CONFIG.maxDurationMs;
      this.substepsPerFrame = options.substepsPerFrame || SIMULATION_CONFIG.substepsPerFrame;

      this.alpha = 1.0;
      this.alphaTarget = 0.0;
      this.startTime = Date.now();
      this.stopped = false;
      this.animFrameId = null;
      this.onTick = options.onTick || null;
      this.onEnd = options.onEnd || null;

      // Map node IDs for rapid $O(1)$ link lookup
      this.nodeMap = new Map();
      this.nodes.forEach((n) => this.nodeMap.set(n.id, n));

      // Resolve edge source & target objects
      this.resolvedEdges = [];
      this.edges.forEach((e) => {
        const srcId = typeof e.source === 'object' ? e.source.id : e.source;
        const tgtId = typeof e.target === 'object' ? e.target.id : e.target;
        const srcNode = this.nodeMap.get(srcId);
        const tgtNode = this.nodeMap.get(tgtId);
        if (srcNode && tgtNode) {
          this.resolvedEdges.push({
            id: e.id,
            source: srcNode,
            target: tgtNode,
            type: e.type || 'wikilink',
            weight: e.weight || 1.0,
            contextSnippet: e.context_snippet || null,
          });
        }
      });

      this.initPositions(options.activeNoteId);
    }

    /**
     * Compute deterministic, clustered initial layout to accelerate equilibrium.
     */
    initPositions(activeNoteId) {
      const cx = this.width / 2;
      const cy = this.height / 2;

      // Identify active focal node
      const activeNode = activeNoteId ? this.nodeMap.get(activeNoteId) : null;
      if (activeNode) {
        activeNode.x = cx;
        activeNode.y = cy;
        activeNode.vx = 0;
        activeNode.vy = 0;
      }

      // Group nodes by hop distance
      const hop1Nodes = [];
      const hop2Nodes = [];
      const otherNodes = [];

      this.nodes.forEach((n) => {
        if (n === activeNode) return;
        if (n.hopDistance === 1) hop1Nodes.push(n);
        else if (n.hopDistance === 2) hop2Nodes.push(n);
        else otherNodes.push(n);
      });

      // Distribute 1-hop nodes around inner orbit
      const r1 = Math.min(this.width, this.height) * 0.28;
      hop1Nodes.forEach((n, idx) => {
        const angle = (2 * Math.PI * idx) / Math.max(1, hop1Nodes.length) + 0.2;
        n.x = cx + r1 * Math.cos(angle);
        n.y = cy + r1 * Math.sin(angle);
        n.vx = 0;
        n.vy = 0;
      });

      // Distribute 2-hop nodes around outer orbit
      const r2 = Math.min(this.width, this.height) * 0.42;
      hop2Nodes.forEach((n, idx) => {
        const angle = (2 * Math.PI * idx) / Math.max(1, hop2Nodes.length) + 0.6;
        n.x = cx + r2 * Math.cos(angle);
        n.y = cy + r2 * Math.sin(angle);
        n.vx = 0;
        n.vy = 0;
      });

      // Remainder fallback
      otherNodes.forEach((n, idx) => {
        const angle = (2 * Math.PI * idx) / Math.max(1, otherNodes.length);
        n.x = cx + r2 * 0.9 * Math.cos(angle);
        n.y = cy + r2 * 0.9 * Math.sin(angle);
        n.vx = 0;
        n.vy = 0;
      });
    }

    /**
     * Single discrete simulation step.
     */
    tick() {
      if (this.stopped) return;

      const alpha = this.alpha;
      const nodes = this.nodes;
      const nodeCount = nodes.length;
      const cx = this.width / 2;
      const cy = this.height / 2;

      // 1. Many-Body Coulomb Repulsion Force (O(N^2))
      for (let i = 0; i < nodeCount; i++) {
        const n1 = nodes[i];
        for (let j = i + 1; j < nodeCount; j++) {
          const n2 = nodes[j];
          let dx = n2.x - n1.x;
          let dy = n2.y - n1.y;
          let distSq = dx * dx + dy * dy;

          if (distSq < 1) {
            dx = (Math.random() - 0.5) * 2;
            dy = (Math.random() - 0.5) * 2;
            distSq = dx * dx + dy * dy + 1;
          }

          const dist = Math.sqrt(distSq);
          // Coulomb repulsion: F = k / distSq
          const force = (SIMULATION_CONFIG.chargeStrength / distSq) * alpha;
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;

          n1.vx += fx;
          n1.vy += fy;
          n2.vx -= fx;
          n2.vy -= fy;
        }
      }

      // 2. Link Spring Force (Hooke's Law)
      const edgeCount = this.resolvedEdges.length;
      for (let i = 0; i < edgeCount; i++) {
        const edge = this.resolvedEdges[i];
        const src = edge.source;
        const tgt = edge.target;

        let dx = tgt.x - src.x;
        let dy = tgt.y - src.y;
        let dist = Math.sqrt(dx * dx + dy * dy);

        if (dist === 0) {
          dx = 0.1;
          dist = 0.1;
        }

        const delta = (dist - SIMULATION_CONFIG.linkDistance) / dist;
        const force = delta * SIMULATION_CONFIG.linkStrength * alpha;
        const fx = dx * force;
        const fy = dy * force;

        src.vx += fx;
        src.vy += fy;
        tgt.vx -= fx;
        tgt.vy -= fy;
      }

      // 3. Center Gravity Pull
      for (let i = 0; i < nodeCount; i++) {
        const n = nodes[i];
        const dx = cx - n.x;
        const dy = cy - n.y;
        n.vx += dx * SIMULATION_CONFIG.centerStrength * alpha;
        n.vy += dy * SIMULATION_CONFIG.centerStrength * alpha;
      }

      // 4. Anti-Overlap Collision Resolution
      for (let i = 0; i < nodeCount; i++) {
        const n1 = nodes[i];
        for (let j = i + 1; j < nodeCount; j++) {
          const n2 = nodes[j];
          const minDist = n1.radius + n2.radius + SIMULATION_CONFIG.collidePadding;
          const dx = n2.x - n1.x;
          const dy = n2.y - n1.y;
          const dist = Math.sqrt(dx * dx + dy * dy);

          if (dist < minDist && dist > 0) {
            const overlap = ((minDist - dist) / dist) * 0.5 * alpha;
            const ox = dx * overlap;
            const oy = dy * overlap;
            n1.vx -= ox;
            n1.vy -= oy;
            n2.vx += ox;
            n2.vy += oy;
          }
        }
      }

      // 5. Position Integration with Velocity Damping
      const pad = 12;
      for (let i = 0; i < nodeCount; i++) {
        const n = nodes[i];

        if (n.fx !== null && n.fx !== undefined) {
          n.x = n.fx;
          n.y = n.fy;
          n.vx = 0;
          n.vy = 0;
        } else {
          n.vx *= 1.0 - this.velocityDecay;
          n.vy *= 1.0 - this.velocityDecay;
          n.x += n.vx;
          n.y += n.vy;

          // Confine strictly inside canvas boundaries
          n.x = Math.max(pad + n.radius, Math.min(this.width - pad - n.radius, n.x));
          n.y = Math.max(pad + n.radius, Math.min(this.height - pad - n.radius, n.y));
        }
      }

      // 6. Alpha Decay & Strict Time-Bounded Equilibrium Check
      this.alpha += (this.alphaTarget - this.alpha) * this.alphaDecay;
      const elapsed = Date.now() - this.startTime;

      if (this.alpha < this.alphaMin || elapsed >= this.maxDurationMs) {
        this.stop();
      }
    }

    /**
     * Start animation loop.
     */
    start() {
      this.stopped = false;
      this.startTime = Date.now();
      this.alpha = 1.0;

      const loop = () => {
        if (this.stopped) {
          if (this.onEnd) this.onEnd();
          return;
        }

        // Run sub-steps per animation frame for accelerated convergence
        for (let s = 0; s < this.substepsPerFrame && !this.stopped; s++) {
          this.tick();
        }

        if (this.onTick) this.onTick();

        if (!this.stopped) {
          this.animFrameId = requestAnimationFrame(loop);
        } else {
          if (this.onEnd) this.onEnd();
        }
      };

      this.animFrameId = requestAnimationFrame(loop);
    }

    /**
     * Halt simulation and cancel pending frames.
     */
    stop() {
      this.stopped = true;
      this.alpha = 0.0;
      if (this.animFrameId) {
        cancelAnimationFrame(this.animFrameId);
        this.animFrameId = null;
      }
    }

    /**
     * Reheat simulation with limited energy (e.g. for drag responses).
     */
    reheat(targetAlpha = 0.15) {
      if (this.stopped) {
        this.alpha = targetAlpha;
        this.startTime = Date.now();
        this.start();
      } else {
        this.alpha = Math.max(this.alpha, targetAlpha);
      }
    }
  }

  /**
   * Topological Knowledge Graph Explorer Controller
   */
  const state = {
    canvas: null,
    ctx: null,
    viewport: null,
    emptyBadge: null,
    legendEl: null,
    nodes: [],
    edges: [],
    activeNoteId: null,
    selectedNodeId: null,
    hoveredNode: null,
    draggedNode: null,
    dragStartPos: { x: 0, y: 0 },
    hasDragged: false,
    simulation: null,
    onNodeSelect: null,
    onNodeDoubleClick: null,
  };

  /**
   * Initialize Graph Explorer module.
   */
  function init(options = {}) {
    state.canvas = options.canvas || document.getElementById('graph-canvas');
    if (!state.canvas) return;

    state.ctx = state.canvas.getContext('2d');
    state.viewport = options.viewport || document.getElementById('graph-viewport');
    state.emptyBadge = options.emptyBadge || document.getElementById('graph-empty-badge');
    state.legendEl = options.legend || document.getElementById('graph-legend');
    state.onNodeSelect = options.onNodeSelect || null;
    state.onNodeDoubleClick = options.onNodeDoubleClick || null;

    resizeCanvas();
    setupEventListeners();

    // Export public hook on window
    window.GraphExplorer = {
      SIMULATION_CONFIG,
      THEME,
      init,
      loadGraphForNote,
      selectNode,
      recenterOnNode,
      getGraphData: () => ({ nodes: state.nodes, edges: state.edges }),
      getActiveNote: () => state.activeNoteId,
      getSelectedNode: () => getSelectedNode(),
      getSimulation: () => state.simulation,
      stopSimulation: () => state.simulation && state.simulation.stop(),
      render: draw,
    };
  }

  /**
   * Handle high-DPI scaling and viewport resizing.
   */
  function resizeCanvas() {
    if (!state.canvas || !state.viewport) return;
    const rect = state.viewport.getBoundingClientRect();
    const width = Math.max(288, Math.floor(rect.width || 288));
    const height = Math.max(240, Math.floor(rect.height || 240));

    const dpr = window.devicePixelRatio || 1;
    state.canvas.width = width * dpr;
    state.canvas.height = height * dpr;
    state.canvas.style.width = `${width}px`;
    state.canvas.style.height = `${height}px`;

    if (state.ctx) {
      state.ctx.resetTransform ? state.ctx.resetTransform() : state.ctx.setTransform(1, 0, 0, 1, 0, 0);
      state.ctx.scale(dpr, dpr);
    }

    if (state.simulation) {
      state.simulation.width = width;
      state.simulation.height = height;
    }

    draw();
  }

  /**
   * Fetch and visualize topological graph for the active note.
   */
  async function loadGraphForNote(notePath, depth = 2) {
    state.activeNoteId = notePath || null;
    state.selectedNodeId = notePath || null;

    const url = notePath
      ? `/api/graph?note=${encodeURIComponent(notePath)}&depth=${depth}`
      : '/api/graph';

    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      processGraphData(data.nodes || [], data.edges || [], notePath);
    } catch (err) {
      console.warn('Failed to load graph data:', err);
      processGraphData([], [], notePath);
    }
  }

  /**
   * Process and decorate graph topology with degree centrality and hop distances.
   */
  function processGraphData(rawNodes, rawEdges, activeNote) {
    if (state.simulation) {
      state.simulation.stop();
    }

    const normActive = activeNote ? activeNote.replace(/\\/g, '/').replace(/^\.\//, '') : null;

    // Build degree centrality map
    const degreeMap = new Map();
    rawEdges.forEach((e) => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      degreeMap.set(s, (degreeMap.get(s) || 0) + 1);
      degreeMap.set(t, (degreeMap.get(t) || 0) + 1);
    });

    // Build adjacency list for BFS hop calculation
    const adj = new Map();
    rawEdges.forEach((e) => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      if (!adj.has(s)) adj.set(s, new Set());
      if (!adj.has(t)) adj.set(t, new Set());
      adj.get(s).add(t);
      adj.get(t).add(s);
    });

    // BFS hop distance from active note
    const hopMap = new Map();
    if (normActive) {
      hopMap.set(normActive, 0);
      const queue = [normActive];
      while (queue.length > 0) {
        const curr = queue.shift();
        const currHop = hopMap.get(curr);
        const neighbors = adj.get(curr) || [];
        neighbors.forEach((nbr) => {
          if (!hopMap.has(nbr)) {
            hopMap.set(nbr, currHop + 1);
            queue.push(nbr);
          }
        });
      }
    }

    // Decorate nodes with centrality-based radii
    const nodes = rawNodes.map((n) => {
      const isFocal = normActive && (n.id === normActive || (n.path && n.path === normActive));
      const degree = degreeMap.get(n.id) || 0;
      const hop = isFocal ? 0 : (hopMap.get(n.id) ?? (degree > 0 ? 1 : 2));

      // Sizing proportional to link degree centrality
      let radius = Math.min(12, Math.max(4, 4 + degree * 1.2));
      if (isFocal) radius = Math.max(radius, 7);

      return {
        id: n.id,
        title: n.title || n.id.split('/').pop().replace(/\.md$/, ''),
        status: n.status || 'draft',
        tags: n.tags || (n.frontmatter && n.frontmatter.tags) || [],
        frontmatter: n.frontmatter || {},
        degree,
        hopDistance: hop,
        radius,
        isFocal: Boolean(isFocal),
      };
    });

    state.nodes = nodes;
    state.edges = rawEdges;

    // Update legend
    if (state.legendEl) {
      if (normActive) {
        const shortName = normActive.split('/').pop().replace(/\.md$/, '');
        state.legendEl.textContent = `2-hop from [[${shortName}]]`;
      } else {
        state.legendEl.textContent = `${nodes.length} notes in vault`;
      }
    }

    // Update empty state badge for isolated notes
    const isIsolated = Boolean(normActive && (nodes.length <= 1 || rawEdges.length === 0));
    if (state.emptyBadge) {
      if (isIsolated) {
        state.emptyBadge.classList.remove('hidden');
      } else {
        state.emptyBadge.classList.add('hidden');
      }
    }

    // Start bounded force simulation
    const rect = state.viewport ? state.viewport.getBoundingClientRect() : { width: 288, height: 240 };
    const w = Math.max(288, Math.floor(rect.width || 288));
    const h = Math.max(240, Math.floor(rect.height || 240));

    state.simulation = new ForceSimulation(nodes, rawEdges, {
      width: w,
      height: h,
      activeNoteId: normActive,
      onTick: draw,
      onEnd: () => {
        draw();
      },
    });

    state.simulation.start();

    // Populate Right Rail Backlinks & Inspector for selected node
    const focalNode = nodes.find((n) => n.isFocal) || nodes[0] || null;
    if (focalNode) {
      selectNode(focalNode, false);
    } else {
      updateBacklinksTray(null);
    }
  }

  /**
   * Select a node, update inspector and highlight connected topology.
   */
  function selectNode(node, triggerCallback = true) {
    if (!node) return;
    state.selectedNodeId = node.id;

    updateBacklinksTray(node);

    if (triggerCallback && typeof state.onNodeSelect === 'function') {
      state.onNodeSelect(node);
    }

    draw();
  }

  /**
   * Re-center graph on node and query 2-hop neighborhood.
   */
  function recenterOnNode(nodeId) {
    if (!nodeId) return;
    loadGraphForNote(nodeId, 2);

    if (typeof state.onNodeDoubleClick === 'function') {
      const node = state.nodes.find((n) => n.id === nodeId);
      state.onNodeDoubleClick(node || { id: nodeId });
    }
  }

  /**
   * Update Right Rail Backlinks Tray for the given node.
   */
  function updateBacklinksTray(node) {
    const listEl = document.getElementById('backlinks-list');
    const countEl = document.getElementById('backlinks-count');
    if (!listEl) return;

    if (!node) {
      listEl.innerHTML = '<li class="empty-state-desc" style="padding: var(--space-2) 0;">No incoming or outgoing links found.</li>';
      if (countEl) countEl.textContent = '0';
      return;
    }

    // Find incident edges
    const incidentEdges = state.edges.filter((e) => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      return s === node.id || t === node.id;
    });

    if (countEl) countEl.textContent = String(incidentEdges.length);

    if (incidentEdges.length === 0) {
      listEl.innerHTML = '<li class="empty-state-desc" style="padding: var(--space-2) 0;">No incoming or outgoing links found.</li>';
      return;
    }

    listEl.innerHTML = '';
    incidentEdges.forEach((e) => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      const isOutgoing = s === node.id;
      const neighborId = isOutgoing ? t : s;
      const neighborTitle = neighborId.split('/').pop().replace(/\.md$/, '');

      const li = document.createElement('li');
      li.className = 'backlink-item';
      li.dataset.nodeId = neighborId;
      li.innerHTML = `
        <span class="backlink-direction">${isOutgoing ? '→' : '←'}</span>
        <span class="backlink-title">[[${escapeHtml(neighborTitle)}]]</span>
      `;

      li.addEventListener('click', () => {
        const found = state.nodes.find((n) => n.id === neighborId);
        if (found) {
          selectNode(found);
        } else {
          recenterOnNode(neighborId);
        }
      });

      listEl.appendChild(li);
    });
  }

  /**
   * Helper to retrieve selected node model.
   */
  function getSelectedNode() {
    return state.nodes.find((n) => n.id === state.selectedNodeId) || null;
  }

  /**
   * Render graph visualization to Canvas.
   */
  function draw() {
    const ctx = state.ctx;
    if (!ctx || !state.canvas) return;

    const rect = state.viewport ? state.viewport.getBoundingClientRect() : { width: 288, height: 240 };
    const w = Math.max(288, Math.floor(rect.width || 288));
    const h = Math.max(240, Math.floor(rect.height || 240));

    // Clear canvas
    ctx.fillStyle = THEME.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    // Empty state: isolated focal node
    if (state.nodes.length === 0) {
      return;
    }

    if (state.edges.length === 0 && state.nodes.length === 1) {
      drawIsolatedState(ctx, state.nodes[0], w, h);
      return;
    }

    // Determine neighbor illumination sets if hovered
    const hovered = state.hoveredNode;
    const connectedNodeIds = new Set();
    const incidentEdgeIds = new Set();

    if (hovered) {
      connectedNodeIds.add(hovered.id);
      state.simulation.resolvedEdges.forEach((e) => {
        if (e.source.id === hovered.id || e.target.id === hovered.id) {
          connectedNodeIds.add(e.source.id);
          connectedNodeIds.add(e.target.id);
          incidentEdgeIds.add(e.id);
        }
      });
    }

    // 1. Draw Hairline Edges
    const edges = state.simulation.resolvedEdges;
    const edgeCount = edges.length;

    for (let i = 0; i < edgeCount; i++) {
      const e = edges[i];
      const isIncident = hovered && incidentEdgeIds.has(e.id);

      ctx.beginPath();
      ctx.moveTo(e.source.x, e.source.y);
      ctx.lineTo(e.target.x, e.target.y);

      if (hovered) {
        if (isIncident) {
          ctx.strokeStyle = THEME.edgeHighlight;
          ctx.lineWidth = 1.5;
          ctx.globalAlpha = 0.95;
        } else {
          ctx.strokeStyle = THEME.edgeHairline;
          ctx.lineWidth = 0.5;
          ctx.globalAlpha = 0.15;
        }
      } else {
        ctx.strokeStyle = THEME.edgeHairline;
        ctx.lineWidth = 1.0;
        ctx.globalAlpha = 0.85;
      }

      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;

    // 2. Draw Nodes
    const nodes = state.nodes;
    const nodeCount = nodes.length;

    for (let i = 0; i < nodeCount; i++) {
      const n = nodes[i];
      const isHovered = hovered && hovered.id === n.id;
      const isConnected = !hovered || connectedNodeIds.has(n.id);
      const isSelected = state.selectedNodeId === n.id;
      const isFocal = n.isFocal;

      ctx.globalAlpha = isConnected ? 1.0 : 0.2;

      // Outer illuminated halo for active focal node or hovered node
      if (isFocal) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.radius + 4, 0, 2 * Math.PI);
        ctx.fillStyle = THEME.nodeActiveHalo;
        ctx.fill();
      }

      // Draw node circle
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.radius, 0, 2 * Math.PI);

      if (isFocal) {
        ctx.fillStyle = THEME.nodeActive;
      } else if (n.id.startsWith('#') || n.status === 'tag') {
        ctx.fillStyle = THEME.nodeTag;
      } else if (n.hopDistance === 1) {
        ctx.fillStyle = THEME.node1Hop;
      } else {
        ctx.fillStyle = THEME.node2Hop;
      }
      ctx.fill();

      // Sharp hairline border
      ctx.lineWidth = 1.0;
      ctx.strokeStyle = isFocal ? '#FFFFFF' : '#111318';
      ctx.stroke();

      // Selected node crisp white focus ring
      if (isSelected && !isFocal) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.radius + 3, 0, 2 * Math.PI);
        ctx.strokeStyle = THEME.nodeSelectedRing;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Hover ring
      if (isHovered) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.radius + 4, 0, 2 * Math.PI);
        ctx.strokeStyle = THEME.nodeActive;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Node label
      const shouldDrawLabel = isFocal || isHovered || isSelected || (n.degree > 1 && nodeCount <= 20);
      if (shouldDrawLabel && isConnected) {
        ctx.font = THEME.fontMono;
        ctx.fillStyle = isFocal || isHovered ? THEME.textPrimary : THEME.textSecondary;
        ctx.textAlign = 'center';

        const label = truncateString(n.title, 14);
        ctx.fillText(label, n.x, n.y + n.radius + 12);
      }
    }

    ctx.globalAlpha = 1.0;
  }

  /**
   * Render isolated note state (single focal node with orbit).
   */
  function drawIsolatedState(ctx, node, width, height) {
    const cx = width / 2;
    const cy = height / 2;

    // Faint topological orbit ring
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.arc(cx, cy, 42, 0, 2 * Math.PI);
    ctx.strokeStyle = THEME.edgeHairline;
    ctx.lineWidth = 1.0;
    ctx.stroke();
    ctx.setLineDash([]);

    // Focal node halo
    ctx.beginPath();
    ctx.arc(cx, cy, 12, 0, 2 * Math.PI);
    ctx.fillStyle = THEME.nodeActiveHalo;
    ctx.fill();

    // Focal node body
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, 2 * Math.PI);
    ctx.fillStyle = THEME.nodeActive;
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Label
    ctx.font = THEME.fontMono;
    ctx.fillStyle = THEME.textPrimary;
    ctx.textAlign = 'center';
    ctx.fillText(truncateString(node.title, 18), cx, cy + 24);
  }

  /**
   * Wire Canvas Mouse and Touch Interactions (Hover, Click, Double-Click, Drag).
   */
  function setupEventListeners() {
    const canvas = state.canvas;
    if (!canvas) return;

    window.addEventListener('resize', debounce(resizeCanvas, 100));

    // Mousemove: Hit-test hover & drag
    canvas.addEventListener('mousemove', (e) => {
      const pos = getMousePos(e);

      if (state.draggedNode) {
        state.hasDragged = true;
        state.draggedNode.fx = pos.x;
        state.draggedNode.fy = pos.y;
        state.draggedNode.x = pos.x;
        state.draggedNode.y = pos.y;

        // Reheat simulation smoothly during drag
        if (state.simulation) {
          state.simulation.reheat(0.12);
        }
        draw();
        return;
      }

      // Hit-test nodes for hover
      const hovered = findNodeAt(pos.x, pos.y);
      if (hovered !== state.hoveredNode) {
        state.hoveredNode = hovered;
        canvas.style.cursor = hovered ? 'pointer' : 'default';
        draw();
      }
    });

    // Mousedown: Initiate drag or selection
    canvas.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return; // Left click only
      const pos = getMousePos(e);
      const clicked = findNodeAt(pos.x, pos.y);

      if (clicked) {
        state.draggedNode = clicked;
        state.hasDragged = false;
        state.dragStartPos = { x: pos.x, y: pos.y };
        clicked.fx = clicked.x;
        clicked.fy = clicked.y;
      }
    });

    // Mouseup: Finalize click or drag
    window.addEventListener('mouseup', (e) => {
      if (state.draggedNode) {
        const node = state.draggedNode;
        state.draggedNode = null;

        // If not dragged beyond threshold, treat as click
        if (!state.hasDragged) {
          node.fx = null;
          node.fy = null;
          selectNode(node);
        } else {
          // Unpin node after dragging and let simulation cool down
          node.fx = null;
          node.fy = null;
          if (state.simulation) state.simulation.reheat(0.08);
        }
        draw();
      }
    });

    // Double-Click: Re-center graph on node
    canvas.addEventListener('dblclick', (e) => {
      const pos = getMousePos(e);
      const clicked = findNodeAt(pos.x, pos.y);
      if (clicked) {
        recenterOnNode(clicked.id);
      }
    });

    // Mouseleave: Clear hover
    canvas.addEventListener('mouseleave', () => {
      if (!state.draggedNode && state.hoveredNode) {
        state.hoveredNode = null;
        canvas.style.cursor = 'default';
        draw();
      }
    });
  }

  /**
   * Calculate local canvas coordinates from client event.
   */
  function getMousePos(e) {
    const rect = state.canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  /**
   * Find node under coordinates.
   */
  function findNodeAt(x, y) {
    const nodes = state.nodes;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      const dx = n.x - x;
      const dy = n.y - y;
      const hitRadius = Math.max(10, n.radius + 4);
      if (dx * dx + dy * dy <= hitRadius * hitRadius) {
        return n;
      }
    }
    return null;
  }

  function truncateString(str, maxLen) {
    if (!str) return '';
    return str.length > maxLen ? `${str.slice(0, maxLen - 1)}…` : str;
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text || '';
    return div.innerHTML;
  }

  function debounce(fn, ms) {
    let t;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn.apply(this, args), ms);
    };
  }

  // Auto-boot if canvas is already present
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => init());
  } else {
    init();
  }
})();
