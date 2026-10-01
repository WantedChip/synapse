# Synapse

> A Git-Mediated, Multi-Agent Memory Sidecar for Obsidian

[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#)
[![MCP Protocol](https://img.shields.io/badge/MCP-1.0-orange.svg)](#)

---

## Overview

Synapse is a local-first Model Context Protocol (MCP) server that transforms an Obsidian vault into a read/write, multi-agent, graph-aware memory layer. In Synapse, every AI agent write is staged on an isolated git branch as a reviewable commit instead of a silent mutation, and retrieval leverages the vault's real link graph alongside semantic vector embeddings and lexical search.

Unlike traditional memory plugins that treat notes as flat text or grant unvetted write access directly to your knowledge base, Synapse introduces structured note capture with provenance, branch-per-session concurrency resolution, and interactive side-by-side diff review. Agents can propose notes, update existing documents, and navigate topological wikilinks—while you remain permanently in the merge loop.

| Feature / Gap | Typical Memory Systems | Synapse |
|---|---|---|
| **Write Path** | Read-only retrieval or direct overwrite | Agents propose writes with provenance metadata |
| **Conflict Resolution** | Last-write-wins or write locks | Branch-per-session git worktree; reviewed merges |
| **Graph Intelligence** | Flat metadata tags or external DBs | Real wikilink & backlink graph traversal and re-ranking |
| **Human Curation** | Uncontrolled background mutations | High-contrast visual review cockpit before merging |

---

## License

This project is licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) file for details.
