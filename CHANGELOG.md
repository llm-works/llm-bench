# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Core data types: ChatMessage, ToolCall, ToolDefinition, GenerationParams, GenerationResult,
  SampleResult, ScoreResult, BenchmarkCategory
- Runtime layer: protocol + OpenAI SDK runtime with auto-detection of model ID from `/v1/models`
- Scorer framework: protocol, registry, tool_call scorer (partial credit, case-insensitive matching)
- Benchmark loader: YAML-based test case loading with auto-discovery by category directory
- Single-turn executor: async execution with concurrency, warmup, retry, and latency stats
  (p50/p90/p95/p99)
- Storage layer: protocol + JSON file backend
- CLI: appinfra-based with `run` command, rich table output
- Entry point: `./llm-bench.py` for direct invocation
- 5 initial tool_calling benchmark cases (simple args, multi-arg, tool selection, nested objects,
  no-tool-needed)
- Configuration: `etc/bench.yaml` (generation defaults), `etc/infra.yaml` (logging)
- Unit tests for types, loader, scorers, executor (mock runtime), and storage

[Unreleased]: https://github.com/llm-works/llm-bench/compare/HEAD
