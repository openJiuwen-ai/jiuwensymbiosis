# Reference

> This directory holds Reference pages: lookup material where code is the source of truth for contracts,
> parameters and defaults. See the [English documentation index](../README.md) for every page and
> [How-to guides](../how-to/README.md) for procedures.

## Pick a page by question

| What you need | Page |
|---|---|
| Capability strings and action-contract fields | [Robot Environment, Capability, and Tool API Reference](robot-api.md) |
| Which files and protocols an adapter implements | [Robot Adapter Reference](adapter-reference.md) |
| Agent, session and public export signatures | [Agent and Framework API Reference](framework-api.md) |
| Available command-line entry points | [Command-Line Reference](cli.md) |
| Configuration keys and defaults | [Complete Agent Configuration Reference](agent-config.md), [Agent Configuration Examples](agent-config-example.md) |
| Whether a capability exists and which adapters support it | [JiuwenSymbiosis Feature Matrix](feature-matrix.md) |
| Trace events, replay and offline analysis | [Execution Tracing Reference](tracing.md), [Trace Feedback Reference](trace-feedback.md) |
| Piper coordinates and safety bounds | [Piper Coordinates, Safety Bounds, and Migration](piper-coordinates.md) |

## Maintenance

- Keep this directory factual and lookup-oriented (fields, defaults, error codes); put procedures and teaching in tutorial / how-to.
- When a contract changes, update both language versions in the same pull request and re-check `feature-matrix.md`.
- Filenames are kebab-case with at most four words; a page carries at most 20 headings (`make docs-check` enforces both).
