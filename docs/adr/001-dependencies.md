# ADR-001: what may come from outside

- **Status:** accepted, 16 December 2026
- **Roadmap item:** 0.1

## Context

TORmer began with one rule: build everything by hand and use no outside tools. The roadmap brings in development
tools, a second training backend, comparisons with other systems and data from public databases. Without a clear
line, the project would drift into an ordinary stack and lose the thing it demonstrates: a working system whose every
part was written and can be read here.

## Decision

1. **The part that answers questions uses only Python's standard library.** That is everything in `src/tormer/`:
   knowledge, graph, reasoning, language, search, model, training, engine and web page. The package declares no
   dependencies.
2. **Outside code is allowed only for these four purposes, and the package never imports it:**
   - development tools: ruff, mypy, pytest, GitHub Actions, and setuptools to install the package;
   - a second training backend (PyTorch, roadmap 2.1). It exports its weights to `out/model.json`, so the engine
     keeps answering in pure Python;
   - comparisons: baselines and outside models, in their own folder;
   - data imported offline: versioned snapshots, each with its source and licence recorded, converted into the
     format of `kb.py`.
3. **Every roadmap item says which side of this line it is on.**

## Consequences

- The path from a question to its answer can be read line by line, and it runs anywhere Python 3.12 or newer runs.
- Some work is slower than it would be with libraries. Training takes about 90 minutes in pure Python, which is why
  experiments with several seeds need the second backend.
- `pip` is needed once, for the editable install. It downloads only setuptools, to build the package.

## Alternatives considered

- **By hand, tools included** (no test framework, no CI): rejected. Tools around the code do not change what the
  system is.
- **A full modern stack in the core** (PyTorch at run time, FastAPI, Pydantic, RDF libraries): rejected. It would
  remove the property the project demonstrates. These stay possible as comparisons or optional adapters (roadmap
  1.4, 4.1, 5.5).
