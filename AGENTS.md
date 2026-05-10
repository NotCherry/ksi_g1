Would an agent likely miss this without help? Yes — Do not rely on memory; provide explicit guidance for future sessions.
Would an agent likely miss this without help? Yes — Start with highest-signal sources (README*, root manifests, workspace config, lockfiles).
Would an agent likely miss this without help? Yes — Inspect build, test, lint, formatter, typecheck, and codegen config to know required steps and order.
Would an agent likely miss this without help? Yes — Review CI workflows and pre-commit hooks to mirror enforced checks.
Would an agent likely miss this without help? Yes — Check opencode.json for per-project agent rules/instructions.
Would an agent likely miss this without help? Yes — Identify the real app entrypoints and major package boundaries by reading representative files.
Would an agent likely miss this without help? Yes — Prefer executable sources of truth over prose; verify docs against config/scripts.
Would an agent likely miss this without help? Yes — If architecture remains unclear, inspect a small number of representative code files to find wiring.
Would an agent likely miss this without help? Yes — Use parallel exploration (2-5 agents) for high-signal searches; do not duplicate work.
Would an agent likely miss this without help? Yes — Use direct tools (rg, sg, ast-grep, LSP) for precise queries; avoid guesswork.
Would an agent likely miss this without help? Yes — Document repo-owned major dirs and real entrypoints; note ownership.
Would an agent likely miss this without help? Yes — Capture repo-specific quirks: generated code, migrations, codegen, env loading, dev servers, infra flows.
Would an agent likely miss this without help? Yes — Clarify testing quirks: fixtures, integration prerequisites, snapshots, flaky tests, and how to run them.
Would an agent likely miss this without help? Yes — Always trace commands from package.json scripts or Makefiles; include exact steps when possible.
Would an agent likely miss this without help? Yes — Keep guidance aligned with existing instruction sources (AGENTS.md, CLAUDE.md, .cursor/rules, .github/instructions).
Would an agent likely miss this without help? Yes — For monorepos, note multi-package boundaries and the real app entrypoints.
Would an agent likely miss this without help? Yes — Enforce security basics: no hardcoded secrets, environment-driven configs, secret rotation.
Would an agent likely miss this without help? Yes — Document commit guidelines (Conventional Commits), PR flow, and how to run verify steps before PR.
