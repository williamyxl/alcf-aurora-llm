# ChemGraph PRs — push & open guide (Phase 1)

Two focused, independent branches, each 1 commit off `main`, ruff-clean, full CI gate green
(aurora: 476 passed / 29 skipped; calc-fix: 465 passed / 29 skipped). Open as **two separate PRs**.

Repo: `/lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph` (origin = `argonne-lcf/ChemGraph`).
This node has no GitHub auth (`gh`/token), so push from your account/fork.

Portable patches (if you prefer applying elsewhere) are in
`chemgraph-integration/patches/*.patch` — apply with `git am <file>.patch`.

---

## CI gate (already run here; rerun on your machine to confirm)
The venv on this node needs the conda libstdc++ on the path for `sqlite3`:
```bash
CENV=/lus/flare/projects/MatSciAI/xiaoliyan/software/conda/envs/aurora-llm
V=/lus/flare/projects/MatSciAI/xiaoliyan/software/venvs/chemgraph
cd /lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph
"$V/bin/ruff" check .
LD_LIBRARY_PATH="$CENV/lib" "$V/bin/pytest" tests/ -k "not tblite" -q
```
(On a normal dev box: `ruff check .` and `pytest tests/ -k "not tblite"`.)

---

## Option A — push branches to your fork, then open PRs

```bash
cd /lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128

# add your fork once (replace <you>)
git remote add fork https://github.com/<you>/ChemGraph.git

# push both branches
git push fork feature/aurora-inference-provider
git push fork fix/calculator-type-error-message
```
Then open two PRs on GitHub (base `argonne-lcf/ChemGraph:main`, compare your fork branch), using the
titles/descriptions below. Or with `gh` installed:
```bash
gh pr create --repo argonne-lcf/ChemGraph --base main \
  --head <you>:feature/aurora-inference-provider \
  --title "Add first-class Aurora on-node inference provider (aurora:)" \
  --body-file chemgraph-integration/pr_body_aurora.md
gh pr create --repo argonne-lcf/ChemGraph --base main \
  --head <you>:fix/calculator-type-error-message \
  --title "Improve invalid calculator_type error to list accepted field values" \
  --body-file chemgraph-integration/pr_body_calc.md
```

## Option B — apply patches on another checkout
```bash
git checkout main && git checkout -b feature/aurora-inference-provider
git am /path/to/0001-Add-first-class-Aurora-on-node-inference-provider-au.patch
# (repeat on a fresh branch for the calc-fix patch)
```

---

## PR 1 — title
`Add first-class Aurora on-node inference provider (aurora:)`

(body: `chemgraph-integration/pr_body_aurora.md`)

## PR 2 — title
`Improve invalid calculator_type error to list accepted field values`

(body: `chemgraph-integration/pr_body_calc.md`)

Note: PR 2 is independent and can merge first; PR 1 does not depend on it (the live demo used both, but
each stands alone). Do not push `test/aurora-phase1-verify` (local merge for testing only).
