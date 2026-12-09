# CLAUDE.md, working instructions for engram

These instructions apply to any model working in this repo. Read this file
before starting a task. It holds process and invariants only: **no status.**
Status goes stale, and a stale instruction file is worse than none. Where the
code is: `CHANGELOG.md`. What has actually been measured: `VALIDATION.md`.

## Read before you change anything

1. **`DESIGN.md`, before any non-trivial task.** Do not reinvent a decision
   that is already made there. If it is unclear or self-contradictory, **ask
   rather than guess**.
2. `DATA_FLOW.md` for how a memory moves through the system.
3. `VALIDATION.md` before touching any number that appears in the README, the
   docs, or a release note. See invariant 2, which is the one this project has
   paid for most.

## What engram is

An embeddable cognitive memory layer for AI agents. The "SQLite of agent
memory": a single-file, local-first store modelling episodic and semantic
memory with temporal validity, importance decay, spreading-activation retrieval
and provenance tracking. Procedural memory is not part of it: the store has no
such layer and `remember(kind="procedural")` is refused (invariant 15).

## Stack

- Python 3.11+, packaged with hatchling (PEP 621, `pyproject.toml`)
- SQLite plus the `sqlite-vec` extension, one file per store
- Embeddings via `fastembed` (ONNX, local, no heavy dependencies)
- Reflection LLM pluggable (Anthropic, OpenAI, Ollama), never required to write
- ruff for lint and format, mypy `--strict` for types, pytest for tests

## The working loop

1. **Plan first** for anything touching multiple modules or making an
   architectural or dependency decision. Write the plan, get the user's
   agreement, then implement. Small single-file fixes can skip it.
2. Implement one logical increment. Match surrounding style; comment only where
   the *why* is non-obvious.
3. Run every gate below. All must pass before you call anything done.
4. Commit small, one logical change, Conventional Commits. End the message with
   the standard co-author trailer naming the model that actually did the work.
5. Open a PR with `gh`, wait for CI to be green.
6. **Ask the user before merging.** Do not self-merge.

## Gates

```sh
ruff check .
ruff format --check .
mypy engram
pytest
./scripts/no-network-at-write.sh
./scripts/readme-numbers.sh
./scripts/local-first.sh
./scripts/features-are-bound.sh
./scripts/docs-match-code.sh
./scripts/no-reader-leaves-a-pipe-early.sh  # invariant 16
./scripts/gates-have-teeth.sh   # invariant 9; needs a clean tree and the package installed
```

CI additionally runs the encryption suite on its own
(`pytest tests/test_encryption.py -v`) and `pip-audit`. Note `ruff format
--check`, not `ruff format`: CI checks formatting rather than applying it, so a
local run that reformats and then passes is not the same signal.

## Hard invariants

Each one carries how it is held today. Use `(gate: ...)`, `(test: ...)`,
`(partly gated: ...)` or `(not enforced)`, and use the weakest one that is
true. An invariant with no check, written as though it had one, is worse than
an absent invariant.

1. **No network call at write time.** Storing a memory is local, always. Only
   `reflect()` may reach an external LLM, and only when the caller asks for it.
   A provider SDK imported at module level would make an optional capability a
   hard requirement and put a network dependency behind an import.
   *(gate: `scripts/no-network-at-write.sh`)*
2. **Every number this project publishes is one somebody measured, and the
   command that measured it is written down next to it.** A number in a README
   is a claim with no owner. This is the invariant engram has paid for most:
   2.4.1 exists only because the headline table still described the previous
   blend weights one release after they stopped being the default, and nobody
   could have caught that from the table alone. If you change a default, a
   weight, or an algorithm, **the numbers describing it are part of the same
   change**, not a follow-up. *(gate: `scripts/readme-numbers.sh`)*
3. **Recall is measured on the full public benchmark, not on a fixture we
   wrote.** A benchmark we author ourselves measures agreement with our own
   assumptions. Where a metric is knowingly an upper or lower bound, say so
   next to it rather than rounding the caveat away. *(not enforced)*
4. **Local-first is a constraint, not a preference.** A single file you can
   copy, with no service to run. A dependency that needs a running server
   breaks the one sentence that describes this project. The embedding model is
   the one exception and it is bounded: `fastembed` fetches it once, on first
   use, and never again. After that a full write-and-recall cycle opens no
   socket, and the size of that one fetch is published.
   *(gate: `scripts/local-first.sh`)*
5. **No global state.** Pass the `Engram` instance explicitly. Two stores in
   one process must not be able to see each other.
   *(test: `test_pool_isolates_different_agents`,
   `test_recall_does_not_see_other_agents_episodes`,
   `test_episode_count_scoped_per_agent`, and the rest of
   `tests/test_multiagent.py`, which is the observable form of this claim)*
6. **Public APIs are strictly typed and `mypy --strict` passes.**
   *(gate: `mypy engram` in CI and in the gate list above)*
7. **One module, one concern.** No grab-bag files. *(not enforced)*
8. **Every new function gets a test.** A process rule, not a property of the
   code: nothing can tell a function that should have had a test from one that
   should not. *(not enforced, and not enforceable)*

9. **A check must be able to tell "did not fail" from "did not run", and every
   gate here has been made to fail on purpose to prove it can.** All three
   gates above already refuse when their subject is absent: the recall sweep
   missing, the suite reporting no test count, the embedder failing to warm.
   Every one of those sentences was true, was established by hand once in the
   session that wrote the script, and nothing re-ran them.

   Two of the three were then observed doing it for real, on 2026-08-09, on a
   machine with no `pytest` and no `rfc8785`. They said they had measured
   nothing rather than passing quietly, which is the whole property, seen
   working on a genuine environment fault rather than on a planted one. The
   harness now refuses to start in that state for the same reason: it cannot
   tell a toothless gate from an unequipped machine.
   *(gate: `scripts/gates-have-teeth.sh`, 17 cases: nine real faults the gates
   must catch, three non-faults they must not, and five subjects taken away
   entirely. The non-fault cases are the ones worth keeping: an import INSIDE a
   function is exactly what invariant 1 allows, a reworded scenario title is
   exactly what invariant 12 allows, and a gate that fired on either would be
   deleted by whoever is unblocking CI.)*

   **What it does not cover.** It cannot test itself. It proves each gate
   catches the faults named in it, not every fault of that kind. It found no
   hole in any of the three.

10. **`compress()`'s `episodes_removed` counts only episodes it actually
    deleted, never the candidates it merely selected.** A candidate can be
    gone by the time the delete call runs, for example a `forget()` racing
    `compress()` between candidate selection and deletion; `store.py`'s
    `delete_episode` returns `False` in that case. Confirmed 2026-09-16: the
    count was incrementing once per candidate regardless of the return
    value, so a caller reading `CompressionRun.episodes_removed` saw a
    number larger than what was actually erased; the `memory_forgotten`
    events were built from the deleted ids and were right all along. *(test:
    `tests/test_compress.py::test_compress_removed_count_excludes_already_deleted_candidates`)*

11. **Every observation records where it came from, and recall, `why()` and the
    adapters return it.** The source is one of `user`, `tool` or `external`. A
    write that names none is `external`; rows written before the column existed
    read as `unknown`, never `user`. A fact reports the least trusted source among
    the episodes it was extracted from. Provenance does not change ranking or
    scores. *(test: `tests/test_provenance.py`; the ranking half is
    `test_recall_matches_the_golden_captured_before_the_change`)*

12. **Over MCP, nothing a tool call says decides whose memory it reaches or how
    far it is trusted.** The caller is a model, and a model can be steered by
    what it read. So: the scope is the identity the server is started with,
    and a call naming another agent is refused, never served; the server sets
    each write's provenance (`--provenance`, `external` by default) and a
    caller may only lower it, never claim `user`; once the session has read
    untrusted content (a recalled memory that is not the user's own, content
    the caller labels `tool` or `external`, `read_untrusted`, or
    `--session-untrusted`) every later write is stored quarantined, never as
    `user`, and every read returns the mark; a fact is visible to other agents
    only when shared at write time (the MCP default is private) and only its
    writer, or an unscoped instance, can delete it; and a row written before
    these existed reads as the least trusted (quarantined, provenance
    `unknown`, an old fact visible to all and deletable by no agent) without
    being rewritten. *(test: `tests/test_memory_scope.py`, one test per
    scenario in `features/memory-scope-and-provenance.feature`; gate:
    `scripts/features-are-bound.sh` holds the binding, not the behaviour)*

13. **A person's own fact is never displaced by a write with a lower
    provenance.** A fact is the person's own when its provenance is `user` and it
    was not written quarantined (`models.is_human`, the test `is_untrusted`
    already applies, read the other way). A reflection pass whose extraction is
    not the person's own does not close it, and neither does `refute_fact`. A
    fact asserted beside it is recorded and reported, never swapped in. Where it
    holds, the attempt stays visible as a `contradiction_found` event naming both
    facts (the existing event, with its existing two data keys), the pair is listed
    by `contradictions()`, and the reflection run does not count it as resolved.
    Between two facts that are both the person's own, recency decides, as before;
    nothing else about ranking or recall changed. A fact stamps its provenance
    when written (`facts.provenance`), so the protection outlives the episodes it
    came from, and `assert_fact`'s free-text `source` lends no trust.
    *(test: `tests/test_human_priority.py`, one test per scenario in
    `features/human-priority-and-refutation.feature`; gate:
    `scripts/features-are-bound.sh` holds the binding, not the behaviour)*

14. **Refuting a fact closes it and marks what rests on it; nothing is erased.**
    `refute_fact` sets `valid_to` and `superseded_at` and records `refuted_by`, so
    `timeline()` and `as_of` keep what was believed before. Facts derived from it
    (named in `derived_from`), at any depth and across agents, private ones
    included, carry its id in `undermined_by` and stay active, because one may
    stand on other grounds. A fact asserted on a refuted premise starts marked.
    Refuting twice changes nothing. The schema step is generation 2 of
    `PRAGMA user_version` and is idempotent: three nullable columns, no row
    rewritten, an older row reads as no recorded provenance, not refuted, not
    marked. *(test: `tests/test_refutation.py` and
    `tests/test_fact_trust_storage.py`, bound by the same feature file)*

15. **The documents say what the code does about procedural memory: nothing.**
    The store implements episodic and semantic memory; `kind="procedural"` is
    refused, and `_VALID_KINDS`, which the error for an unknown kind lists, does
    not offer it (test: `test_unknown_kind_error_offers_only_kinds_that_are_stored`). No document claims otherwise, and none may name procedural memory
    except to say it is not built. *(gate: `scripts/docs-match-code.sh`, which
    holds the number of mentions per document and the refusal in
    `engram/mcp_server.py`, teeth in `scripts/gates-have-teeth.sh`)*
16. **A check says what the text holds, not which of a writer and its reader finished first.** `@claude 2026-11-06`, carried from stack-k8s#226 and stack-single#167; it records no decision of the owner. Under `set -o pipefail` a pipe into `grep -q` reports the writer too: grep leaves at its first match, a writer with more to write takes SIGPIPE, the pipeline returns 141, and a line that is there reads as missing. In the negative form, `if ... | grep -q bad`, the 141 reads as clean and a refused line passes. The rate follows the load on the machine. Here the one place was `scripts/gates-have-teeth.sh`, which reads a gate's output to judge a failure, so no gate here carried it; this one is carried so the next check written here does not bring the construct in. Every such pipe in live shell code here moved, 1 in one file: to a here-string, `grep -q x <<<"$text"`, or to a pipe into `grep -c x >/dev/null`.
    *(gate: `scripts/no-reader-leaves-a-pipe-early.sh`: a control that breaks a real pipe, known lines through the reader, then every tracked shell file and workflow `run:` step masked down to live code. It refuses to report OK on no shell file, no pipe, no step or a file it lost its place in. Eighteen cases in `scripts/gates-have-teeth.sh`. Not held: `| head`, the same race, which here takes a few lines from a writer of a few lines.)*

17. **A fresh copy of a source is not a fresh fact.** A document carries an
    owner, the date it was verified and the date that verification ends, all
    three or none, and the SHA-256 of the content that was verified. Recall
    leaves out a document whose verification has ended unless
    `include_expired=True`, in every mode, and still fills `k` with documents
    that hold. Every result carries `freshness` (`verified`, `unverified`,
    `changed`, `expired`) and `taint_labels`: empty only for `verified`, else
    `["unclassified"]`, the word tokenfuse's agent firewall and agent-passport's
    taint events already use for a source nobody vouched for, never a new one.
    A copy of a known source inherits its newest verification with the hash, so
    the same content stays verified and different content reads `changed`. A
    broken, forged or future-dated record fails closed to `unverified` or
    `changed`, never `verified`. The MCP `remember` tool takes no verification
    field. Rows written before the fields read as unverified and never expire,
    so ranking and every published number are unchanged. The schema step is
    generation 3 of `PRAGMA user_version`: five nullable episode columns and two
    indexes, no row rewritten.
    *(test: `tests/test_source_freshness.py`, one test per scenario in
    `features/source-freshness.feature`; gate: `scripts/features-are-bound.sh`
    holds the binding, not the behaviour; the ranking half is
    `test_recall_matches_the_golden_captured_before_the_change`)*

## Decisions that have no gate yet

This list is debt, and it is here to stay visible rather than to be tidy.

**Held by this file alone: invariants 3 and 7.**

**The coverage figure in the README is a snapshot, not a gated number.**
`scripts/readme-numbers.sh` holds the test count, the recall table and the
version and deliberately not the coverage percentage: recomputing it means
the whole suite under coverage, 50 to 70 s, inside a gate that runs on every
push. CI prints the fresh TOTAL on every run; the README states the last one
measured with its command. Invariant 2's "(gate: scripts/readme-numbers.sh)"
covers every other number the README states, not this one.

A correction: invariant 5 was listed here and is in fact covered by the whole
of `tests/test_multiagent.py`, which is the observable form of "two stores in
one process must not see each other". The claim was made by reading the code
and never opening the suite. Set a marker from evidence, both ways: before
writing `(not enforced)`, grep the suite; before writing `(test: ...)`, open
the test and check it asserts what the invariant claims.

Invariant 8, "every new function gets a test", is a process rule rather than a
property of the code. Its marker says `(not enforced, and not enforceable)`, and
that is the whole of it: review is where it is asked, and nothing holds it.

Invariant 2 now has `scripts/readme-numbers.sh`, which recomputes the recall
table from the committed per-question records, sums the corpus size from the
same file, takes the test count from the suite, and requires the version to
agree across `pyproject.toml`, `engram/__init__.py` and the README badge.

It was written against the unfixed repository and found two real defects on the
first run: the README claimed 424 tests where the suite collects 466, and
`engram/__init__.py` reported `2.2.1` while `pyproject.toml` declared `2.4.1`,
so an installed package was lying about its own version two releases running.

It also reproduces the failure that 2.4.1 exists to fix. Change the declared
default weights in the README without touching the table and it names all four
numbers that moved. That is the exact bug nobody could catch from the table
alone.

**One thing it got wrong, worth keeping.** The test count depends on the
environment: `tests/test_encryption.py` skips at module level without
`sqlcipher3`, so its 7 tests are not collected at all. The first version
compared a measured environment to a single fixed number and failed in CI on
the very run that first wired it into a workflow, in the one job that installs
the encryption extra. The README now states both counts and the check asks which
environment it is in. Anything that measures the environment must either be
environment-independent or know what it is running on.

What it does NOT check: whether the committed records are themselves a true
measurement. It checks that the published numbers agree with the evidence in
the repo, not that the evidence is right. Re-running the benchmark is a
six-hour pass and stays a deliberate act.

Invariant 4 now has `scripts/local-first.sh`, and writing it changed the
invariant. The old wording said an embedding path requiring a network round
trip breaks the project. Run with a cold cache and the network blocked,
`observe()` fails: `fastembed` fetches the ONNX model on first use. So the
invariant as written was violated by the default install, on every fresh
machine, and had been since the embedder was chosen. The README already said so
plainly in its Requirements line; the invariant had simply never caught up with
it. Rather than pretend, invariant 4 now states the promise that is actually
kept: one fetch, then never again.

**It found a second, user-facing defect on its first run.** The README said the
first-use download is ~23 MB. It is 64.1 MB, effectively all of it
`model_optimized.onnx`. That sentence is the first thing a stranger reads about
what installing costs them, and it was understating by nearly three times.

The check holds three things: the default dependency list is an allow-list of
three local packages, so a new runtime dependency has to be argued for rather
than merely fail to match a denylist somebody wrote in 2026; a full
observe-and-recall cycle opens zero sockets once the model is present, verified
by making socket creation raise rather than by watching traffic, so a call that
would have connected fails loudly instead of passing on a machine with no
route; and the published download size matches the bytes on disk.

It runs in CI rather than in a hook, deliberately. Parts two and three need the
model, and on a cold machine that is a 64 MB fetch. CI is the machine that can
afford it, and it says out loud when it is downloading rather than appearing to
do nothing for a minute.

Two of the five break tests initially reported nothing, and both times the
mutation had not landed: `dependencies = [` is followed by comment lines, and
`def observe(` has a multi-line signature. A mutation that did not apply looks
exactly like a check that passed. Verify the break is in the file before
believing the verdict.

Invariants 3, 7 and 8 are judgement.

## Standing rule

An approved architecture decision is **not finished** until it is two things: a
numbered invariant in this file, and a gate in a script or a test if it can be
checked structurally. Until then it is a document, and documents do not stop
code.

When the user approves a decision, add it here in the same session.

## Approved decisions

- `@decided 2026-10-13`: Engram records where each memory came from and returns
  it, so an agent framework can treat untrusted memory as untrusted context.
  Approved as the one on-disk schema change this needs: an additive nullable
  column, `episodes.provenance`. No default, weight or retrieval algorithm changed.
  Invariant 11 holds it.
- `@decided 2026-10-17`: close the agent-security findings of the 2026-10-17
  review on the hybrid architecture (identity from vouchryx, key custody and the
  record witness off the request path). For engram, finding F-007: the MCP
  server's configured identity is the scope, the server sets provenance and a
  caller may only lower it, writes after an untrusted read are quarantined and
  the mark is returned, facts are private unless shared at write time and
  deleted only by their writer, and existing stores migrate with no row lost.
  The schema change this needs: four additive nullable columns,
  `episodes.quarantined`, `facts.agent_id`, `facts.shared`, `facts.quarantined`.
  No weight or retrieval algorithm changed; two MCP defaults did (provenance is
  `external` unless configured, a fact is private unless shared). Invariant 12
  holds it.
- `@decided 2026-11-04`: memory integrity. A fact that traces to the person's own
  words is not displaced by anything a model writes, and the attempt stays visible
  as a `contradiction_found` instead of a quiet replacement; a fact can be refuted,
  which closes it without erasing it and marks what was derived from it; and the
  documents stop describing procedural memory, which the store has never had. It
  rests on the provenance engram already records, adds no trust system, and changes
  no default, weight or retrieval algorithm. The schema change: three additive
  nullable columns on `facts` (`provenance`, `refuted_by`, `undermined_by`), schema
  generation 2. No new event type. Invariants 13, 14 and 15 hold it.
- `@decided 2026-12-09`: source freshness, part of the agreed no-spend service
  changes ahead of the cloud agent runs (item Z13 of the run plan). An index that
  refreshes itself makes a stale or planted page a "fresh copy" for every agent,
  so each document gets an owner, a verification date and an expiry; recall drops
  what expired unless asked and marks it then; anything unverified or changed
  since verification comes back with the existing `unclassified` taint label so
  the agent gates can treat it as untrusted. The schema change: five additive
  nullable columns on `episodes` (`source`, `owner`, `verified_at`,
  `valid_until`, `verified_sha256`) and two indexes, schema generation 3. One
  recall default changed (expired documents are left out); no weight or ranking
  algorithm did, and a store without expiry dates returns what it returned.
  Invariant 17 holds it.

## Escalate, do not push through

Stop and tell the user, then wait, when a task hits any of these:

- Any change to a default, a weight, or a retrieval algorithm, because the
  published numbers move with it (invariant 2).
- Any change to the on-disk schema or the storage format.
- Adding a runtime dependency.
- Cutting a release or publishing to PyPI.

Routine work: tests, docs, new deterministic helpers, refactors that keep the
public API and every published number identical.

## Known pitfalls

- **`core.fileMode` is `false` in this repo, so git does not record an
  executable bit.** `chmod +x` succeeds on disk, git ignores it, and a new
  script lands as `100644`. Anyone who clones then gets permission denied,
  which for a gate means it silently does not run. Add executables with
  `git update-index --chmod=+x <path>`. This bit
  `scripts/no-network-at-write.sh` on the commit that introduced it.

## Style

Be critical, not sycophantic. If a proposal contradicts `DESIGN.md`, breaks an
invariant, or has a subtle bug, push back and explain the trade-off honestly.
Brevity over fluff. No emoji in code or commits.

## Conventions

- **No long dashes** anywhere: not in code comments, docs, commit messages, or
  PR bodies. Use a comma, a colon, parentheses, or a short hyphen.
- Nothing paid or metered gets enabled without telling the user first and
  getting agreement. In this repo that specifically includes any benchmark run
  that calls a priced provider.
- Do not delete or revoke keys, tokens, or certificates on your own initiative.

## Coverage floor

Total test coverage measured in CI may not fall below the number in `.coverage-floor`, and that number may only rise: it was set to the first CI measurement minus one point, and is raised when coverage rises. The goal is 90% (the `# target:` line in that file); the floor is raised towards it, and the job summary prints the total, the slack above the floor and the gap to the target. *(gate: `scripts/coverage-floor.sh check` and `ratchet` in CI; teeth cases in `scripts/gates-have-teeth.sh`)*
