# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.2.0] - 2026-12-29

### Added
- **Source freshness: a fresh copy of a source is not a fresh fact.** `observe()`, `ObserveInput` and `AsyncEngram.observe()` take `source`, `owner`, `verified_at` and `valid_until`; the last three go together or not at all. Engram stores the SHA-256 of the content that was verified. A copy of a known `source` written without a verification of its own inherits the source's newest one, hash included, so a refresh that brings the same content stays verified and one that brings different content reads as `changed`. `Engram.verify(episode_id, *, owner, valid_until, verified_at=None)` (and `AsyncEngram.verify`) verifies a document already in the store.
- **`SearchResult.freshness` and `SearchResult.taint_labels`.** Every recall result says whether it is `verified`, `unverified`, `changed` or `expired`, judged at `as_of` or now. `taint_labels` is empty for a verified document and `["unclassified"]` for anything else: the label the agent gates already use for a source nobody vouched for. The LangChain retriever and the LlamaIndex memory put both in their metadata; the MCP `recall` tool returns them with `source`, `owner`, `verified_at` and `valid_until`.
- Hostile input is refused at write and on import: a partial verification, dates that are text, numbers, booleans or plain dates, a verification dated in the future or an expiry not after it, and an owner or source that is empty, oversized or carries control characters. A record forged or broken in the file reads as `unverified` or `changed`, never `verified`, and never fails a recall.
- `features/source-freshness.feature`, 25 scenarios, each bound to a test in `tests/test_source_freshness.py`. CLAUDE.md invariant 17.

### Changed
- **`recall()` leaves out documents whose verification has ended**, in every mode, unless `include_expired=True` (also on `AsyncEngram.recall` and the MCP `recall` tool), and still returns `k` documents that hold. Documents without an expiry, which is every document written before this release, are never left out, so ranking, scores and the published recall numbers are unchanged; the golden recall test passes as it did.
- **Schema generation 3** (`PRAGMA user_version`): five nullable columns on `episodes` (`source`, `owner`, `verified_at`, `valid_until`, `verified_sha256`) and indexes on `source` and `valid_until`, added once, idempotent, no row rewritten. A row written before them reads as unverified. `export_json()` carries them and `import_json()` reads a document without them.

## [3.1.0] - 2026-11-04

### Added
- **A person's own fact is not displaced by a write with a lower provenance.** A fact whose provenance is `user` and that was not written quarantined (the same test `is_untrusted` applies, read the other way) is not closed by a reflection pass whose extraction is not the person's own, and not by `refute_fact`. The newer fact is recorded beside it, `contradictions()` lists the pair, and a `contradiction_found` event (the existing event, with its existing two data keys) names both. `reflect()` does not count such a conflict in `contradictions_resolved`, because nothing was resolved. `assert_fact()` still never closes anything and now emits the same event when its write is not the person's own and it conflicts with a fact that is. Between two facts that are both the person's own, the newer still wins. No weight, default or retrieval algorithm changed: no retrieval code was touched, and the golden recall test passes unchanged.
- **`Engram.refute_fact(fact_id, *, provenance, quarantined) → RefuteResult`** (and `AsyncEngram.refute_fact`). Declares a fact false without erasing it: the fact is closed (`valid_to` and `superseded_at` set, no `superseded_by`), so `timeline()` and `as_of` keep what was believed before, and `refuted_by` records who refuted it. Every fact derived from it, at any depth and across agents (a private fact of another agent included, not named in the result), is marked with its id in `undermined_by` and left active. Refuting twice changes nothing; the person's own fact can be refuted only by the person. Emits no event, since the shared event contract has no type for it.
- **`assert_fact(..., provenance=, derived_from=)`.** `provenance` declares `user`, `tool` or `external` (left out, the fact is stored as `unknown`, as `why()` has always said for it). `derived_from` names the facts this one rests on, each of which must exist and be visible; a fact asserted on a refuted premise starts out marked.
- `Fact` gains `provenance`, `refuted_by` and `undermined_by`; `why()` and the MCP `why` tool return `refuted_by` and `undermined_by`; `engram timeline` shows a refuted fact and a marked one. `RefuteResult` is exported.
- `scripts/docs-match-code.sh`, wired into `ci.yml` and `release.yml`, with four cases in `gates-have-teeth.sh` (two faults, one non-fault, one subject taken away), plus one for the binding gate over the new feature file.

### Changed
- **A fact stamps its provenance when it is written.** `reflect()` records the least trusted provenance of the episodes it extracted from; `assert_fact` records what it was told. `why()` combines that with the episodes still present, least trusted first, so a person's fact stays the person's after its source episodes are forgotten, compressed or pruned. A fact written before this release has none and is read off its episodes as before. `assert_fact`'s free-text `source` no longer lends the fact the trust of an episode whose id it happens to name.
- **Schema generation 2** (`PRAGMA user_version`): three nullable columns on `facts`, `provenance`, `refuted_by` and `undermined_by`, added once, idempotent, no row rewritten. A row written before them reads as no recorded provenance, not refuted and not marked. `export_json()` carries them and `import_json()` reads a document without them; a source outside `user`, `tool`, `external`, `unknown` is refused before anything is written. An older Engram that opens a migrated file ignores the new columns, so a refutation made here reads there as an ordinary closed fact.

### Fixed
- **The documents no longer say Engram stores procedural memory.** It never did: the store implements episodic and semantic memory and `remember(kind="procedural")` is refused. CLAUDE.md, README.md (alt text and the architecture diagram), SECURITY.md and DESIGN.md now say so, and the refusal's error message points at `docs/api-reference.md` instead of a report that is not in this repository. The `procedural` key in `stats` stays, always 0.

## [3.0.0] - 2026-10-18

### Breaking
- **A call over `engram-mcp` cannot reach another agent's memory.** A server is started as one agent (`--agent-id` or `ENGRAM_MCP_AGENT_ID`). An MCP tool call that names a different `agent_id` is refused with `PermissionError`, and nothing of that agent's is read or written. A server with no identity serves the whole file and refuses every named agent.
- **A caller cannot claim `provenance="user"`.** A write that says so is refused. A caller can only lower the provenance of a write, and the server's ceiling is `external` unless its operator sets `--provenance`. A client that passed `tool` is therefore recorded as `external` by default.
- **Facts are private unless shared.** Over MCP, `remember(kind="semantic")` keeps a fact private to the agent that wrote it unless the call passes `shared=true`. Another agent's `why()` and `timeline()` no longer return a private fact. The library's `assert_fact()` keeps its shared default.
- **`forget_fact()` on an agent-scoped instance deletes only that agent's facts.** Another agent's private fact raises `KeyError`, and another agent's shared fact raises `PermissionError`. This includes facts written before this release, which recorded no owner.

### Migration
- **A client that passed `agent_id` on each call.** Either leave `agent_id` out and start the server with no identity, which serves the whole file and warns on stderr, or start one `engram-mcp` per agent with `--agent-id` and point each agent's client at its own server.
- **A client that passed `provenance="user"` or `"tool"`.** Raise the ceiling on the server that client runs, with `--provenance user` or `--provenance tool` (or `ENGRAM_MCP_PROVENANCE`), and only if that client really relays what the user typed or what a tool returned. Otherwise its writes are stored as `external`.
- **A fact other agents must read.** Pass `shared=true` on `remember`.
- **Deleting a fact another agent wrote, or a fact written before this release.** Only the writer, or an instance started without an `agent_id`, can delete it.
- **Existing stores.** Open them as before. `migrate()` adds four nullable columns once and rewrites no row. Rows written before this release read as the least trusted: episodes as quarantined with provenance `unknown`, and facts as quarantined and visible to every agent. An older Engram that opens a migrated file ignores the new columns.

### Security
- **`engram-mcp` no longer takes the agent scope or the trust of a write from the tool
  call.** Before this, any MCP
  client could read or write another agent's memory by naming its `agent_id`, label any
  text `provenance="user"`, and delete any fact, since facts were shared by every agent
  and `forget` checked only the id. A memory planted by an injected page was recalled in
  every later session looking like the user's own.
  - **The scope is the server's identity.** `--agent-id` / `ENGRAM_MCP_AGENT_ID` is the
    one agent a server serves. A call naming another `agent_id` is refused with
    `PermissionError`; naming its own, or nothing, is served. A server started without an
    identity serves the whole file as one tenant, warns on stderr, and refuses any named
    agent. **Breaking** for a client that relied on per-call `agent_id` to read or write
    several agents through one server: run one
    server per agent, or an unscoped one for a whole-file view.
  - **The server sets provenance.** `--provenance` / `ENGRAM_MCP_PROVENANCE` (`user`,
    `tool` or `external`, default `external`) is the most a write can carry; a caller may
    lower it to `tool` or `external`, and `provenance="user"` is refused. **Breaking** for a
    client that passed `user` or `tool`: the server now records `external` unless its
    operator configures more.
  - **Quarantine.** A session turns untrusted when `recall` or `why` returns a memory that
    is not the user's own or is quarantined, when the caller writes content it labels
    `tool` or `external` or passes `read_untrusted=true`, or from the start with
    `--session-untrusted` / `ENGRAM_MCP_SESSION_UNTRUSTED`. Every later write is stored
    with `quarantined: true` and never as `user`; `recall`, `why`, the library's results
    and the adapters return the mark; `stats` reports the session state. `compress()`
    keeps the mark on a summary of quarantined episodes.
  - **Facts belong to their writer.** A fact records the agent that wrote it and whether
    it is shared. `remember(kind="semantic")` keeps a fact private unless `shared=true`;
    `assert_fact()` keeps its old default, `shared=True`. An agent-scoped instance no
    longer sees another agent's private facts in `why()`, `timeline()`,
    `contradictions()`, reflection or `export_json()`, and `forget_fact()` deletes only
    facts that instance wrote: another agent's private fact raises `KeyError`, its shared
    fact `PermissionError`. An unscoped instance can still delete any fact, and
    `forget_entity()` is unchanged.
  - **Storage change:** four nullable columns, `episodes.quarantined`, `facts.agent_id`,
    `facts.shared` and `facts.quarantined`, added by `migrate()` with no default; nothing
    is rewritten and no row is lost. A row written before them reads as the least
    trusted: an old episode as quarantined with provenance `unknown` (whatever it
    recorded, since any caller could claim any source then), an old fact as quarantined,
    visible to every agent and deletable only by an unscoped instance. `export_json()` and
    `import_json()` carry the new fields; an older export imports as old rows.
  Held by invariant 12 in CLAUDE.md, 14 scenarios in
  `features/memory-scope-and-provenance.feature` bound to tests by the new gate
  `scripts/features-are-bound.sh`. `@decided 2026-10-17` (see CLAUDE.md).

- **CI runs with a read-only token, and every GitHub Action is pinned to a commit.** Dependabot proposes Action updates weekly, and the Scorecard action is pinned to the commit its tag names.
- **A secret scan runs on every pull request and every push to `main`.** It calls the estate's reusable secretscan workflow, pinned to a commit.
- **`pip-audit` ignores the `nltk` advisories that have no upstream fix.** `nltk` comes in through the optional `llamaindex` extra.

- **`export_json()` is scoped to the calling instance's `agent_id`.** It was
  the read path 2.2.0 and 2.2.1 left open. `Engram(path="./team.engram",
  agent_id="coder").export_json("dump.json")` wrote every other agent's raw
  episode text into a plaintext file, while `get_episode()`, `recall()`,
  `forget()`, `prune_episodes()`, `decay()` and `get_neighbors()` had all been
  closed against exactly that, and the export path was never covered by a test
  that used a scoped instance at all.

  Episodes and edges carry an `agent_id` and are now filtered to it. Facts and
  entities are not, and that is the deliberate half: they have no `agent_id`
  column, 2.2.0 and 2.2.1 both record that they stay shared across the agents
  in one file, and every fact and entity read path is already cross-agent. An
  export that hid them would have turned a decision into a bug and hidden
  nothing, since the same instance can read them through `timeline()` and
  `contradictions()`. The rule the fix follows is narrower than "scope
  everything": an export must not carry more than the instance can already
  read. An unscoped instance still exports the whole store.
- **`backup()` refuses on an agent-scoped instance**, with a `ValueError`
  naming both alternatives. It copies the whole file through SQLite's online
  backup API, so unlike an export it cannot be filtered: the choice was
  between a copy that hands over every agent's data and a refusal. Proceeding
  with a warning was the other candidate and loses on the only question that
  matters here, because the file is delivered either way. Open the store
  without an `agent_id` to back up the file, or use `export_json()` for one
  agent's own data. This is a behaviour change for anyone who called
  `backup()` from a scoped instance; nothing in this repo did, and the CLI
  exposes no backup command.

  Not changed, and stated here rather than left to be rediscovered:
  `import_json()` keeps the `agent_id` recorded in the document instead of
  re-stamping rows with the importing instance's scope. That is what makes a
  migration preserve who wrote what, and 2.2.0 added edge `agent_id`
  round-tripping for the same reason, but it does mean a scoped instance can
  write rows outside its own scope from a hand-edited document, which the read
  side no longer permits. The asymmetry is known, not overlooked.

### Added
- **Provenance on every observation.** Each episode records where it came from:
  `user` (typed by the person), `tool` (returned by a tool) or `external` (anything
  else). `observe()`, `observe_many()` (via `ObserveInput.provenance`), `AsyncEngram.observe()`
  and the MCP `remember` tool take it; a write that names none is `external`, and any other
  value is refused. `recall()` results, the MCP `recall` and `why` outputs, and the LangChain
  and LlamaIndex adapters return it. A fact's `why()` reports the least trusted source among
  the episodes it was extracted from. `export_json()` and `import_json()` carry it.
  **Storage change:** one nullable column, `episodes.provenance`, added by `migrate()` with
  no default, so existing rows are not rewritten and read as `unknown`. A store written by
  this version still opens and reads unchanged in an older Engram, which ignores the column;
  rows that older Engram writes read as `unknown`. Retrieval ranking and scores are unchanged
  (a golden recall captured before the change is asserted in `tests/test_provenance.py`).
  Approved 2026-10-13 (`@decided`, see CLAUDE.md).
- **Vendored agent-passport's SPEC 1.0 `agent-event` contract.**
  agent-passport reached SPEC 1.0 on 2026-09-12 (tag `v1.0.0`, commit
  `b371329`). `tests/fixtures/agent-event.v1.0.schema.json` is that file byte
  for byte, sha256
  `ff07b5a00f14eb096b9e67c5bc650e87ce66a80ea98d3c191608d8f08de81fb8`. v1.0 is
  v0.3's shape with the version string changed, plus one widening: SPEC 3.3
  lets `agent_id` carry an optional `claimed:` subject prefix, so `maxLength`
  moves from 255 to 263 (the length of `claimed:`). Every other property and
  the `required` list are unchanged.

  **Engram keeps emitting v0.2.** SPEC 6.4.1 requires a consumer to accept
  event v0.1, v0.2 and v1.0 from 1.0 onward, and lets a producer move to a
  new version in its own release, on its own schedule. Nothing on the wire
  changes here.

  Two new tests hold this.
  `test_a_v1_0_stamped_event_engram_writes_validates_under_the_vendored_v1_0_contract`
  takes one real line this module wrote, validates it under v0.2 as before,
  then re-stamps only the `schema` field and validates the same line under
  v1.0, which is what makes the eventual move a one-constant edit rather than
  a reshape.
  `test_the_v1_0_contract_widens_only_the_subject_and_engram_never_writes_a_claimed_one`
  holds the two schemas equal everywhere except `agent_id` and `schema`,
  checks that a `claimed:agent://...` id validates under v1.0 and is refused
  under v0.2 (a consumer that has not decided what a claim means to it is
  entitled to refuse rather than guess), and proves behaviourally, by
  emitting a real event rather than reading the source, that engram's own
  emitter never writes a claimed subject.
- **A `release` job publishes signed, attested release assets on every tag.**
  `release.yml` already built the sdist and wheel and shipped them to PyPI
  over trusted publishing, which already attaches a PEP 740 attestation;
  nothing about that path changes. The new job, gated the same way the rest
  of the file is (`if: github.event_name != 'pull_request'`, so the
  pull-request run of this file still builds and still publishes nothing),
  takes the same `dist` artifact, writes a `SHA256SUMS` over the sdist and
  wheel, signs it keyless with Sigstore, attaches an SPDX and a CycloneDX
  SBOM, and attests build provenance for the set, then puts all of it on the
  tag's GitHub Release. Every tagged Release here has so far been created by
  hand with no assets attached, so the job looks for one before deciding
  whether to create it or upload into it, rather than assuming either state.
  The README's new "Verify a download" section is the reader-facing half of
  this.

- **Result keys, all additive.** `recall` and `why` return `quarantined`; `why()` on a fact also returns `agent_id` and `shared`; `remember` returns `quarantined` and `shared`; `stats` returns a `session` object that says whether the session has read untrusted content, and why.
- **`components.json` declares the three console scripts and the distribution name `pip install` uses.** The distribution is `engdbram`; the import is `engram`.
- **Repository gates and CI, no change to the package.** CI measures and prints statement coverage with no threshold. The OpenSSF Scorecard is published weekly. The fourth cross-language chain vector is pinned in the tests. `scripts/features-are-bound.sh` binds every feature scenario to a test. `scripts/gates-have-teeth.sh` now proves that each gate can still fail, refuses to judge a gate that is already failing, and applies its baseline to every case.

### Changed
- **The vendored `agent-event` v0.2 contract is agent-passport's file again,
  and it now carries `delegation_proof`.** agent-passport `7cd296c` added an
  optional `delegation_proof` object to the v0.2 and v0.3 envelopes (SPEC.md
  §5.2): `jti`, `jkt`, `iss` and `exp`, recording that an `on_behalf_of` chain
  was proved by an RFC 8693 token without carrying the token, since a
  delegation token is a live credential and an event stream is a replicated,
  hash-chained record. `tests/fixtures/agent-event.v0.2.schema.json` is that
  file byte for byte again, sha256
  `43328da3b3b782d8e9ae772cd05e2814fa34ba402ee20cda22bc0cacf65f3f40`.

  **Engram accepts a proof and cannot produce one.** `EventLog._envelope`
  writes a fixed set of keys and `on_behalf_of` is not among them, so there is
  no delegation chain here to prove and nothing to attach a proof to. The
  addition is optional, so every line this project has written is still valid
  under the newer contract and no emitted event changes shape; what changed is
  only what a consumer validating with this file will now accept from
  somebody else.

  `test_a_delegation_proof_is_accepted_but_engram_never_writes_one` holds both
  halves, and holds them in a form that can go red: it rejects a proof missing
  its `jkt` key binding, and a proof smuggling the token in beside it, both of
  which the previous copy of the schema accepted as unknown keys under the
  envelope's own `additionalProperties: true`. Validating a well-formed proof
  alone would have passed against either copy and proved nothing about the
  one that is here.

  Nothing in this repository compares a vendored schema with the canonical
  one, so the gap between the two was invisible until somebody looked, exactly
  as the v0.1 fixture's missing `maxItems` bound was. agent-stack-go holds
  that property with `scripts/schemas-in-sync.sh` against a sibling checkout;
  doing it here is still a CI decision rather than an edit.
- **An `agent_id` the shared envelope cannot accept is warned about, once, and
  still written.** The vendored `agent-event.schema.json` requires `agent_id`
  to match `^agent://[a-z0-9.-]+/[a-z0-9._/-]+$` (SPEC.md §3.1) and
  `EventLog.emit` took any non-empty string and wrote it verbatim, while this
  README's multi-agent example used `agent_id="planner"`, the CLI advertised
  `--agent-id ID`, and `engram-mcp --agent-id` accepted anything. So the
  documented way to use the feature produced lines that fail validation where
  they are consumed, which is somewhere else, by somebody else, quietly:
  `docs/api-reference.md` stated the non-validation as deliberate, which made
  it a contract mismatch rather than an oversight, and left it a mismatch.

  Emitting it and saying so is the strongest thing consistent with what this
  module is. Refusing to emit would make the event log permanently empty for
  exactly the caller who needs to see the problem, which is the "nobody
  checked" failure with a second one on top, and validating in
  `Engram.__init__` would refuse to open stores that have worked since v1.3
  over a rule that belongs to the wire and not to the file: `agent_id` is an
  opaque scoping key for a local SQLite store and has never had to be a URI.
  Breaking somebody's store is worse than emitting a line a consumer rejects.

  So: the event is written, the id is warned about once per distinct id (a
  write loop must not turn one misconfigured id into a log flood), and every
  affected event is counted in `EventLog.nonconforming_agent_id`, beside the
  `skipped_empty_agent_id` counter that already existed for the empty case.
  `engram.events.is_canonical_agent_id` is public for callers who want to ask
  first, and `test_the_grammar_here_is_the_one_in_the_schema` holds the
  pattern and the 255-character cap equal to the vendored schema's own, so the
  two copies cannot drift.

  Every documented example now uses an id that validates
  (`agent://acme.example/planner`), and
  `test_every_agent_id_this_project_documents_can_validate` scans README.md,
  GETTING_STARTED.md, docs/api-reference.md, `engram/cli.py` and
  `engram/mcp_server.py` for the next one, so an example added later with a
  bare name fails here rather than in somebody's ingest.
- **Events are emitted as `taipanbox.dev/agent-event/v0.2`, so the estate
  speaks one envelope version.** Engram was the last emitter still writing
  v0.1; heraldyx, agent-stack-go, mockryx, verdryx and genaryx were all on
  v0.2. Nothing was broken: SPEC.md §6.4 explicitly permits an emitter already
  on v0.1 to stay there, and both versions remain valid on the wire. Two
  dialects were simply being kept alive for no reason anybody could state.

  v0.1 closed `source` to four names, v0.2 opens it to any non-empty string;
  every field the two versions share, including `severity` and the `agent_id`
  pattern, is identical. (v0.2 has since gained an optional
  `delegation_proof` that v0.1 has no place for, which is the entry above
  this one.) Engram's `source` is
  the constant `"engram"`, so no line this project writes changes shape. The
  vendored copy of the contract moves with it: what was
  `tests/fixtures/agent-event.schema.json` is now
  `tests/fixtures/agent-event.v0.2.schema.json`, agent-passport's
  `schemas/agent-event.v0.2.schema.json` byte for byte. It carries the
  canonical file's name as well as its bytes, because agent-passport owns two
  of them and a copy of one under the name of the other can never be compared
  with its original.

  **An existing events file continues its chain across the change, it does not
  restart.** `schema` sits inside the envelope, so it sits inside the RFC 8785
  canonical bytes and inside every hash; what it does not sit inside is the
  rule. A `prev_hash` is the hash of the line before it whatever version
  either line declares, so the first v0.2 line links to the last v0.1 line and
  verifies like any other pair, and `EventLog` resumes from the tail exactly
  as it always did. Restarting instead would write a chain head at precisely
  the moment of an upgrade, and a head is where a verifier stops being able to
  tell a legal restart from a truncation, so it would spend evidence and buy
  nothing. Measured rather than reasoned: a real file with a v0.1 tail and two
  v0.2 lines appended by this build passes `agent-conform -chain` with
  "2 chained, 1 head(s)" and no break, on 2026-08-06. `agent-conform` was
  built from agent-stack-go at `03b67eb`, offline, with
  `GOPROXY=off go build ./cmd/agent-conform`.
  `test_a_chain_written_under_v0_1_continues_under_v0_2` holds the same
  property in the suite.

  **The pinned cross-language vectors did not move, and that is worth stating
  because it is the thing a reader assumes did.**
  `agent-stack-go/event/testdata/chain-vectors.json`, copied as literal
  constants into this repo's tests and into verdryx's and tokenfuse's, already
  carried v0.2 events before this change. Canonicalization and chaining are
  version-agnostic anyway: they hash whatever object they are handed. So no
  vector changed here and no other repository has to change with this one.

  **The `agent_id` decision above is unchanged, and this is why.** That
  decision, to warn rather than refuse, was made against a rule, and the rule
  did not move: v0.1 and v0.2 carry the same
  `^agent://[a-z0-9.-]+/[a-z0-9._/-]+$` pattern and the same 255-character
  cap, so an id rejected before is rejected now, in the same place, for the
  same reason. Nothing about the version makes an empty event log a better
  outcome for the caller who needs to see the problem.
  `test_the_agent_id_rule_is_the_same_under_v0_2_as_it_was_under_v0_1`
  compares the vendored schema with v0.1's published values, so a later
  version that tightens either one has to be argued for rather than absorbed.

  The README and `docs/api-reference.md` now name the version a consumer
  receives, and
  `test_every_envelope_version_this_project_documents_is_the_one_it_emits`
  holds them to it and refuses if it finds no version stated at all, since a
  check that goes green once its subject has vanished is worse than no check.

  One thing this change found and did not fix: the previously vendored v0.1
  fixture had already drifted from agent-passport's copy of the same file. It
  was missing the `"maxItems": 32` bound on `on_behalf_of` and most of that
  field's description, both added upstream on 2026-08-06. Nothing in this
  repository compares a vendored schema with the canonical one, which is why
  the drift was invisible; agent-stack-go holds the same property with
  `scripts/schemas-in-sync.sh` against a sibling checkout, and doing that here
  is a CI decision rather than an edit.

### Fixed
- **`compress()` counts the episodes it deleted, not the ones it selected.** A candidate that a concurrent `forget()` had already removed was still counted in `episodes_removed`.
- **The installed package reports its own version.** `engram.__version__` said `2.2.1` for two releases while `pyproject.toml` declared the real one. A check now requires the package, `pyproject.toml` and the README badge to agree.
- **The README and API reference state the figures the record supports.** The gap between session and turn recall is 14 points, not 15 or 18. The write latency and the install extras now match the measurements and `pyproject.toml`. The diagram's alt text names the 0.5 / 0.5 blend.
- **`scripts/local-first.sh` follows symlinks when it measures the model.** huggingface_hub 1.32 can keep a large blob in a store shared across repositories, so the check read 0.7 MB of a 64 MB model and failed. It now counts each file once, by its resolved path.

- **The MCP `stats` tool mixed two scopes in one response and said nothing
  about it.** `episode_count()` is scoped to the instance's `agent_id`;
  `vec_count()`, `fact_count()`, `active_fact_count()`, `entity_count()` and
  `reflection_count()` were not. A caller passing `agent_id` got its own
  episode count next to the whole file's vector index size, fact count, entity
  count and reflection count, with nothing distinguishing them, and the two
  kinds read identically.

  Two of those are scopable and are now scoped. `vec_episodes` has `agent_id`
  as a partition key and is written with the instance's scope, so the index
  over the episodes now answers at the same scope the episodes do.
  `reflections` carries an `agent_id`, `insert_reflection()` writes it, and
  `get_last_reflection()` and `get_last_finished_reflection()` have always
  filtered on it: the count was the one reflection read that did not, so
  `stats` could report another agent's runs beside this agent's "last run".

  Facts and entities stay shared, which is the deliberate half. They carry no
  `agent_id`, 2.2.0 and 2.2.1 both record that they are shared across the
  agents in one file, and every fact and entity read path is cross-agent, so
  scoping the counts would disagree with what the same instance can read
  through `timeline()` and `contradictions()`. Instead the response now
  carries a `scope` object naming which numbers are the agent's and which are
  the file's, the tool description tells a model not to report one as the
  other, and `engram inspect --agent-id` prints the same distinction, since it
  reads the same counts. A test asserts that every number in the response is
  classified, so a count added later without a scope fails rather than
  arriving unlabelled.
- **`scripts/local-first.sh` could not be run as written on a machine with a
  virtualenv.** It hardcoded `python3` while `scripts/readme-numbers.sh`
  prefers `.venv/bin/python`, so the gate ran the system interpreter and died
  with `ModuleNotFoundError: No module named 'rfc8785'`, reporting "could not
  warm the embedder, so parts 2 and 3 measured nothing". It passed in CI only
  because CI installs into the system interpreter and has no `.venv`: green
  everywhere it was watched, unrunnable everywhere it was written down, and
  one of the seven gates CLAUDE.md tells a contributor to run. It now uses the
  same two-line resolution `readme-numbers.sh` uses, verified both ways: with
  a `.venv` present, and in a checkout without one where `python3` carries the
  dependencies, which is CI's shape.
- **The release workflow did not run the gate scripts.** `.github/workflows/
  release.yml` ran ruff, mypy and pytest before publishing to PyPI and invoked
  none of `scripts/no-network-at-write.sh`, `scripts/readme-numbers.sh` or
  `scripts/local-first.sh`. Those three run only in `ci.yml`'s `encryption`
  job, and `ci.yml` triggers on pushes to main/master and on pull requests,
  which a tag push is neither. The checks holding invariants 1, 2 and 4,
  including the one CLAUDE.md calls the invariant engram has paid for most,
  were absent from the one workflow that ships bytes to users, so a tag could
  publish a release whose README numbers no longer matched the repository:
  the exact failure 2.4.1 exists to correct. They now run in the build job,
  before the distributions are built and therefore before anything is
  published. No new job, no matrix, no larger runner: on a public repository
  these runner minutes are free. `tests/test_gates_are_wired.py` holds it,
  and holds the other direction too, that CI keeps running them.

- **The three write paths that most needed an audit trail emitted nothing.**
  `observe_many()`, `forget_entity()` and the deletion half of `compress()`
  wrote to the store without writing to the event log, while the single-item
  paths beside each of them emitted. None of the three had a test in
  `tests/test_events.py`, which is why all three could be missed at once.

  `observe_many()` now emits one `memory_written` per episode, the same
  envelope `observe()` emits. One event per memory rather than one summary
  event per batch: the envelope carries one `memory_id` (SPEC.md §6.2), so a
  batched payload would be a second data shape under an existing type that
  every consumer would have to learn, and a single line holding an unbounded
  id array would outgrow the 1 MiB window the chain reader uses to resume a
  file. The batch is written in one append instead of one per event, through
  a new `EventLog.emit_many`. Measured locally rather than in a committed
  benchmark, on 246 738 payloads (the LongMemEval-S turn count) in the
  500-item batches `engram/benchmarks/longmemeval.py` loads with, Python
  3.14.6: 4.97 s and 81.7 MiB of NDJSON, against 15.14 s for the same events
  one `emit()` call each. Events stay off unless a path is configured, so
  nothing pays this by default.

  `forget_entity()`, the documented right-to-be-forgotten path, now emits one
  `memory_forgotten` per erased memory, episodes and facts alike, each naming
  the entity whose erasure caused it. Per memory rather than one event for the
  run, because a count cannot be reconciled against anything: the point of an
  erasure record is that an auditor can pair it with the `memory_written` that
  created that memory. The ids are read inside the same transaction that
  erases them, so the log lists what was actually deleted rather than what was
  there a moment earlier.

  `compress()` hard-deleted every source episode through the store, bypassing
  the event-emitting `forget()`, while emitting a `memory_written` for each
  summary it created. A run therefore appeared in the log as pure creation,
  with the deletions invisible, which is the one direction an audit log must
  not be wrong in. Each deleted source now emits a `memory_forgotten` naming
  the summary that replaced it, which is the only link left between the two
  halves once the original is gone.

  No new event type. Compression is genuinely "N memories replaced by one" and
  none of the four types engram is registered for names that, but a creation
  plus N deletions that point at it describes the run without inventing a
  fifth type, and the registry in agent-passport SPEC.md §6.2 is not this
  repo's to change.
- **Episodes written before v2.1 are indexed for full-text search on the next
  open.** They never were. The backfill that was supposed to do it filtered on
  `rowid NOT IN (SELECT rowid FROM fts_episodes)`, and `fts_episodes` is an
  external-content table, so an unqualified scan of it reads through to
  `episodes` and returns every rowid whether or not it is indexed. The
  predicate excluded everything; the INSERT reported 0 rows on every store it
  has ever run on. Nothing looked wrong from the SQL, and the suite did not
  catch it because it checked the index only after `observe()` and
  `observe_many()`, which populate it by a different path and always worked.

  Since 2.3.0 made `hybrid` the default this has been a silent ranking loss
  rather than an error. An unindexed episode is not missing: it scores 0.0 on
  the BM25 half of every recall and sits below anything written after the
  upgrade. The store looks healthy and quietly answers with its newest
  memories, which is the failure mode that does not get reported.

  The repair is `INSERT INTO fts_episodes(fts_episodes) VALUES('rebuild')`, the
  FTS5 idiom for exactly this. It reindexes the whole table, so it is gated on
  `PRAGMA user_version` (previously unused, so 0 on every existing store) and
  runs once rather than on every open. Counting the index to decide instead is
  the same trap: `SELECT count(*) FROM fts_episodes` returns the episode count
  even when nothing at all is indexed, and `tests/test_schema.py` now asserts
  that, so the next person to reach for it finds out from a test rather than
  from a store that ranks its oldest memories last.

  Measured locally rather than in a committed benchmark, on 100 000 synthetic
  episodes under Python 3.14.6 with SQLite 3.53.4: the rebuild takes 0.20 s and
  the `PRAGMA user_version` read that now guards it takes 5.4 microseconds.

## [2.4.1] - 2026-07-30

### Added
- The LongMemEval checkpoint records the rank of every evidence and gold-session
  hit, and each question's evidence count, alongside the pass/fail flags. Any
  smaller k, and the strict "every flagged turn retrieved" reading, are now
  recomputable from a finished run instead of requiring another six-hour pass.
  Storing the verdict and discarding the observation is what made the first run
  unrepeatable except by repeating it.
- `engram-bench longmemeval` prints turn recall three ways when the checkpoint
  carries ranks: any flagged turn retrieved, the same over questions that flag
  any turn at all, and every flagged turn retrieved.

### Fixed
- The published turn-recall figure is now stated with the caveat it needed. 21
  of the 500 questions flag no turn, so they cannot be hit and lower the number
  for a reason unrelated to retrieval: over the 479 answerable questions the
  figure is 0.866 at k=5, not 0.830. And 59% of questions flag more than one
  turn, so "at least one retrieved" is an upper bound on what the model was
  actually handed, which the docs now say rather than imply.
- The headline recall table said `hybrid` (default) over the figures for
  `0.7 / 0.3`, which stopped being the default in 2.4.0 itself. Both rows were
  real numbers from real runs and the sweep table below carried the right ones
  under their own label, so nothing looked wrong, but a reader comparing Engram
  to another system would have taken a configuration the library no longer
  ships. Corrected in the README, the API reference, DESIGN.md, the
  `Engram.recall` docstring and the pipeline diagram, all sourced from one run.

## [2.4.0] - 2026-07-30

### Changed
- **The hybrid blend defaults to `0.5 / 0.5`** instead of `0.7 / 0.3`. The old
  weights shipped without anyone measuring them; `engram-bench longmemeval
  --sweep` now scores every configuration in one pass, and on all 500 questions
  of LongMemEval-S the equal blend leads on session@5, turn@5, session@10 and
  turn@10 at once. The margin is one point of turn@5, five questions in five
  hundred, and the two sit on the same plateau. The result worth having is the
  shape: BM25 alone (0.750 turn@5) and vector alone (0.772) are both clearly
  worse than the middle (0.830).

### Added
- `engram-bench longmemeval --sweep` scores cosine plus hybrid across seven
  blend points in a single pass. Ingest is shared, so the whole sweep costs
  about a minute on top of a six-hour run. Records in `benchmarks/results/`.

## [2.3.0] - 2026-07-30

### Changed
- **`recall()` defaults to `mode="hybrid"`** instead of `"cosine"`, in the
  library, the CLI, the MCP server tool and the LangChain retriever. On the
  full 500 questions of LongMemEval-S, scored against the same store per
  question, hybrid beats cosine at every k and by most where it matters to an
  agent: 0.820 against 0.772 on retrieving the specific turn that holds the
  answer at k=5. It is also faster, 12 ms against 15 ms per query, because
  BM25 narrows the candidate set. The two modes disagreed on 57 of the 500
  questions. Pass `mode="cosine"` for the old behaviour; cosine leads on
  exactly one cut, `multi-session` at k=10.
- **The vector index is rebuilt on first open.** `vec_episodes` now declares
  `agent_id` as a vec0 partition key and `ts` as a metadata column, so scoped
  and `as_of` recall are resolved inside the KNN scan instead of being filtered
  after it. Migration is automatic and runs once per store, in one O(N) pass
  that holds the vectors in memory while the table is replaced.
- **A rebuilt `.engram` file requires `sqlite-vec` 0.1.6 or newer** and cannot
  be opened by an older install. The dependency floor moved to 0.1.9
  accordingly. Copy a store before upgrading if it has to stay readable by an
  older environment.
- `Engram.observe()` and `AsyncEngram.observe()` accept `timestamp=`, for
  back-filling history at the time it happened rather than the time it was
  written.

### Fixed
- Scoped recall could return nothing at all. vec0 resolved its `k` against the
  whole index and `agent_id` was applied afterwards in the join, so the filter
  could only cut into an already-chosen global top-k: in a shared store where
  one agent held most of the episodes, `recall(k=5)` from another agent
  returned zero rows rather than that agent's five nearest. `as_of` had the
  same shape, and a date far enough back emptied the window. Both filters are
  now vec0 constraints. Existing tests missed this because their stores held
  two episodes, where the global top-k trivially contains everything.
- `compress()` no longer erases the period it summarises. The summary episode
  is stamped with the newest timestamp among its sources instead of the moment
  it was written, so `recall(as_of=...)` into a compressed window finds the
  summary standing in for the originals it hard-deleted.
- `forget_entity()` is atomic. It ran as a sequence of self-committing
  deletes, so an interruption could leave an entity half-erased with nothing
  recording that the erasure never finished.
- `recall(k=...)` above the vec0 limit of 4096 raises `ValueError` naming the
  limit, instead of surfacing a raw `sqlite3.OperationalError`.

### Added
- **Recall accuracy on LongMemEval-S**, full 500 questions, 246 738 turns.
  Hybrid: session recall 0.968 at k=5 and 0.982 at k=10, turn recall 0.820 and
  0.892. Cosine: 0.956 / 0.978 and 0.772 / 0.862.
  `engram-bench longmemeval` runs it, `--checkpoint` makes a six-hour run
  resumable, and the per-question records behind the table are committed in
  `benchmarks/results/`. First published recall number that comes from a
  public dataset rather than from a fixture written alongside its own answers.
- `engram-bench scale` sweeps store sizes and reports search latency, file
  size and resident memory at each, replacing read-latency numbers that were
  measured at 300 episodes and were mostly the query embedding. Published
  results at 1k/10k/100k are in the API reference: unscoped search is linear
  (0.18 / 3.03 / 31.8 ms p50), scoped search is flat (0.05 / 0.05 / 0.09 ms)
  because `agent_id` partitions the index, `as_of` costs about 3.4x cosine,
  and memory does not grow with the store.

### Removed
- The published recall-accuracy numbers (`hit@1 33.3%`, `hit@5 93.3%`,
  `MRR 0.586`). They were produced by the fixture bundled in
  `engram/benchmarks/data/`, which is five hand-written sessions and fifteen
  questions whose keywords were chosen alongside the text they match, and were
  presented under the heading "LoCoMo recall quality", which read as a result
  on the LoCoMo benchmark and was not one. The harness still scores any file
  in that format via `engram-bench locomo --data`, and now says plainly when
  it is running on the synthetic fixture. Numbers return when there is a run
  against a public dataset behind them.

### Deprecated
- `recall(k_inner=...)` is ignored and warns. It sized an over-fetch that
  compensated for filters running outside the vector search; there is no inner
  limit left to tune.

### Fixed
- `reflect()` no longer counts a same-object re-extraction as a resolved
  contradiction and no longer emits a `contradiction_found` event for it. The
  older row is still superseded (fresh provenance, intact `superseded_by`
  chain), but silently: same (subject, predicate, object) is agreement, which
  is what `contradictions()` already said. Only a differing object counts and
  emits.

## [2.2.1] - 2026-07-15

### Security
- `forget()`, `delete_episode()`, and `get_episode()` are now scoped by
  `agent_id`: in a pooled multi-agent database one agent can no longer read or
  delete another agent's episodes by id. Facts and entities stay shared by
  design.

### Fixed
- A malformed fact mid-`reflect()` no longer leaves a dangling reflection run
  or duplicated facts: the whole run is wrapped in a store transaction and
  rolls back atomically on failure.
- Concurrent `reflect()` calls on one instance are serialized, eliminating
  double-processing of the same episodes (the LLM call stays outside the lock).

### Changed
- License switched from MIT to Apache-2.0 (LICENSE file and packaging
  metadata; this is the first PyPI release whose metadata carries Apache-2.0).
- LICENSE copyright holder unified to TAIPANBOX.

## [2.2.0] - 2026-07-01

### Added
- `migrate()` now fails loudly with `ValueError` when an existing store is
  opened with an embedder of a different dimension, instead of silently
  corrupting vector search (the vec0 dimension is immutable after creation).
- CI: `security` job running `pip-audit` against the installed environment.
- PEP 561 `py.typed` marker — downstream consumers now get Engram's type hints.
- CI: Python 3.13 added to the test matrix; a dedicated `encryption` job
  installs `libsqlcipher-dev` and exercises the SQLCipher path. (macOS is not
  in the matrix: the hosted macOS Python lacks loadable SQLite extension
  support that sqlite-vec requires.)
- `release.yml` now lint/type-checks and runs the full test suite before
  publishing, so a tag on a broken commit cannot reach PyPI.

### Fixed
- Bitemporal `as_of` / `since` comparisons are now correct for naive (tz-less)
  datetimes. Timestamps are compared as TEXT in SQLite; a naive `as_of`
  serialised without the `+00:00` offset and flipped the boundary comparison,
  silently returning the wrong point-in-time facts/episodes. All stored and
  queried datetimes are now coerced to a canonical UTC isoformat.
- `contradictions()` no longer reports two facts with identical
  `(subject, predicate, object)` as a conflict — that is agreement, not a
  contradiction.
- `import_json()` now re-embeds episode content and repopulates the FTS index
  instead of writing zero vectors, so imported episodes are actually findable
  via vector and hybrid recall.
- A reflection run that aborts mid-extraction (e.g. an LLM/API error) is now
  rolled back instead of lingering unfinished; the incremental window keys off
  the last *completed* run, so episodes are no longer silently skipped after a
  failure.
- Anthropic/OpenAI response parsing degrades to "no facts" on structurally
  surprising responses (empty content, a leading `tool_use` block) instead of
  raising `IndexError`/`AttributeError` mid-reflection.
- The shared SQLite connection is now serialised behind a re-entrant lock
  (`Store`) and the embedder cache behind its own lock, making `reflect_async`
  and `AsyncEngram`'s thread-pool dispatch safe against interleaved writes.
- Hybrid recall no longer collapses a lone candidate's normalised score to
  `0.0`; an only/equal-scored hit now maps to `1.0`.
- Importance decay clamps elapsed time at 0 so clock skew can't flip the
  exponent positive and blow the score up.
- Spreading-activation edges are now scoped per agent: in a shared store,
  activation no longer hops through another agent's episodes (at `depth>=3`
  this could perturb an agent's own ranking). Entities and facts stay shared,
  so cross-agent semantic memory and global `forget_entity()` are unchanged.
- Importance decay is now scoped to the calling agent, symmetric with the
  agent-scoped prune: one agent's `reflect()`/`decay()` no longer recomputes
  another agent's scores with the wrong `DecayConfig`.

### Changed
- New nullable `agent_id` column on the `edges` table (auto-migrated; existing
  stores backfill to `NULL`). JSON export/import now round-trips it.

## [2.1.2] - 2026-05-29

### Fixed
- `prune_episodes` is now scoped to the calling agent's `agent_id` in shared
  multi-agent stores, no longer deletes other agents' low-importance episodes,
  cleans the FTS index, and removes orphaned dst edges.
- Hybrid recall (`mode="hybrid"`) now honors `as_of`; previously the parameter
  was silently dropped.
- FTS5 queries no longer crash on bare `*`, `(`, `OR`, `NOT`, `-`, or `"` in
  user input — each token is escaped and wrapped as a phrase.
- Spreading-activation retrieval no longer double-counts the seed cosine score
  (the spurious `beta * cosine` on top of `alpha * cosine`) and now respects
  the Hebbian edge weight, clamped to `[0, 1]`.
- Embedder L2-normalizes all returned vectors so the "cosine" score is
  metric-correct for every fastembed model, not just bge-small/bge-base; the
  dim is now probed at runtime rather than silently defaulting to 384 for
  unknown models.
- Reflection is hardened against prompt injection: episode bodies are wrapped
  in `<observation>` blocks, the system prompt instructs the model to treat
  them as inert data, all extractions run at `temperature=0`, and any
  LLM-derived confidence is capped at `0.95` (also clamped in
  `reflection.reflect()` for stubs that bypass JSON parsing).
- LangChain `EngramChatMessageHistory` and LlamaIndex `EngramMemory` no longer
  silently swallow hydration errors; failures are logged and hydration aborts
  cleanly.
- mypy strict pass works whether or not the optional `sqlcipher3` package is
  installed (CI was previously red).

### Added
- `Engram.timeline(entity, as_of=…)` routes to `get_facts_as_of`, exposing the
  bitemporal fact path through the public API for the first time.
- `AsyncEngram.recall` accepts `k_inner` and `candidate_limit`; `AsyncEngram.timeline`
  accepts `as_of` — async surface is now at parity with sync.
- Tests covering adapter message-history hydration, FTS5 escape edge cases,
  hybrid + `as_of`, prompt-injection confidence clamping, the spreading-
  activation double-count regression, and edge-weight respect.

### Changed
- `AsyncEngram` uses `asyncio.to_thread(...)` instead of the deprecated
  `asyncio.get_event_loop().run_in_executor(None, ...)`.
- README / DESIGN.md / GETTING_STARTED.md / error messages reference the
  `engdbram` PyPI distribution name consistently. Import name is unchanged
  (`from engram import Engram`).

## [2.1.1] - 2026-05-21

### Added
- GitHub Actions CI workflow (lint, typecheck, tests on Python 3.11 / 3.12).
- `DATA_FLOW.md` documenting the read/write paths and on-disk guarantees.
- `Engram.recall()` exposes `k_inner` and `candidate_limit` as tunables.
- LangChain `EngramChatMessageHistory` and LlamaIndex `EngramMemory` rebuild
  their in-memory conversation buffer from persisted episodes on construction.

### Changed
- PyPI distribution name renamed `engram-ai` → `engdbram` (the `engram` name
  is squatted upstream). Import name unchanged.

## [2.1.0] and earlier

See `git log` for the pre-2.1.1 history.
