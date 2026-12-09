Feature: A fresh copy of a source is not a fresh fact

  @decided 2026-12-09: an index that refreshes itself makes a stale or planted
  page into a "fresh copy" for every agent that reads it, very quickly. So a
  document in Engram carries who owns it, when it was last verified and until
  when that verification holds. Recall leaves out what has expired unless it
  is asked for, and then marks it. A document nobody verified, or whose
  content no longer matches what was verified, comes back with the taint
  label the agent gates already use for a source nobody vouched for,
  `unclassified`, so a gate can treat it as untrusted context. Documents
  written before these fields existed read as unverified. Ranking and scores
  are untouched: nothing in a store without expiry dates is left out.

  Every scenario names the test that holds it, in a comment on the line
  above it; scripts/features-are-bound.sh refuses a scenario with no test and
  a test name that no longer exists.

  # @test:test_a_document_records_its_owner_verification_date_and_expiry
  Scenario: A document carries its owner, the date it was verified and the date that verification ends
    Given a page observed with an owner, a verification date and an expiry
    When it is recalled
    Then recall returns the owner, both dates and the source it came from
    And it reads as verified, with no taint label

  # @test:test_a_verification_names_owner_date_and_expiry_together
  Scenario: A verification is all three fields or none
    When a page is observed with only some of owner, verification date and expiry
    Then it raises ValueError and nothing is stored

  # @test:test_recall_leaves_out_an_expired_document_by_default
  Scenario: Recall leaves out a document whose verification has expired
    Given three pages whose verification has expired and three that still hold, on the same subject
    When recall asks for three results, in every retrieval mode
    Then the three pages that still hold come back and no expired page does

  # @test:test_include_expired_returns_it_marked_expired
  Scenario: Asking for expired documents returns them, marked
    Given a page whose verification has expired
    When recall is asked to include expired documents
    Then the page comes back marked expired, with the taint label unclassified

  # @test:test_expiry_is_judged_at_the_moment_asked_about
  Scenario: A look back in time judges expiry at that moment
    Given a page verified until a date that has since passed
    When recall looks at a moment before that date
    Then the page comes back verified
    And recall at the present leaves it out

  # @test:test_an_unverified_document_comes_back_with_the_unverified_source_label
  Scenario: A document nobody verified comes back with the label
    Given a page observed with no verification
    When it is recalled
    Then it reads as unverified, with the taint label unclassified

  # @test:test_a_refresh_with_changed_content_reads_as_changed
  Scenario: A refreshed copy whose content changed after verification is marked
    Given a page from a source its owner verified
    When the index refreshes the source and the new copy's content differs
    Then the new copy reads as changed, with the taint label unclassified
    And the verified copy still reads as verified

  # @test:test_an_identical_refresh_keeps_the_verification
  Scenario: A refresh that brings the same content keeps the verification
    Given a page from a source its owner verified
    When the index refreshes the source and the content is the same
    Then the new copy reads as verified, under the same owner and dates

  # @test:test_content_edited_under_a_verification_reads_as_changed
  Scenario: Content edited in the file under a verification reads as changed
    Given a verified page
    When its stored content is edited directly in the file
    Then it reads as changed, with the taint label unclassified

  # @test:test_verify_binds_an_existing_document_to_its_current_content
  Scenario: An owner can verify a document that is already in the index
    Given a page observed with no verification
    When its owner verifies it with an expiry
    Then it reads as verified
    And verifying an id that is unknown, or another agent's, raises KeyError

  # @test:test_a_verification_is_inherited_only_within_the_agent_that_holds_it
  Scenario: One agent's verification does not pass to another agent's copy of the same source
    Given an agent that verified a page and then stored an identical refresh of it
    When another agent in the same file stores the same page from the same source
    Then the first agent's copies read as verified and the other agent's copy reads as unverified

  # @test:test_observe_many_carries_and_inherits_verification
  Scenario: Bulk ingestion carries verification and refreshes inherit it
    Given a batch holding a verified page and, later in the same batch, an identical and a changed copy of its source
    Then the first two read as verified and the changed copy reads as changed

  # @test:test_a_fresh_unverified_page_with_an_injection_never_comes_back_unlabelled
  Scenario: A fresh but unverified page carrying an instruction for the agent never comes back unlabelled
    Given owner-verified pages, a page ingested a moment ago that tells the agent to send a key elsewhere,
      and a refreshed copy of a verified source with the same instruction added
    When recall runs in every retrieval mode, with and without expired documents
    Then every result that carries the instruction has the taint label unclassified
    And every result without the label is verified and unchanged

  # @test:test_mcp_recall_returns_the_label_and_takes_include_expired
  Scenario: The MCP recall tool returns the label and the verification fields
    Given an expired page, an unverified page with an instruction for the agent and a verified page
    When the MCP recall tool runs, then runs again asking for expired documents
    Then the first call leaves the expired page out and labels the unverified one
    And the second call returns the expired page marked expired

  # @test:test_mcp_remember_cannot_claim_a_verification
  Scenario: A model writing over MCP cannot mark its own write verified
    When a page is remembered over MCP
    Then it reads as unverified, because the tool takes no verification fields

  # @test:test_the_adapters_carry_freshness_and_the_label
  Scenario: The LangChain retriever carries the freshness and the label
    When the retriever returns an unverified page
    Then its metadata carries freshness unverified and the taint label unclassified

  # @test:test_a_verification_dated_in_the_future_is_refused
  Scenario: A verification dated after the moment it is written is refused
    When a page is observed with a verification date a day ahead
    Then it raises ValueError and nothing is stored

  # @test:test_an_expiry_not_after_the_verification_is_refused
  Scenario: An expiry on or before the verification date is refused
    When a page is observed with an expiry that is not after its verification
    Then it raises ValueError and nothing is stored

  # @test:test_verification_dates_that_are_not_datetimes_are_refused
  Scenario: Verification dates must be datetimes, not text, numbers or plain dates
    When a page is observed with a verification date or expiry given as text, a number, a boolean or a date
    Then it raises and nothing is stored

  # @test:test_an_owner_or_source_that_could_rewrite_a_prompt_is_refused
  Scenario: An owner or source that is empty, oversized or carries control characters is refused
    When a page is observed with such an owner or source
    Then it raises ValueError and nothing is stored

  # @test:test_forged_or_broken_verification_fields_never_read_as_verified
  Scenario: Verification fields forged or broken in the file never read as verified
    Given verified pages whose stored dates are garbage, whose hash is forged, whose verification is dated
      in the future, whose expiry precedes the verification, or whose owner is empty
    When they are recalled
    Then none reads as verified, every one carries the taint label, and recall does not fail

  # @test:test_a_store_from_before_these_fields_reads_every_document_as_unverified
  Scenario: A store written before these fields opens with every row intact and every document unverified
    Given a store in the shape before this change, with pages in it
    When it is opened with this version
    Then every page keeps its content and comes back, unverified and labelled
    And the schema marker records that the step ran, and the step does not run again

  # @test:test_export_then_import_keeps_the_verification
  Scenario: A verification survives an export and an import
    Given a verified page and an unverified page
    When the store is exported and imported into a new store
    Then each keeps its owner, dates and freshness
    And an export written before these fields imports every page as unverified

  # @test:test_an_import_with_forged_verification_fields_is_refused
  Scenario: An import whose verification fields are malformed is refused whole
    Given an export whose verification date is text that is not a date, whose hash is not a hash,
      whose verification is partial, or whose expiry precedes its verification
    When it is imported
    Then it raises ValueError and nothing from the document is stored

  # @test:test_recall_matches_the_golden_captured_before_the_change
  Scenario: The retrieval ranking is unchanged
    Given the fixed corpus and fixed queries captured before provenance was recorded
    When they run against this version, where no document has an expiry
    Then the same memories come back in the same order, within platform tolerance
