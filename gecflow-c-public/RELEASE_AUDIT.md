# Release staging audit

## Included

- GECFlow C source binding, source proposer, and vLLM worker integration.
- Unit tests for token-range binding, binding mismatch rejection, and candidate lookup.
- Human-test source, reference, and aligned ChERRANT M2 files.
- Dataset checksums and a dataset card.

## Excluded

- Local model weights and checkpoints.
- Private experiment directories, run logs, generated prompts, and predictions.
- Host-specific model, scorer, and workspace paths.
- Usernames, account identifiers, and machine-specific environment variables.

## Checks performed

- The source, target, and M2 files each contain 2,683 entries.
- M2 source lines match the plain source file after removing character-tokenizer spaces.
- SHA-256 manifests verify successfully.
- Five C implementation unit tests pass. Dataset row, source-alignment, and checksum tests are also included.
- A basic scan found no email, phone-like, national-ID-like, or URL matches in the source and target text. It found religion-related terms in 52 rows and health-related terms in 9 rows. This is a pattern scan, not proof that no identifying context remains.
- The maintainer confirmed that permission covers public release of the original sentence-level Human-test text.

## Still required before public release

- Select and add separate code and dataset license terms as appropriate.
- Create or identify the destination GitHub repository and review its visibility and access settings.
- Perform a final human review of sensitive and potentially identifying dataset context.

This staging directory has not been uploaded to GitHub.
