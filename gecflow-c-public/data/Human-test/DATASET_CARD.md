# Human-test dataset card

## Files

- `human_test.src`: 2,683 input sentences, one UTF-8 line per item.
- `human_test.tgt`: 2,683 reference sentences aligned by line number.
- `human_test.tgt.para.m2`: ChERRANT character-level M2 reference for the same
  ordered source/reference pairs.

The plain-text files contain 2,683 rows each. The source file has 2,681 unique
lines and the target file has 2,674 unique lines. Repeated lines are retained.
The M2 reference contains 2,683 sentence blocks.

## Integrity

SHA-256 checksums are recorded in `SHA256SUMS` in this directory. Verify them
before scoring or comparing results.

## License

The Human-test files in this directory are intended to be released under the
**Creative Commons Attribution 4.0 International license** (CC BY 4.0,
SPDX identifier `CC-BY-4.0`). Users may copy, redistribute, adapt, and use the
data commercially, provided that they:

1. give appropriate credit to the Human-test dataset and its maintainers;
2. include a link to the CC BY 4.0 license; and
3. indicate whether changes were made.

Suggested attribution is:

> Human-test dataset, released with GECFlow C, licensed under CC BY 4.0.

The repository must include the complete license notice or a `DATA_LICENSE`
file before public release. This data license applies only to the files in this
directory. It does not license the GECFlow C source code, model weights,
ChERRANT, or other third-party software.

## Privacy and release review

The maintainer has confirmed permission covering public release of the original
sentence-level text. The text includes discussions of sensitive topics,
including religion and health. A basic scan found no email addresses,
phone-like numbers, national-ID-like strings, or URLs. Automated pattern checks
cannot guarantee that names or identifying context are absent. Do not claim that
the corpus is fully anonymized. Complete a final human privacy review before
public release.


## Evaluation

Use the aligned `.src` and `.tgt` files or the supplied M2 reference. Keep the
original order and retain repeated examples. 


