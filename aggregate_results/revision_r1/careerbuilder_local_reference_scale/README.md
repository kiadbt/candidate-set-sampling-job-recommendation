# Controlled local-reference aggregate evidence

The two CSV files in this directory are the released aggregate summaries for the CareerBuilder controlled local-reference sensitivity. Row-level and checkpoint-level inputs are withheld.

`INDEPENDENT_CHECKPOINT_HASH_QA.json` is a compact, path-free record created by `Code/verify_revision_r1_local_reference_checkpoint_hashes.py`. On 25 November 2026, that independent verifier streamed all 140 source checkpoints named in the producer audit, recomputed every SHA-256 digest, and found zero mismatches. It also reproduced the separately recorded SHA-256 values for the source checkpoint manifest and authoritative integrity audit. Together with the 140 checkpoint hashes recorded by the producer audit, this durable artifact supports the reported total of 280 checkpoint-hash validations. It does not imply that checkpoint-level data are publicly released.
