# JTH semantic-provenance evidence

`JTH_MINILM_REGENERATION_PARITY.json` records an aggregate, path-free parity check performed on 25 November 2026. The exact JTH job and candidate-profile texts used by the study were re-encoded on CPU with `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, using the recorded Sentence Transformers 5.0.0 and PyTorch 2.7.1+cpu environment.

The regenerated 6,011 × 384 job array and 6,398 × 384 candidate-profile array were byte-for-byte identical to the retained arrays: their `.npy` SHA-256 digests matched and both maximum and mean absolute differences were zero. Raw text, row-level records, and embedding arrays are not released.
