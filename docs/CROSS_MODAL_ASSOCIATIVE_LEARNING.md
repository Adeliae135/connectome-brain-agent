# Cross-Modal Associative Learning

This module learns a shared embedding space for visual and audio features using
timestamp-derived weak positives and a symmetric InfoNCE objective.

## Session data format

Create one `.pt` file per independent recording. Each file is a mapping with:
- `visual_embeddings`: floating tensor [visual_steps, visual_dim]
- `audio_embeddings`: floating tensor [audio_steps, audio_dim]
- `visual_timestamps_ns`: int64 tensor [visual_steps], Unix nanoseconds
- `audio_timestamps_ns`: int64 tensor [audio_steps], Unix nanoseconds
- optional `visual_uncertainty_ns` and `audio_uncertainty_ns`: int64 vectors

Timestamps must be monotonically nondecreasing within each modality. The
trainer splits complete sessions before creating pairs to avoid recording
leakage. Encoders should be fixed and versioned while producing each dataset.

## Pair construction

Matching is one-to-one and restricted to a session. A visual item and audio
item are admissible when their timestamp distance is no greater than the
configured tolerance plus both timestamp uncertainty estimates. Candidate
pairs are greedily selected in increasing timestamp-distance order.

Pair confidence decreases with timestamp uncertainty and temporal distance.
This is only a weak temporal prior: two signals occurring together are not
necessarily semantically or causally related. Incorrect positives remain
possible and should be measured with manually verified subsets.

## Learning objective

Separate visual and audio MLP projections map their respective feature sizes
into a normalized shared vector space. Symmetric InfoNCE trains visual-to-audio
and audio-to-visual retrieval. In-batch nonmatching pairs serve as negatives.
At least two matched pairs are required per batch.

Validation reports bidirectional top-1 retrieval accuracy. It is a retrieval
diagnostic, not evidence of semantic understanding. Use session-disjoint
validation and compare against untrained/frozen projection baselines in future
evaluation.

## Limitations

- This is timestamp-supervised association, not semantic grounding or causal
  inference.
- The matching rule may produce false positives in busy scenes or with clock
  drift. Clock calibration and event segmentation are upstream requirements.
- Random in-batch negatives may include true semantic matches; hard-negative
  mining and false-negative masking are future work.
- The trainer is offline and is not connected to live capture, the episodic
  archive, or sleep consolidation.
