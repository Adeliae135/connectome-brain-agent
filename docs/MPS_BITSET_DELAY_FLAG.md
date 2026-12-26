# Exact packed emission-time flag words

Keep the qualified #485 packed rank baseline, not the unqualified #486
paired-delay traversal. Replace one int32 flag per emitted time with
a uint32 word per 32 times. Each real emission atomically ORs its bit.
The four-delay arrival function loads at most two valid words; it
extracts only earlier, in-range emitted bits, never the concurrent
current time bit. All rank group and active floating arithmetic and
pending/checkpoint semantics remain identical. Raw int32 words decode to
the original dense boolean diagnostic flags after each chunk.

At 256 steps, the logical activity buffer is 1024→32 bytes, excluding
diagnostic decode storage. No physical bandwidth or speed claim.
Retain the original memory reserve and add conservative decode/word
headroom. Actual free public Mac 4K/65K fixed FP32 full analog,
512/256 degree16 low/high, independent dense and exact native
reference, full canonical restores, actual flag comparison and
threshold validation, five matched timings. Test bit 31, boundaries,
partial words, negative/invalid emission times and tail neurons. No
default promotion before qualification.
