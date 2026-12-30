# 0005 — The transformer, stopped at the door

*30 December 2026*

**Goal.** Train DeBERTa for the first time and compare it with the classical models on Reuters C50.

**What happened.** PyTorch was installed in an environment of its own (5 GB), and Windows refused to load it: Smart App Control
blocks one of its unsigned files. The protection was left alone, so **nothing was trained**. The model weights were
not downloaded, and no duration is given because none could be measured.

**Built.** `benchmarks/transformer_c50.py`, with a `--smoke` mode. Its data, scores and output format were checked with a stand-in
model only.

**Defects found by reading the code**

- Intel GPUs were ignored, and training would have fallen back to the processor.
- A model trained on a GPU could not be loaded on a machine without one.
- Training changed the random generator of the program that called it.
- Prediction asked the GPU for 64-bit numbers, which some do not have.
- An overlap too large for the window now gives a clear error.
- "PyTorch is missing" hid the real cause; the original error is now shown.

**Not verified.** The tests that need the real PyTorch have never run, here or in CI, which does not install it. They cover class order,
reproducibility and saving on a real small network.

**Next.** A machine with a GPU, starting with those tests, then `--smoke`: [roadmap](../../ROADMAP.md), task 2.1.
