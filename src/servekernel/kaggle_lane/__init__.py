"""Kaggle lane: runs the hardware-dependent parts of the benchmark on Kaggle free-tier accelerators.

Kaggle notebooks cannot run Docker, so the K-GPU (T4) and K-TPU (v5e) lanes are driven from the laptop through the
`kaggle` CLI: build a private bundle, push a notebook, poll, pull results.jsonl, feed it to the scoreboard.

Nothing in this package has been run against real Kaggle hardware as of this commit; offline parts (bundle layout,
driver command lines, status parsing, runner logic with a fake hardware probe, calibration statistics) are unit-tested.
"""
