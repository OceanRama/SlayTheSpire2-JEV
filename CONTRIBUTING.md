# Contributing

Thanks for helping us find out how often a local 9B player can clear A10. Reports of failures and regressions are as useful as successes.

## Pick a starting point

- [Report a bug or reproduction problem](https://github.com/OceanRama/SlayTheSpire2-JEV/issues/new/choose). Include the commit or release, operating system, Python version, exact command and minimal redacted output.
- [Propose an experiment](https://github.com/OceanRama/SlayTheSpire2-JEV/issues/new/choose). State the hypothesis, baseline, proposed change, panel, budget and what would count against the idea.
- For a documentation correction, a small pull request is welcome. Discuss changes to training objectives, datasets or benchmarks in an issue first.

## Check a change

Use Python 3.11 or later. From the repository root, run the checks relevant to your change.

```sh
python verify.py
python test_harness.py
python -m harness
python benchmarks.py --check
python -m pip install numpy
python ranker.py pilot
# With PyTorch installed
python test_core.py
```

The [CI workflow](.github/workflows/verify.yml) shows the CPU test setup. No paid API, game installation or GPU is needed. Report skipped checks honestly. These checks cannot reproduce a full game.

## Protect the evidence

- Preserve the original first-clear artifacts. Put new experiments in distinct paths and document any protocol change. Follow [the comparison rules](BENCHMARKS.md).
- Keep training and evaluation separate. A teacher's recommendation and the action actually played are different fields. Do not expose hidden state or future outcomes.
- Keep contributions small and attributable. Include only material you have permission to share under the [repository terms](LICENSE). Preserve upstream notices. Do not upload game assets, save files, checkpoints, secrets, private logs or sealed seeds.
- Respect the [code of conduct](CODE_OF_CONDUCT.md). Public issues are visible to everyone. Do not post confidential commercial details there.

For commercial permission, open an issue requesting contact with OceanRama and wait for prior written permission. Third-party rights remain with their owners.
