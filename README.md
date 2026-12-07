# EoABR

Research artifact for *EoABR: Offline LLM-Guided Score-Function Evolution for
Adaptive Bitrate Streaming*. EoABR uses evolutionary search to generate Python
score functions for client-side bitrate selection from five classical ABR
algorithms. The exported policies use `score(state, ctx)` during playback.

## Install

From the repository root, use Git, Bash, and [uv](https://docs.astral.sh/uv/).

```sh
bash scripts/setup_benchmarks.sh
uv sync --locked
uv run --locked python examples/user_abr/smoke_test.py
```

The setup script fetches pinned versions of the
[SABR simulator](https://github.com/luopeng69131/SABR) and
[ABRBench](https://github.com/luopeng69131/ABRBench) into `env/SABR`.

## Replay the saved policies

Replaying a saved policy uses the trace-driven simulator and requires no LLM
credentials. To replay one trace set or a complete campaign, run:

```sh
uv run --locked python experiments/replay.py artifacts/campaigns/grok-4.3-3g --dataset FCC-18
uv run --locked python experiments/replay.py artifacts/campaigns/deepseek-v4.1-flash-4gplus
```

Run every released policy by passing each campaign and comparator directory:

```sh
for artifact in artifacts/campaigns/* artifacts/comparators/*; do
    uv run --locked python experiments/replay.py "$artifact" || exit 1
done
```

The replay command compares per-set mean QoE and trace counts with the recorded
results. It uses the paper's aggregation over unique trace logs, discarding the
first chunk's reward. The per-campaign results list the paper test and
out-of-distribution sets. The main test mean weights the test sets equally.

## Artifact contents

- [Campaigns](artifacts/campaigns) contains four policies, their recorded
  evaluation results, run summaries, and saved populations for the nine
  reported update rounds. Each population entry retains the rule description,
  code, and training objective. The objective is negative mean training QoE
  because EoH minimizes it.
- [Comparators](artifacts/comparators) contains the selected policies from
  the equal-budget 3G direct-generation pool and their evaluation results.
- [Paper data](artifacts/paper) contains the main result tables at their
  printed precision, the direct-generation comparison, and data for the
  convergence, sensitivity, and case-trace analyses.

The DeepSeek V4.1 Flash 4G+ campaign ran ten rounds. Its released policy and
scores are the round-nine selection used in the paper. The run summary
records the observed model routes and the number of candidate slots as run.

## Run a fresh search

Evolution uses an LLM endpoint and may incur API charges. Copy
`examples/user_abr/.env.example` to `examples/user_abr/.env` and set your
endpoint, model, and API key. For an ABRBench-3G search with the paper's
population and update budget, run:

```sh
DATASET=ABRBench-3G EC_POP_SIZE=25 EC_N_POP=9 SEED_NO_CACHE=1 EVA_TIMEOUT=120 \
    uv run --locked python examples/user_abr/runEoH.py
```

Use `DATASET=ABRBench-4G+` for the higher-bandwidth regime. Model IDs, served
versions, and observed routing for the saved campaigns are in their manifests.
A fresh search uses the responses available from the configured provider.
Search outputs are written under `experiments/results/`.

## Credits and license

The evolutionary search builds on [Evolution of Heuristics](https://github.com/FeiLiu36/EoH)
by Liu et al. The implementation includes its [MIT license](LICENSE).
The SABR simulator and ABRBench data are maintained by Luo et al. in their own
repositories.
