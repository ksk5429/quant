<h1 align="center">K-Fish</h1>

<p align="center">
<strong>Swarm-intelligence prediction-market forecasting + calibration stack.</strong><br>
<em>This repository is an overview and keeps the first engine. Later work went to three dedicated repos.</em>
</p>

<p align="center">
  <a href="https://github.com/ksk5429/polymarket-oracle-risk"><img src="https://img.shields.io/badge/Code-polymarket--oracle--risk-0066cc?style=for-the-badge" alt="Code"></a>
  <a href="https://ksk5429.github.io/quant-notes/"><img src="https://img.shields.io/badge/Docs-quant--notes-4338ca?style=for-the-badge" alt="Docs"></a>
  <a href="#what-happened-to-this-repo"><img src="https://img.shields.io/badge/Status-index_%2B_old_code-6b7280?style=for-the-badge" alt="Status"></a>
</p>

---

## Status

| | |
|---|---|
| Stage | Overview page plus the first K-Fish engine (v4 and v5). Last code change here: 13 April 2026, apart from the repair of a syntax error in `Swarm_Intelligence/fish_helper.py` on 25 December 2026. |
| Works today | 119 of the 120 old unit tests pass on Python 3.12. The other one needs the package `netcal`, which `pyproject.toml` does not list. |
| Does not work | `pip install -e .`, which [the old manual](docs/USER_MANUAL.md) asks for: `pyproject.toml` names a build backend that does not exist. The scripts `demo_live.py`, `scan_markets.py` and `aggregate.py` need more packages than the line below installs, at least `rich`, `plotly` and `pyyaml`. The demo with an API key: the engine sends a temperature, which version 2 of the `anthropic` package refuses, so every agent fails and the swarm reports 0.5 (tested against a stand-in, without network). Live orders: Polymarket has archived the client library that the engine uses, `py-clob-client`, as no longer functional. |
| Last checked | 25 Dec 2026, by an AI agent (unit tests without network, all links). It did not run the market scanner, any model call or any trading code. No person has checked this. |

## Where everything lives now

| Repo | Visibility | Purpose |
|---|---|---|
| **[ksk5429/kfish](https://github.com/ksk5429/kfish)** | 🔒 private | Production uv-workspace monorepo: 9-agent swarm, calibration spine, Korean Telegram bot |
| **[ksk5429/polymarket-oracle-risk](https://github.com/ksk5429/polymarket-oracle-risk)** | 🌍 public, MIT | Bayesian risk analyzer for Polymarket (UMA OO) resolutions. Installs from GitHub, not on PyPI |
| **[ksk5429/quant-notes](https://github.com/ksk5429/quant-notes)** | 🌍 public | Development notes, architecture decisions, review log — MkDocs Material site |
| **[ksk5429.github.io/quant-notes](https://ksk5429.github.io/quant-notes/)** | 🌍 live site | Published docs site (render target of the above) |

## What is K-Fish?

A swarm-intelligence forecasting stack built in the spirit of Tetlock's
Good Judgment Project but run by 9 orthogonal LLM personas (contrarian,
inside-view, outside-view, pre-mortem, devil's-advocate, quant,
geopolitical, macro, red-team). Multi-round Delphi aggregation, full
post-hoc calibration (isotonic + Venn-Abers + Mondrian conformal +
empirical-Bayes shrinkage ensemble), and a DuckDB ASOF-join warehouse
that ties every forecast to the market price at the moment it was made.

Baseline: Brier **0.2026** on a 200-market Polymarket retrodiction (lower is
better; always answering 50% gives 0.25). It is the score of run
`retro_v2_20260413_062123` on the
[Brier parity page](https://ksk5429.github.io/quant-notes/progress/brier-parity/),
taken before extremization.

- Older texts, including `CLAUDE.md` here, give **0.206** for 200 markets. The
  runner (`src/prediction/run_retrodiction.py`) saves two scores per run, before
  and after extremization. 0.206 is most likely the second score of the same run.
- The engine has not been shown to beat the crowd. The crowd figure quoted for
  comparison, 0.084, is Polymarket's own statistic for its resolved markets,
  not a score on these 200.
- The run files are not in this repository, so the scores cannot be recomputed
  here.

Full story + architecture at **[ksk5429.github.io/quant-notes](https://ksk5429.github.io/quant-notes/)**.

## Three headlines (April 2026)

- **The oracle-risk analyzer is public.** `polymarket-oracle-risk` holds a
  NumPyro Bayesian logistic model of manipulation risk for UMA-resolved
  Polymarket markets, a Zelenskyy-suit regression test and a refusal gate.
  No model fitted on real disputes is included, and it is not on PyPI.
- **Calibration is exact to the legacy baseline.** The new `kfish-core`
  reproduces the legacy engine's Brier to 4 decimal places on three
  archived retrodiction runs — first green on the ADR-0002 seven-night
  cutover gate (19 April). The docs site reports no later night. The check
  recomputes scores from stored forecasts; it does not compare the engines on
  new markets ([Validation](https://ksk5429.github.io/quant-notes/docs/validation/)).
- **Bot is paper-only, pending legal review.** Korean-first Telegram bot
  on Hyperliquid with per-user Fernet-encrypted agent wallets. Live
  mainnet blocked until Korean counsel reviews VASP + gambling-law
  classification (see [quant-notes/reviews/open-questions](https://ksk5429.github.io/quant-notes/reviews/open-questions/)).

## Canonical documents

Two planning documents drive the whole stack. Both live in the docs site:

- [90-Day Build Guide](https://ksk5429.github.io/quant-notes/blueprints/90-day-build-guide/)
- [Three-Repo GitHub Blueprint](https://ksk5429.github.io/quant-notes/blueprints/three-repo-blueprint/)

## How to engage

- **Read the docs site** (no login): <https://ksk5429.github.io/quant-notes/>
- **Suggest a correction or ask a question**: open an issue or
  [Discussion](https://github.com/ksk5429/quant-notes/discussions) on
  the quant-notes repo.
- **Install the public analyzer**:
  `pip install "git+https://github.com/ksk5429/polymarket-oracle-risk"`
- **Trading alpha / proprietary logic**: lives in the private `kfish`
  repo. Not publicly available.

## What happened to this repo

This repository was the original scratch-space before the work split into
three focused repos. It's kept as a **public index** (this README) so
inbound links keep working. The first engine is still here as well, 105
files (`src/`, `tests/`, `docs/`, `examples/`, `Swarm_Intelligence/`). That code
is historical; later work is in the repos above. Its unit tests run from the
repository root:

```bash
pip install loguru pydantic scikit-learn networkx scoringrules py-clob-client pytest pytest-asyncio hypothesis
python -m pytest
```

If you're looking at this repo via an inbound link from a paper,
a Google result, or a shared message, you probably want one of:

- **The paper/research story** → <https://ksk5429.github.io/quant-notes/docs/>
- **The oracle-risk package** → <https://github.com/ksk5429/polymarket-oracle-risk>
- **The development log** → <https://ksk5429.github.io/quant-notes/progress/build-log/>

## Contact

- GitHub: [@ksk5429](https://github.com/ksk5429)
- Email: ksk54299@gmail.com
- LinkedIn: [linkedin.com/in/ksk5429](https://www.linkedin.com/in/ksk5429)
- Questions & reviews: [quant-notes discussions](https://github.com/ksk5429/quant-notes/discussions)

## License

This repository's historical code stays under its original MIT license, which
`pyproject.toml` names. There is no LICENSE file here.
Each of the three new repos carries its own license — see each repo.

---

<sub>Last updated: 2026-12-25. If this README is stale, the truth lives at
<https://ksk5429.github.io/quant-notes/progress/build-log/>.</sub>
