# Figures

The manuscript uses four vector PDFs in this directory. The editable protocol
diagram is also kept as SVG. README-specific illustrations live in
[`../assets/`](../assets/).

| Figure | Manuscript role | Source |
| --- | --- | --- |
| `protocol.svg` / `protocol.pdf` | Study conditions and rotating reviewer roles | Editable SVG; convert with CairoSVG |
| `main-results.pdf` | Descriptive GLUE Brier means and matched contrasts | `sparc/conll_study/plot_extended.py` |
| `reliability.pdf` | One-vs-rest 10-bin reliability curves for Luna feedback and peer pool | `sparc/conll_study/plot_extended.py` |
| `robustness.pdf` | Exploratory alternative pools and temperature-probe shifts | `sparc/conll_study/plot_extended.py` |

## Regeneration

The statistical figures are deterministic functions of frozen offline JSONs and
make no model calls. With the optional analysis extras installed
(`python -m pip install -e ".[analysis]"`), run:

```bash
./scripts/reproduce_offline.sh \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --repeated-data-dir experiments/data/repeated-pipeline \
  --repeated-run-dir experiments/results/repeated-pipeline-v1 \
  --probe-plan-dir experiments/data/conll-temperature-probe-v1 \
  --probe-run-dir experiments/results/conll-temperature-probe-v1 \
  --output-dir experiments/results/reproduced \
  --plots
```

The regenerated PDFs are written under
`experiments/results/reproduced/figures/`; the committed figures are not
overwritten. All four figures use Times-compatible Liberation Serif and embed
TrueType fonts with no Type 3 fonts or raster images.
