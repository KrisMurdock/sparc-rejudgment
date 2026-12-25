# SPARC manuscript

`submission.tex` is a non-anonymous preprint-mode ACL-style manuscript prepared
for arXiv: *When Rejudgment Trails Probability Averaging: Controlled Peer
Feedback in Natural Language Inference*. It has not been checked against a
venue-specific call for papers.

The manuscript uses the unmodified official ACL style files in `template/`,
the checked `submission.bib`, and the four vector PDFs in `../figures/`. The
TeX source contains no host-specific paths; author contact information is
recorded in the title block. The appendix states frozen selection, coverage,
metric definitions, and ledger hashes.

## Build

From the repository root, with TeX Live and BibTeX installed:

```bash
./scripts/build_paper.sh
```

The equivalent manual sequence from this `paper/` directory is:

```bash
TEXINPUTS=template//: pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
BSTINPUTS=template//: bibtex submission
TEXINPUTS=template//: pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
TEXINPUTS=template//: pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
```

The build checks for undefined references and citations and removes LaTeX
intermediates after success. The current preprint PDF is 11 A4 pages including
references and appendix; the main text ends near the top of page 8. If the
manuscript is later submitted to a conference, confirm that call for exact
page, appendix, and artifact rules.

## Figures

The manuscript includes four vector figures from `../figures/`:

- `protocol.pdf` (from editable `protocol.svg`);
- `main-results.pdf`;
- `reliability.pdf`;
- `robustness.pdf`.

To regenerate the three statistical figures into a local output directory:

```bash
python -m sparc.conll_study.plot_extended \
  <extended-analysis.json> \
  <output-dir>/reliability.pdf \
  --metrics <metrics.json> \
  --probe <temperature-probe-analysis.json>
```

To convert the editable protocol SVG with CairoSVG:

```bash
python -c "import cairosvg, sys; cairosvg.svg2pdf(url='../figures/protocol.svg', write_to=sys.argv[1])" <output-dir>/protocol.pdf
```

`scripts/reproduce_offline.sh --plots` automates both steps from frozen local
inputs without overwriting the committed paper figures. All four figures use
Times-compatible Liberation Serif; install that font to reproduce the
typography. PDF output uses embedded TrueType fonts with no Type 3 fonts or
bitmap images.

## Template provenance

`template/` contains the official ACL LaTeX style files from
[acl-org/acl-style-files](https://github.com/acl-org/acl-style-files) at commit
`d5adc823ff0f80f98c80405ca0ab66c68e684409`. The `.sty`, `.bst`, and example
`.tex` files are unmodified. `template/acl-style-files.zip` is the fixed
upstream archive for Overleaf use. These are general *ACL style files; a
venue-specific submission must still check the eventual call for exact rules.

## Files

| File | Contents |
| --- | --- |
| `submission.tex` | Non-anonymous arXiv preprint manuscript |
| `submission.bib` | Checked bibliography |
| `submission.pdf` | Compiled preprint PDF |
| `working-paper.md` | Longer working draft with additional provenance notes |
| `template/` | Unmodified official ACL style files and provenance notes |
