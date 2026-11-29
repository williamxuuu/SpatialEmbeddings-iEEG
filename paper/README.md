# Paper draft

Anonymous AAAI-27 submission draft (target: Making Sense workshop, long paper, 7 pages, non-archival).

- **[`main.pdf`](main.pdf)**: latest compiled draft. Orange `[...]` text marks results still running (full Brain Treebank).
- `main.tex`: source. It contains no hand-typed results: every number is a macro from `generated/numbers.tex`, and tables and figures come from `generated/`.
- `main_flat.tex`: the same source as one file with every `\input` inlined. AAAI requires a single .tex file.
- `make_assets.py`: reads `../spatialResolutionTesting/results/` and writes `generated/`.
- `references.bib`: each entry checked against arXiv / Crossref.
- `aaai2027.sty`, `aaai2027.bst`, `ReproducibilityChecklist.tex`: unmodified from the AAAI-27 author kit.

## Rebuild

```bash
bash paper/build.sh                 # Lite results (6 people)
ASSETS=full bash paper/build.sh     # full Brain Treebank; each part falls back to Lite until its runs finish
bash paper/build.sh --no-assets     # text edits only
```

Needs pdfLaTeX + BibTeX (set `TEXBIN` to its bin folder). Before submitting, set `\draftfalse` in `main.tex` and make sure no `\pending` remains.
