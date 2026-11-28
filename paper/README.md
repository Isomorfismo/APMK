# LaTeX manuscript draft

Build from this directory with:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The manuscript is an archival companion to the alpha research release, not a
peer-reviewed publication. It reports the confirmatory result narrowly, gives
the certificate proof, and states the statistical and geometric limitations.
No DOI or venue is assigned. The author line uses the requested GitHub handle;
no legal name or contact details are stored in the paper source. References are
embedded in `main.tex` so the PDF builds without a BibTeX toolchain;
`references.bib` is supplied as a reusable bibliography source.
