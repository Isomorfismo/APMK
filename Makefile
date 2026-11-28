.PHONY: test gifs diagrams figures paper privacy-check

test:
	uv run python -m pytest -q

gifs:
	python scripts/generate_gifs.py --output-dir animations

diagrams:
	python scripts/generate_certificate_diagram.py --output-dir figures

figures:
	python scripts/generate_publication_figures.py --tables-dir tables --output-dir figures

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

privacy-check:
	python scripts/pre_release_privacy_audit.py .
