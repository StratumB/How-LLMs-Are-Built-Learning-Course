# Convenience targets. The git tags are the "progress markers" for the curriculum.
.PHONY: setup test demo tag-help
setup:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
test:
	pytest
demo:                  ## the full pipeline end-to-end on CPU (~1-2 min)
	python -m llmbuild prepare-data
	python -m llmbuild train --steps 300
	python -m llmbuild sample --prompt "To be" --tokens 120
tag-help:
	@echo "End each module by tagging the repo, e.g.:  git tag module-03 && git commit -am 'module 3: attention'"
