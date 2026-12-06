PY ?= python

.PHONY: audit test hooks data

audit:
	$(PY) tools/firewall.py --all

test:
	$(PY) -m pytest -q

# the hook goes to the repository that holds this tree, which may be a larger one
hooks:
	printf '#!/bin/sh\nexec python3 "%s/tools/firewall.py" --staged --root "%s"\n' "$(CURDIR)" "$(CURDIR)" \
		> "$$(git rev-parse --git-path hooks)/pre-commit"
	chmod +x "$$(git rev-parse --git-path hooks)/pre-commit"

data:
	$(PY) scripts/data/00_download.py
	$(PY) scripts/data/01_unpack_hutubs.py
	$(PY) scripts/data/02_match_images.py
	$(PY) scripts/data/03_lift_landmarks.py
	$(PY) scripts/data/04_check_frame.py
	$(PY) scripts/data/05_qa_figures.py
	$(PY) scripts/data/06_make_folds.py
	$(PY) scripts/data/07_inventory.py
