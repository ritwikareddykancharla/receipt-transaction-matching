# Commands for this repository. Bedrock targets need AWS credentials (AWS_PROFILE, AWS_REGION).
.PHONY: install data test lint feeds tune bench-pilot bench bench-sonnet analyze diagram serve

install:
	uv sync

data:            ## download SROIE and CORD v2 at pinned revisions, verify checksums
	uv run python scripts/fetch_data.py

test:
	uv run pytest -q

lint:
	uv run ruff check src bench tests scripts doc/make_architecture.py

feeds:           ## regenerate the card feeds (byte-identical; checksums in bench/dataset/manifest.json)
	uv run python -m bench.generate_feeds

tune:            ## tune the rules matcher and combined bands on the dev split (no model calls)
	uv run python -m bench.tune_rules

bench-pilot:     ## 5 receipts through every arm, then extrapolate the full-run cost
	uv run python -m bench.run_extraction --limit 5 --repeats 1
	uv run python -m bench.run_matching --limit 5
	uv run python -m bench.estimate_cost

bench:           ## full run: extraction (k=3) and matching (3 seeds x 4 decoy rates); about $2 on Bedrock
	uv run python -m bench.run_extraction
	uv run python -m bench.run_matching
	$(MAKE) analyze

bench-sonnet:    ## Sonnet 5.5 as the LLM-alone matcher, seed 1, 50% rate (about $2)
	uv run python -m bench.run_matching --arms llm --model us.anthropic.claude-sonnet-5-5 --suffix _sonnet --seeds 1 --rates 0.5

analyze:         ## recompute results.json, traces, README tables and UI data from the raw outputs
	uv run python -m bench.analyze
	uv run python -m bench.render_readme
	uv run python -m bench.build_ui_data

diagram:
	uv run python doc/make_architecture.py
	node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

serve:
	uv run uvicorn receipt_match.api:app_factory --factory --port 8000
