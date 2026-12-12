# Convenience wrappers around SwiftPM and the scripts in scripts/.
# Puzzles: P=3, P=e1, P="1 2 3", P=all

P ?= all

.PHONY: build release run ui test bench bench-md format lint lint-fast new-day clean hooks sync-skills

build:            ## Debug build of everything
	swift build

release:          ## Optimized build of everything
	swift build -c release

run:              ## Solve puzzles:            make run P=e1
	swift run -c release aoc2026 $(P)

ui:               ## Open the visualizer:       make ui P=e1
	swift run aoc2026-viz $(filter-out all,$(P))

test:             ## Unit tests (examples + real-input cross-checks when input is cached)
	swift test

bench:            ## Benchmarks (release):      make bench P=e1
	swift run -c release aoc2026 --bench $(P)

bench-md:         ## Benchmarks + write BENCHMARKS.md
	swift run -c release aoc2026 --bench --markdown BENCHMARKS.md $(P)

format:           ## Format Swift + Metal in place
	scripts/format.sh

lint:             ## Formatting check, SwiftLint, Metal -Weverything, GPU purity, warnings-as-errors build
	scripts/lint.sh

lint-fast:        ## lint without the warnings-as-errors build
	scripts/lint.sh --fast

hooks:            ## Enable the privacy and verification hooks for this clone
	@case "$$(git config --get core.hooksPath)" in \
		.githooks) exit 0 ;; \
		"") for hook in "$$(git rev-parse --git-path hooks)"/*; do \
			case "$$hook" in *.sample) continue ;; esac; \
			if [ -f "$$hook" ] && [ -x "$$hook" ]; then echo "Existing hook $$hook"; exit 1; fi; \
		done ;; \
		*) echo "Existing hooksPath, install manually"; exit 1 ;; \
	esac
	git config --local core.hooksPath .githooks

sync-skills:      ## Mirror canonical Codex skills for Claude
	@for file in .agents/skills/*/SKILL.md; do \
		output=".claude/$${file#.agents/}"; \
		mkdir -p "$$(dirname "$$output")" && cp "$$file" "$$output" || exit 1; \
	done
	scripts/check-policy.py

new-day:          ## Scaffold a day:            make new-day D=3 [T="Title"]
	scripts/new-day.sh $(D) $(if $(T),"$(T)")

clean:
	swift package clean
	rm -rf .build/lint

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | expand -t 18
