# Repository map

## Current release

The latest Guardian-Angel release is **v5.1.0**. The top-level suite entry point
is `guardian_angel_suite.py`; its `VERSION` and `ENGINE_VERSION` are both 5.1.0.
Research-only prototype notice and clinical-use boundaries in the README apply
to the whole repository.

## Where to look

| Path | Role |
| --- | --- |
| `guardian_angel_suite.py` | Main suite and command-line entry point |
| `guardian_angel_*.py` | Current suite modules: orchestration, signal integrity, domains, and monitors |
| `subtools/` | Standalone Breath-Watch, Heart-Watch, Night-Watch, and open-source research tools |
| `tests/` | Full-system and 1,000-stream gauntlet runners |
| `run_all_self_tests.py` | Aggregate standalone self-test runner |
| `benchmarks/` | Research benchmark scripts |
| `benchmarks/results/` | Recorded benchmark output snapshots |
| `docs/releases/RELEASE_NOTES_v*.md` | Release history; latest is `RELEASE_NOTES_v5.1.0.md` |
| `docs/` | User manuals and project documentation |
| `wm_compact.py` | Compact Watchmaker compatibility interface |

## Version cues

- The suite version is **v5.1.0**. Component modules and subtools have their own
  versions and may be older; those are not competing suite releases.
- `run_all_self_tests.py` is the preferred aggregate self-test runner.
- The standalone tools under `subtools/` are kept separate from the suite modules
  so their independent entry points remain explicit.
