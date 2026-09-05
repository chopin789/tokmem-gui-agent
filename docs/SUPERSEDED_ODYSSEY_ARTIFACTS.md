# Superseded GUI-Odyssey artifacts

The first GUI-Odyssey cache pass used a strict-JSON adapter and did not mirror
the preserved evaluator's regex repairs or episode-local repeat-completion rule.
The following result families are retained only for audit history and must not
be cited:

- `artifacts/vera/r064/odyssey_sanity128/frozen_ac_transfer_results.json`
- `artifacts/vera/r065/odyssey_combined656.pt`
- `artifacts/vera/r065/odyssey_ordered_holdout/`
- `artifacts/vera/r065/odyssey_oof/`
- every Odyssey result under `artifacts/vera/r066/`

The `r064` and `r065` cache, descriptor, and candidate-bank files were rebuilt
in place after the parser fix. Their current hashes therefore differ from the
hashes recorded by the superseded result files.

Authoritative replacements are under `artifacts/vera/r067/` and
`artifacts/vera/r068/`. The parity gate
`artifacts/vera/r067/odyssey_evaluator_parity_audit.json` reproduces all 3,635
preserved 0/P labels with zero row-level mismatches.
