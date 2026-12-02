## Summary

Improves the error raised when an invalid `calculator_type` is supplied to the ASE input schema. The
message now lists the **accepted `calculator_type` field values** (e.g. `'emt'`, `'mace_mp'`) instead of
only the calculator **class names** (e.g. `EMTCalc`, `MaceCalc`).

## Motivation

The previous error said, for example:

> Calculator EMTCalc is not an allowed or available calculator. Available calculators are: ['MaceCalc', 'EMTCalc']

An LLM tool-calling agent that passed `calculator_type: "EMTCalc"` was told the available calculators
are `['MaceCalc', 'EMTCalc']` — i.e. the class names — so it would retry with the same invalid value and
loop until the recursion limit. Observed in practice with a local tool-calling model.

The new message names what the caller must actually pass:

> Calculator 'EMTCalc' is not an allowed or available calculator. Set 'calculator_type' to one of these
> accepted values: 'mace_mp', 'mace_off', 'mace_anicc', 'emt' (available calculators: ['MaceCalc', 'EMTCalc']).

## What's included

- `schemas/ase_input.py`: two small helpers (`_accepted_calculator_types`,
  `_accepted_calculator_type_hint`) that read each available calculator's `calculator_type` field
  (Literal members when constrained, else the default), and both validation error branches now include
  the accepted values while still listing the available classes for context.
- `tests/test_calculators.py`: regression test asserting the error names the accepted values.

## Testing

- `ruff check .` — clean.
- `pytest tests/ -k "not tblite"` — 465 passed, 29 skipped.
- Live: with this fix, a tool-calling agent that first guessed `"EMTCalc"` self-corrected to `"emt"` on
  the next call and completed the optimization.
