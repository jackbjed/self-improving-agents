# Agent-generated programs and worlds (object pushing)

Every file in this folder except this README and `MANIFEST.json` was written by the coding agent (Claude Code with
`claude-opus-5-5`) during the development sessions of the reported object-pushing experiments, and is kept byte for
byte as it was evaluated. These files are experimental artifacts: they are not formatted, linted or edited, and they
are not part of the framework's code.

```
<protocol>/zero_shot/program.py                 condition A: the zero-shot program every developed condition starts from
<protocol>/<condition>/session_<k>/program.py   the final program of a development session
<protocol>/<condition>/session_<k>/world.py     the session's final world: EVO's practice world, or the MPC conditions'
                                                world model (the program queries it at run time)
<protocol>/starting_world.py                    the starting world, written by a separate world-building session
<protocol>/starting_world_notes.md              the notes that session left for the C and EVO sessions
```

`<protocol>` is `standard` (90 % coverage) or `high_precision` (95 %); `<condition>` is `target_feedback` (B),
`fixed_world` (C), `evo`, `evo_mpc` or `ada_evo_mpc`. `MANIFEST.json` gives each file's sha256 and
each entry's protocol, condition and session name in the experiment records; for the zero-shot program and the
starting world it also gives the session's model use. Condition C's sessions practised in the unchanged starting world,
so their `world.py` entry points to `../../starting_world.py`. The standard protocol's C session
(`standard/fixed_world/session_1`) was added after the original standard results had been seen (its entry's `note`);
sessions are identified by protocol and name, so it is distinct from the high-precision `C_1`.

Evaluating them calls no model: see [../README.md](../README.md#the-evaluated-programs).
