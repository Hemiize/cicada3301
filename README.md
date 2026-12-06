# cicada3301

Tools for the Cicada 3301 Liber Primus.

- `src/lp.py` - Gematria Primus, transcription parser, cipher primitives
- `src/solved.py` - decrypts every publicly solved section from the raw runes (`python -I src/solved.py`)
- `src/attacks.py` - classical attack battery on the unsolved sections 7-15
- `src/prefix_attack.py` - per-page prefix test that is immune to F-skip drift
- `data/` - transcription and key list from the rtkd/iddqd repository

Results and notes live in the Obsidian vault (Projects/cicada3301).
