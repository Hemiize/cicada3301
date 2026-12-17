<p align="center">
  <img src="assets/banner.svg" alt="cicada3301: tools and a full attack log for the unsolved pages of the Liber Primus" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/solved%20sections-reproduced-5b8a4b" alt="Solved sections reproduced">
  <img src="https://img.shields.io/badge/sections%207%E2%80%9315-unsolved-e0b25c" alt="Sections 7-15 unsolved">
  <img src="https://img.shields.io/badge/scripts-430%2B-6b5e45" alt="430+ scripts">
  <img src="https://img.shields.io/badge/license-MIT-7a7162" alt="MIT">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#where-things-stand">Where things stand</a> ·
  <a href="#leads">Leads</a> ·
  <a href="#ruled-out">Ruled out</a> ·
  <a href="#layout">Layout</a> ·
  <a href="docs/ANALYSIS.md">Full analysis log</a>
</p>

---

The Liber Primus is the runic book from the Cicada 3301 puzzles. Its first pages were solved by the community; sections 7–15 (12,956 runes, 2,896 words) have resisted every attempt since 2014.

This repository has two things:

1. **A reproducer.** `src/solved.py` decrypts every publicly solved section straight from the raw runes, with automatic detection of the "F-skips".
2. **An attack log.** More than 430 scripts, each with its result file and a planted-plaintext control, and [`docs/ANALYSIS.md`](docs/ANALYSIS.md): every round of tests, what was tried, with which control, and what came out.

> [!NOTE]
> **No plaintext.** Nothing here decrypts sections 7–15. What it offers is a measured fingerprint of the cipher, a list of leads graded by how well they hold up, and a long list of cipher families that are excluded with working controls.

## Quick start

```powershell
git clone https://github.com/Hemiize/cicada3301.git
cd cicada3301
cd src
python -I solved.py                    # standard library only
pip install -r ..\requirements.txt      # numpy, scipy, numba, mpmath, Pillow for the attack scripts
```

```text
=== section 0: atbash; F-skips at []; dictionary coverage 91%
A WARNNG. BELIEUE NOTHNG FROM THIS BOOC. EXCEPT WHAT YOU CNOW TO BE TRUE. ...
=== section 1: vigenere key DIVINITY; plaintext F unencrypted; F-skips at [48, 74, 84, ...]
| WELCOME. WELCOME PILGRIM TO THE GREAT JOURNEY TOWARD THE END OF ALL THNGS. ...
```

Run scripts from `src/` with `python -I <script>.py`; they read the transcription from `data/` and write their results next to the repository root, one `.txt` per script (`echo_profile.py` → `echo_profile.txt`). `src/lp.py` holds the Gematria Primus, the transcription parser and the cipher primitives.

**Progress dashboard:** `python -I dashboard/server.py` serves a local page at <http://127.0.0.1:8377> with the graded evidence, hypotheses, plan, running jobs and the analysis log.

## Where things stand

| | |
| :--- | :--- |
| Solved sections 0–6, 16–17 | reproduced from the runes by `solved.py` (Atbash, Atbash + shift, Vigenère with F-skips, the prime-totient stream, plaintext) |
| Section 10 number grid | explained: the 4×4 grid is \|3301 − prime(Fₙ)\| for the Fibonacci numbers, read as a spiral |
| Sections 7–15 | **unsolved**; flat in every statistic except one |
| The one anomaly | only **86 doubled runes** (0.66 %) where a random or added-key text gives 3.45 % |

The deficit means the encipherer looked at the previous cipher rune and avoided repeating it. No additive or autokey scheme with a text-independent key produces it.

## Leads

Graded in an independent audit that recounted everything on both halves of the text. None of them gives a decoder.

| Lead | Grade | What it is |
| :--- | :--- | :--- |
| **Five-apart echo + parity split** | probably real | Inside a word, a rune equals the rune five places later more often than chance. Words whose rune indices (F = 0 … EA = 28) add up to an even number carry the echo at the full English rate (6.93 %); odd-sum words carry none (2.95 %). The parity acts like a fair coin per word. |
| **First-rune avoidance** | probably real | Odd-sum words of exactly equal length, up to five words apart, almost never start with the same rune: 2 of 522 pairs, against about 18 expected. |
| **Word lengths without order** | firm | The word-length histogram looks like English counted in letters, but the layout carries no word order (no long last word before a full stop, no long–short rhythm). |
| Sharing among nearby even-sum words | weak | About one nearby pair in five to ten seems to share a key; one stretch in section 14 stands out but cannot be read. |
| Six-apart law, D-J-U B-E-I repeat, EA lead | dropped | Chance on recount. |

Model that fits all of it: two kinds of word; even-sum words cycle through five fresh scrambled alphabets, odd-sum words use a fresh alphabet at every place, plus a rule that skips doubles. Nothing found in the text tells a reader which alphabets were chosen.

## Ruled out

Each with planted controls that the test recovers:

- Periodic keys up to about 500 (with key skips), key restarts at clause, line, paragraph, page or section, position-based keys, block and Hill ciphers, finite-memory autokeys.
- About 40 number-theoretic streams at every offset (additive, multiplicative, difference domain), 84,000 formula sequences, all of the OEIS as additive, multiplicative and step keys.
- PRNG seeds (Python, NumPy, MSVC, glibc, Java), passphrase hash and RC4 streams, small modular generators, LFSRs, linear recurrences mod 29 of order 1–4.
- Running keys from Emerson, the Mabinogion, Blake, *Liber AL* and the King James Bible.
- Per-word shifts, affine maps or a fixed tableau, Quagmire alphabets, 448,438 keyword-mixed alphabets, the Wheatstone clock cipher, earlier cipher runes as key at any lag.

The complete list, with the numbers, is in [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Layout

| Path | What |
| :--- | :--- |
| `src/` | every script (`lp.py` = core library, `solved.py` = reproducer, `track.py` = dashboard tracker) |
| `*.txt` in the root | result files, one per script run |
| `data/` | transcription, key list, OutGuess messages, key texts |
| `dashboard/` | local progress dashboard (`server.py`, `index.html`, `board.json`, `progress.json`) |
| `docs/ANALYSIS.md` | the full analysis log |
| `oeis_cache.npz` | 278,885 OEIS sequences, cached for the key sweeps |
| `*_map.md` | maps of outside attack ledgers (open-liber-primus, susurr.app and others) against this work |

`src/fetch_material.py` downloads the larger outside material (OEIS, Gutenberg texts, page images) into `downloads/`, with progress and SHA-256 checks; that folder is not committed.

## Sources and credits

- Rune transcription and key list: the community transcription from the [rtkd/iddqd](https://github.com/rtkd/iddqd) repository.
- `oeis_cache.npz` is derived from [The On-Line Encyclopedia of Integer Sequences](https://oeis.org), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); that file stays under that license.
- Emerson's *Essays* and *Liber AL vel Legis* are public-domain texts used as test keys.
- Other public work that reports the same fingerprint: [jens-wedin/liber-primus](https://github.com/jens-wedin/liber-primus), [Leo-Y-Zhang/LiberPrimusAnalysis](https://github.com/Leo-Y-Zhang/LiberPrimusAnalysis), open-liber-primus, susurr.app/cicada.

## License

Code and write-up: [MIT](LICENSE). Data files keep the terms of their sources (see above).
