"""Verify extracted SPM model vs native neurun::UnigramTokenizer, token-for-token."""

import os
import subprocess
import sys

import sentencepiece as spm

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(os.path.dirname(HERE), "runtime", "build-harness", "tokenizer-harness.exe")
GGUF = r"C:\Users\Reign\Documents\Python Projects\VibeType\models\neutts\neutts-backbone-q8_0.gguf"
SPM_MODEL = os.path.join(HERE, "out", "minitts_spm.model")

WORDS = [
    "hello", "world,", "The", "quick", "brown", "fox", "jumps", "over", "lazy",
    "dog", "near", "river", "bank", "today.", "Hello", "thirty", "January",
    "fifteenth,", "twenty", "Doctor", "five", "percent.", "...", "?!",
    "12345", "x", "unbelievable", "internationalization", "aaaaaaaaaaaaaaaa",
    "the", "of", "and", "a", "to", "in", "is", "it",
    "antidisestablishmentarianism", "zqxjk", "naïve", "café", "résumé",
    "co-operate", "don't", "o'clock", "P", "M",
]


def main():
    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL)
    words_file = os.path.join(HERE, "out", "test_words.txt")
    with open(words_file, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(WORDS) + "\n")
    proc = subprocess.run([HARNESS, GGUF, "@file", words_file],
                          capture_output=True, text=True, encoding="utf-8", timeout=600)
    if proc.returncode != 0:
        print("harness failed rc=", proc.returncode)
        print(proc.stderr[-2000:])
        return 1
    native = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            native[parts[0]] = [int(x) for x in parts[1].split()] if parts[1].strip() else []
    ok = bad = 0
    for w in WORDS:
        mine = sp.encode(w)
        nat = native.get(w)
        if mine == nat:
            ok += 1
        else:
            bad += 1
            print(f"MISMATCH {w!r}: mine={mine} native={nat}")
    print(f"matched {ok}/{len(WORDS)}, mismatches {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
