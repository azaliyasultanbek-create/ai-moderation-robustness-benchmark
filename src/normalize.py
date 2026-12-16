"""Proposed method: normalise text BEFORE the moderation model sees it.

Written from general rules of how people disguise words online, not from our own
obfuscation code (src/perturbations.py):
  r1. Unicode NFKC + lower case            ("ＩＤＩＯＴ", "IdIoT" -> "idiot")
  r2. look-alike Cyrillic/Greek letters     ("іdіоt"            -> "idiot")
  r3. separators inside a word are removed  ("id.iot", "st*upid"  -> "idiot", "stupid")
  r4. digits/symbols used as letters        ("1d10t", "$tupid"    -> "idiot", "stupid")
  r5. a letter repeated 3+ times -> once    ("traaaash"           -> "trash")
Words without any letter (numbers), @mentions, #hashtags and links are left alone.

Revision options (used only for the ablation study, defaults reproduce the paper's N):
  skip      set of rule names {"r1", ..., "r5"} to switch off (leave-one-out ablation)
  keep_case r1 applies NFKC but keeps upper/lower case (for the cased RoBERTa model)
"""
import re
import unicodedata
LOOKALIKE = dict(zip('аеорсхуіјкмнтвѕһӏοαεικνρτυχ', 'aeopcxyijkmhtbshloaeiknptux'))
LOOKALIKE_UPPER = dict(zip('АВЕКМНОРСТХУІΑΒΕΗΙΚΜΝΟΡΤΧΥ', 'ABEKMHOPCTXYIABEHIKMNOPTXY'))
LEET = {'0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't', '8': 'b', '@': 'a', '$': 's'}
RULES = ('r1', 'r2', 'r3', 'r4', 'r5')

def normalize_word(word: str, skip=frozenset()) -> str:
    if word.startswith(('@', '#', 'http')) or not re.search('[A-Za-z]', word):
        return word
    if 'r3' not in skip:
        word = re.sub('(?<=\\w)[.*_\\-](?=\\w)', '', word)
    if 'r4' not in skip:
        word = ''.join((LEET.get(ch, ch) for ch in word))
    if 'r5' not in skip:
        word = re.sub('(.)\\1{2,}', '\\1', word)
    return word

def normalize(text: str, skip=frozenset(), keep_case: bool=False) -> str:
    skip = frozenset(skip)
    if 'r1' not in skip:
        text = unicodedata.normalize('NFKC', text)
        if not keep_case:
            text = text.lower()
    if 'r2' not in skip:
        table = {**LOOKALIKE, **LOOKALIKE_UPPER} if keep_case or 'r1' in skip else LOOKALIKE
        text = ''.join((table.get(ch, ch) for ch in text))
    return ' '.join((normalize_word(w, skip) for w in text.split()))

def make_normalizer(variant: str):
    """'N' = full normalizer; 'N-r3' = without rule r3; 'N-case' = case-preserving r1."""
    if variant == 'N':
        return normalize
    if variant == 'N-case':
        return lambda t: normalize(t, keep_case=True)
    if variant.startswith('N-r') and variant[2:] in RULES:
        rule = variant[2:]
        return lambda t: normalize(t, skip={rule})
    raise ValueError(f'unknown normalizer variant {variant!r}')
