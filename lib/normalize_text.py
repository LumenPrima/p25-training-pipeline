"""Normalize spelled-out numbers in Scribe transcriptions to digits.

Handles dispatch-style patterns:
  - Compound numbers: "twenty-two" -> "22"
  - Sequential single digits: "three nine seven five" -> "3975"
  - Times: "twenty-one thirty-eight" -> "2138"
  - Ordinals: leave as-is (rare in dispatch)

Dispatch word substitutions loaded from dispatch_words.json if present,
otherwise uses built-in defaults.
"""

import json
import re
from pathlib import Path

# --- Configurable dispatch word substitutions ---
_DEFAULT_DISPATCH_WORDS = {
    "Medicaid": "_medic_eight_",   # special handler
    "Mickey": "_medic_eight_",     # special handler (case-insensitive)
    "Medi": "Medic",               # truncated
    "Tax": "Tac",
    "tax": "tac",
    "Italian": "Battalion",
}

# Default: look for dispatch_words.json in data/ relative to this file
_DISPATCH_WORDS_PATH = Path(__file__).parent.parent / "data" / "dispatch_words.json"


def _load_dispatch_words(path=None):
    """Load dispatch word substitutions from JSON file, or use defaults."""
    p = Path(path) if path else _DISPATCH_WORDS_PATH
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return dict(_DEFAULT_DISPATCH_WORDS)


DISPATCH_WORDS = _load_dispatch_words()

# --- Fix common Scribe misrecognitions ---
_SINGLE_DIGITS = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'}


def set_dispatch_words_path(path):
    """Reload dispatch words from a different path (used by config)."""
    global DISPATCH_WORDS
    DISPATCH_WORDS = _load_dispatch_words(path)


def fix_dispatch_words(text):
    """Fix common Scribe misrecognitions in dispatch audio."""

    def _fix_medic_eight(m):
        following = m.group(1).strip().lower() if m.group(1) else ''
        first_word = following.split()[0] if following else ''
        if first_word in _SINGLE_DIGITS:
            return 'Medic eight ' + m.group(1).strip()
        else:
            return 'Medic ' + m.group(1).strip() if m.group(1) else 'Medic'

    text = re.sub(r'Medicaid\b\s*(.*?)(?=\.|,|$|\?|!)', _fix_medic_eight, text)
    text = re.sub(r'Mickey\b\s*(.*?)(?=\.|,|$|\?|!)', _fix_medic_eight, text, flags=re.IGNORECASE)

    for pattern, replacement in DISPATCH_WORDS.items():
        if replacement == "_medic_eight_":
            continue
        text = re.sub(r'\b' + re.escape(pattern) + r'\b(?!\w)', replacement, text)

    return text


# Build lookup tables
WORD_TO_DIGIT = {
    'zero': 0, 'oh': 0,
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
    'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13,
    'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
    'eighteen': 18, 'nineteen': 19,
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    'hundred': 100, 'thousand': 1000,
}

NUMBER_WORDS = set(WORD_TO_DIGIT.keys())

HYPHEN_PATTERN = re.compile(
    r'\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)'
    r'-(one|two|three|four|five|six|seven|eight|nine)\b',
    re.IGNORECASE
)

_SINGLES = r'one|two|three|four|five|six|seven|eight|nine'
OH_PATTERN = re.compile(
    r'\b(' + _SINGLES + r')-oh-(' + _SINGLES + r')\b',
    re.IGNORECASE
)

YEAR_OLD_PATTERN = re.compile(
    r'\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)'
    r'-(one|two|three|four|five|six|seven|eight|nine)-year-old\b',
    re.IGNORECASE
)


def _resolve_oh(match):
    """Convert 'one-oh-one' -> 101, 'three-oh-seven' -> 307."""
    first = WORD_TO_DIGIT[match.group(1).lower()]
    last = WORD_TO_DIGIT[match.group(2).lower()]
    return f"{first}0{last}"


def _resolve_hyphenated(match):
    """Convert 'twenty-two' -> 22."""
    tens = WORD_TO_DIGIT[match.group(1).lower()]
    ones = WORD_TO_DIGIT[match.group(2).lower()]
    return str(tens + ones)


def _resolve_year_old(match):
    """Convert 'eighty-four-year-old' -> '84-year-old'."""
    tens = WORD_TO_DIGIT[match.group(1).lower()]
    ones = WORD_TO_DIGIT[match.group(2).lower()]
    return f"{tens + ones}-year-old"


def _is_number_word(word):
    """Check if a word is a number word (ignoring trailing punctuation)."""
    return word.lower().rstrip('.,!?;:') in NUMBER_WORDS


def _has_trailing_punct(word):
    """Check if a word ends with punctuation that should break a number sequence."""
    return bool(re.search(r'[.,!?;:]$', word))


def _get_number_value(word):
    """Get numeric value of a number word."""
    return WORD_TO_DIGIT.get(word.lower().rstrip('.,!?;:'))


def _get_trailing_punct(word):
    """Extract trailing punctuation from a word."""
    m = re.search(r'([.,!?;:]+)$', word)
    return m.group(1) if m else ''


def normalize_numbers(text):
    """Convert spelled-out numbers to digits in dispatch transcription text."""
    # Step 0: Fix common Scribe misrecognitions
    text = fix_dispatch_words(text)

    # Step 1: Handle "X-year-old" patterns first
    text = YEAR_OLD_PATTERN.sub(_resolve_year_old, text)

    # Step 2: Handle "X-oh-Y" patterns (one-oh-one -> 101)
    text = OH_PATTERN.sub(_resolve_oh, text)

    # Step 3: Handle remaining hyphenated compounds (twenty-two -> 22)
    text = HYPHEN_PATTERN.sub(_resolve_hyphenated, text)

    # Step 4: Handle sequences of number words
    words = text.split()
    result = []
    i = 0

    while i < len(words):
        if not _is_number_word(words[i]):
            result.append(words[i])
            i += 1
            continue

        run = []
        while i < len(words) and _is_number_word(words[i]):
            run.append(words[i])
            if _has_trailing_punct(words[i]):
                i += 1
                break
            i += 1

        digits = _convert_number_run(run)
        result.append(digits)

    text = ' '.join(result)
    text = smush_spaced_digits(text)
    return text


def _convert_number_run(words):
    """Convert a run of number words to digit string.

    Dispatch convention: numbers are usually read as digit sequences
    or as compound pairs (e.g., "thirty-nine seventy-five" = "3975").
    """
    if not words:
        return ''

    trailing = _get_trailing_punct(words[-1])

    values = []
    for w in words:
        v = _get_number_value(w)
        if v is not None:
            values.append((v, w))

    if not values:
        return ' '.join(words)

    result_parts = []
    j = 0
    while j < len(values):
        val, word = values[j]

        if j + 1 < len(values) and values[j + 1][0] == 100:
            result_parts.append(str(val * 100))
            j += 2
            if j < len(values) and values[j][0] < 100:
                combined = val * 100 + values[j][0]
                result_parts[-1] = str(combined)
                j += 1
        elif j + 1 < len(values) and values[j + 1][0] == 1000:
            result_parts.append(str(val * 1000))
            j += 2
        elif val == 100 or val == 1000:
            result_parts.append(word)
            j += 1
        else:
            result_parts.append(str(val))
            j += 1

    digit_str = ''.join(result_parts)
    return digit_str + trailing


def smush_spaced_digits(text):
    """Collapse 'digit(s) space digit(s)' sequences into single numbers.

    Only merges digit groups separated by plain spaces.
    E.g., '4 22' -> '422', '39 75' -> '3975'
    But:  '3, 7' stays '3, 7'
    """
    return re.sub(r'(\d) (?=\d)', r'\1', text)


# --- Tests ---
if __name__ == '__main__':
    tests = [
        ("Medic twenty-two", "Medic 22"),
        ("Engine twenty-six", "Engine 26"),
        ("Quint twenty-one, Engine twenty-six, Medic twenty-two, Medic twenty-five unavailable for training.",
         "Quint 21, Engine 26, Medic 22, Medic 25 unavailable for training."),
        ("thirty-nine seventy-five Roosevelt", "3975 Roosevelt"),
        ("Twenty-one thirty-eight.", "2138."),
        ("three nine seven five Roosevelt", "3975 Roosevelt"),
        ("One, George. Two, Adam, Mary. Three, seven, Robert.",
         "1, George. 2, Adam, Mary. 3, 7, Robert."),
        ("Medic seventy-six at Air Springs?", "Medic 76 at Air Springs?"),
        ("Southbound seventy-one from the twenty-five mile marker.",
         "Southbound 71 from the 25 mile marker."),
        ("eighty-four-year-old male", "84-year-old male"),
        ("one oh seven hours", "107 hours"),
        ("Engine one-oh-one responding.", "Engine 101 responding."),
        ("Medic two-oh-five en route.", "Medic 205 en route."),
        ("three-oh-seven hours.", "307 hours."),
        ("Station nine-oh-two, go ahead.", "Station 902, go ahead."),
        ("Court two three eight?", "Court 238?"),
        ("Hamilton four twenty-two. Go ahead, four twenty-two.",
         "Hamilton 422. Go ahead, 422."),
        ("Fifty-four, bravo one?", "54, bravo 1?"),
        ("Medicaid five transporting atrium.", "Medic 85 transporting atrium."),
        ("Medicaid one, you're en route.", "Medic 81, you're en route."),
        ("Medicaid three is clear.", "Medic 83 is clear."),
        ("Medicaid two en route.", "Medic 82 en route."),
        ("Medicaid eighty-five en route to atrium.", "Medic 85 en route to atrium."),
        ("Medicaid eighty-five available.", "Medic 85 available."),
        ("Base from Medicaid.", "Base from Medic."),
        ("Medicaid E-Six just got dispatched?", "Medic E-Six just got dispatched?"),
        ("Medi five transporting atrium.", "Medic 5 transporting atrium."),
        ("Mickey two, Mickey two, you're being activated.",
         "Medic 82, Medic 82, you're being activated."),
        ("Mickey Four, you're activated.", "Medic 84, you're activated."),
        ("Base from Mickey one.", "Base from Medic 81."),
        ("Tax four six, go ahead.", "Tac 46, go ahead."),
        ("Columbus and Tac two oh seven.", "Columbus and Tac 207."),
        ("Italian sixteen, go ahead.", "Battalion 16, go ahead."),
        ("Italian fifty-one on scene.", "Battalion 51 on scene."),
        ("Six Harbor twenty-seven EMS has been dispatched thirty-four sixty Hoover Road, "
         "three four six zero Hoover Road for an eighty-four-year-old male, possible stroke. "
         "Fifteen twenty-six.",
         "6 Harbor 27 EMS has been dispatched 3460 Hoover Road, "
         "3460 Hoover Road for an 84-year-old male, possible stroke. "
         "1526."),
        ("apartment three, floor two", "apartment 3, floor 2"),
        ("Medic twenty-two, Engine seven", "Medic 22, Engine 7"),
        ("twenty-two on scene, seven en route", "22 on scene, 7 en route"),
    ]

    print("Number normalization tests:")
    print("=" * 80)
    all_pass = True
    for inp, expected in tests:
        got = normalize_numbers(inp)
        status = "OK" if got == expected else "DIFF"
        if status == "DIFF":
            all_pass = False
        print(f"\n  [{status}] Input:    {inp}")
        if status == "DIFF":
            print(f"         Expected: {expected}")
            print(f"         Got:      {got}")
        else:
            print(f"         Output:   {got}")

    print(f"\n{'='*80}")
    print(f"{'All passed!' if all_pass else 'Some differences -- review above.'}")
