"""Verify Python English frontend vs native neutts_normalise oracle.

Compares whitespace-split unit streams (what the backbone actually consumes)
plus exact-string match rate on a dictation-realistic corpus.

Usage (app venv, needs neutts installed for the oracle DLL):
    python verify_frontend.py [--show N]
"""

import argparse
import ctypes as C
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_frontend_en import normalise_english  # noqa: E402

CORPUS = [
    "Hello world, this is a simple test sentence.",
    "It costs $5 on 3 May.",
    "The price is 1,234.56 dollars.",
    "Meet me at 3:30 PM on January 15th, 2026.",
    "The temperature is -5 degrees and rising 10%.",
    "Call Dr. Smith at (555) 123-4567.",
    "In 2024, about 3.5 million people visited.",
    "She earned $45k per year plus a 2.5% bonus.",
    "The meeting is at 9:00 a.m. sharp.",
    "Half past three, quarter to five.",
    "He is 6'2\" tall and weighs 180 lbs.",
    "The first, second, and third place winners get $100, $50, and $25.",
    "Volume 3, Chapter 12, page 101.",
    "The ratio is 3:2, that's 50% more.",
    "Between 9 and 5, Monday to Friday.",
    "It happened on March 3rd, 1998.",
    "Room 101, building B, floor 2.",
    "Temperature 98.6 degrees Fahrenheit.",
    "The train leaves at 14:25 and arrives at 16:40.",
    "Please call me at 555-123-4567 tomorrow.",
    "Covid-19 cases rose 50% in the first quarter.",
    "The iPhone 15 Pro costs 1,199 dollars.",
    "Version 2.0.1 fixes three bugs.",
    "She bought 2.5 kilograms of apples for £12.50.",
    "Meet at the office at 8:45 in the morning.",
    "The 1990s were great, and the 90s too.",
    "World War II ended in 1945.",
    "King Henry VIII had six wives.",
    "It is 70 degrees outside, a perfect day.",
    "Please send 3 copies to 14 Oak Street.",
    "The password is code 4821, ending in 21.",
    "About 1/2 cup and 3/4 teaspoon of salt.",
    "He ran 10 kilometers in 42 minutes.",
    "The file is at 192.168.1.1 on the server.",
    "Order number 88412, reference ABC-1234.",
    "FY2026 budget is $2.5 million.",
    "The car gets 35 mpg and cost $28,000.",
    "Watch the video at 12 percent speed... actually at 1.5x.",
    "Email me at home between 6 and 7 pm.",
    "The meeting moved from 3pm to 4:30pm.",
    # adversarial additions
    "The U.S. economy grew 2.1% in Q3.",
    "Flight UA1234 departs at 7:05 AM from gate B12.",
    "My SSN is 123-45-6789, don't share it.",
    "That's a 50/50 chance and a 3/4 majority.",
    "He scored 23 points in the 4th quarter.",
    "The recipe needs 2 1/2 cups of flour.",
    "IP address 10.0.0.1 and domain example.com.",
    "She speaks 3 languages fluently.",
    "Section 5.2.1 covers this in detail.",
    "The novel was published in Jan. 2020.",
    "Mr. Jones and Mrs. Smith arrived at 8:15.",
    "It costs €1.50 or ¥500 for the ticket.",
    "The temperature dropped to -10°C overnight.",
    "Call 1-800-FLOWERS or visit the shop.",
    "St. Louis is on 5th Avenue near Dr. Martin Luther King Jr. Boulevard.",
    "Chapter XII, verse 3, page 248.",
    "The ratio 16:9 looks better on a 4K screen.",
    "Win by 3, lose by 2: scores were 98-95.",
    "The URL is https://example.com/path?x=1&y=2.",
    "He earned an A+ in MATH 101.",
    "Room service ext. 2047, billing ext. 55.",
    "Between 2 and 4 PM on Tuesdays.",
    "The vaccine is 95% effective after dose 2.",
    "ISBN 978-0-13-468599-1 costs $49.99.",
]


def native_normalise(text):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "..", "..", "VibeType"))
    from core.neutts_engine import _load_lib, _get_model
    lib = _load_lib()
    model = _get_model()
    lib.neutts_normalise.restype = C.c_int
    lib.neutts_normalise.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_char_p)]
    out = C.c_char_p()
    st = lib.neutts_normalise(model, text.encode("utf-8"), b"en", C.byref(out))
    if st != 0 or not out.value:
        raise RuntimeError(f"normalise failed st={st}")
    result = out.value.decode("utf-8")
    lib.neutts_string_free(out)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    exact = 0
    unit_match = 0
    shown = 0
    for text in CORPUS:
        want = native_normalise(text)
        got = normalise_english(text)
        is_exact = want == got
        is_units = want.split() == got.split()
        exact += is_exact
        unit_match += is_units
        if not is_exact and shown < args.show:
            shown += 1
            print(f"IN : {text!r}")
            print(f"nat: {want!r}")
            print(f"got: {got!r}")
            print()
    print(f"exact-string: {exact}/{len(CORPUS)} ({100*exact/len(CORPUS):.0f}%)")
    print(f"unit-stream : {unit_match}/{len(CORPUS)} ({100*unit_match/len(CORPUS):.0f}%)")


if __name__ == "__main__":
    main()
