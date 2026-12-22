"""Language table for all languages supported by Whisper.

Codes are the ones Whisper uses (ISO 639-1, plus `haw`, `jw` and `yue`). Each language carries an
English name for the LLM prompt and an ISO 639-2/B tag for container metadata.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    """A supported language.

    Attributes:
        code: Whisper language code, e.g. `de`.
        name: English name, e.g. `German`.
        tag: ISO 639-2/B code for container metadata, e.g. `ger`.
    """

    code: str
    name: str
    tag: str


_TABLE: list[tuple[str, str, str]] = [
    ("af", "Afrikaans", "afr"),
    ("am", "Amharic", "amh"),
    ("ar", "Arabic", "ara"),
    ("as", "Assamese", "asm"),
    ("az", "Azerbaijani", "aze"),
    ("ba", "Bashkir", "bak"),
    ("be", "Belarusian", "bel"),
    ("bg", "Bulgarian", "bul"),
    ("bn", "Bengali", "ben"),
    ("bo", "Tibetan", "tib"),
    ("br", "Breton", "bre"),
    ("bs", "Bosnian", "bos"),
    ("ca", "Catalan", "cat"),
    ("cs", "Czech", "cze"),
    ("cy", "Welsh", "wel"),
    ("da", "Danish", "dan"),
    ("de", "German", "ger"),
    ("el", "Greek", "gre"),
    ("en", "English", "eng"),
    ("es", "Spanish", "spa"),
    ("et", "Estonian", "est"),
    ("eu", "Basque", "baq"),
    ("fa", "Persian", "per"),
    ("fi", "Finnish", "fin"),
    ("fo", "Faroese", "fao"),
    ("fr", "French", "fre"),
    ("gl", "Galician", "glg"),
    ("gu", "Gujarati", "guj"),
    ("ha", "Hausa", "hau"),
    ("haw", "Hawaiian", "haw"),
    ("he", "Hebrew", "heb"),
    ("hi", "Hindi", "hin"),
    ("hr", "Croatian", "hrv"),
    ("ht", "Haitian Creole", "hat"),
    ("hu", "Hungarian", "hun"),
    ("hy", "Armenian", "arm"),
    ("id", "Indonesian", "ind"),
    ("is", "Icelandic", "ice"),
    ("it", "Italian", "ita"),
    ("ja", "Japanese", "jpn"),
    ("jw", "Javanese", "jav"),
    ("ka", "Georgian", "geo"),
    ("kk", "Kazakh", "kaz"),
    ("km", "Khmer", "khm"),
    ("kn", "Kannada", "kan"),
    ("ko", "Korean", "kor"),
    ("la", "Latin", "lat"),
    ("lb", "Luxembourgish", "ltz"),
    ("ln", "Lingala", "lin"),
    ("lo", "Lao", "lao"),
    ("lt", "Lithuanian", "lit"),
    ("lv", "Latvian", "lav"),
    ("mg", "Malagasy", "mlg"),
    ("mi", "Maori", "mao"),
    ("mk", "Macedonian", "mac"),
    ("ml", "Malayalam", "mal"),
    ("mn", "Mongolian", "mon"),
    ("mr", "Marathi", "mar"),
    ("ms", "Malay", "may"),
    ("mt", "Maltese", "mlt"),
    ("my", "Burmese", "bur"),
    ("ne", "Nepali", "nep"),
    ("nl", "Dutch", "dut"),
    ("nn", "Norwegian Nynorsk", "nno"),
    ("no", "Norwegian", "nor"),
    ("oc", "Occitan", "oci"),
    ("pa", "Punjabi", "pan"),
    ("pl", "Polish", "pol"),
    ("ps", "Pashto", "pus"),
    ("pt", "Portuguese", "por"),
    ("ro", "Romanian", "rum"),
    ("ru", "Russian", "rus"),
    ("sa", "Sanskrit", "san"),
    ("sd", "Sindhi", "snd"),
    ("si", "Sinhala", "sin"),
    ("sk", "Slovak", "slo"),
    ("sl", "Slovenian", "slv"),
    ("sn", "Shona", "sna"),
    ("so", "Somali", "som"),
    ("sq", "Albanian", "alb"),
    ("sr", "Serbian", "srp"),
    ("su", "Sundanese", "sun"),
    ("sv", "Swedish", "swe"),
    ("sw", "Swahili", "swa"),
    ("ta", "Tamil", "tam"),
    ("te", "Telugu", "tel"),
    ("tg", "Tajik", "tgk"),
    ("th", "Thai", "tha"),
    ("tk", "Turkmen", "tuk"),
    ("tl", "Tagalog", "tgl"),
    ("tr", "Turkish", "tur"),
    ("tt", "Tatar", "tat"),
    ("uk", "Ukrainian", "ukr"),
    ("ur", "Urdu", "urd"),
    ("uz", "Uzbek", "uzb"),
    ("vi", "Vietnamese", "vie"),
    ("yi", "Yiddish", "yid"),
    ("yo", "Yoruba", "yor"),
    ("zh", "Chinese", "chi"),
    # Cantonese has no ISO 639-2 code of its own; containers only know `chi`
    ("yue", "Cantonese", "chi"),
]

LANGUAGES: dict[str, Language] = {code: Language(code, name, tag) for code, name, tag in _TABLE}

# ISO 639-2/T variants that differ from the /B tags above; ffprobe reports whatever the muxer wrote
_TERMINOLOGY_TAGS: dict[str, str] = {
    "bod": "bo",
    "ces": "cs",
    "cym": "cy",
    "deu": "de",
    "ell": "el",
    "eus": "eu",
    "fas": "fa",
    "fra": "fr",
    "hye": "hy",
    "isl": "is",
    "kat": "ka",
    "mkd": "mk",
    "mri": "mi",
    "msa": "ms",
    "mya": "my",
    "nld": "nl",
    "ron": "ro",
    "slk": "sk",
    "sqi": "sq",
    "zho": "zh",
}

_BY_TAG: dict[str, Language] = {
    # Later entries must not replace earlier ones: `chi` belongs to Chinese, not Cantonese
    **{lang.tag: lang for lang in reversed(LANGUAGES.values())},
    **{tag: LANGUAGES[code] for tag, code in _TERMINOLOGY_TAGS.items()},
}


def get_language(code: str) -> Language:
    """Look up a language by its Whisper code.

    Args:
        code: Language code as given by the user or reported by Whisper, case-insensitive.

    Returns:
        The matching language.

    Raises:
        ValueError: If the code is unknown; the message lists all valid codes.
    """
    try:
        return LANGUAGES[code.strip().lower()]
    except KeyError:
        valid = ", ".join(sorted(LANGUAGES))
        raise ValueError(f"unknown language code '{code}'; valid codes: {valid}") from None


def language_from_tag(tag: str | None) -> Language | None:
    """Map a container language tag to a language.

    Args:
        tag: ISO 639-2 (/B or /T) or ISO 639-1 tag from stream metadata, case-insensitive.

    Returns:
        The matching language, or None for missing, undetermined (`und`) or unknown tags.
    """
    if not tag:
        return None
    tag = tag.strip().lower()
    return _BY_TAG.get(tag) or LANGUAGES.get(tag)
