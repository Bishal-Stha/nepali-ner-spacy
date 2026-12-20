"""Rule and gazetteer baseline for Nepali NER (PER / LOC / ORG)."""

from __future__ import annotations

from typing import List, Sequence, Set, Tuple

# Curated small Nepali gazetteer (not fitted on the test split).
LOC_SINGLE_TOKENS: Set[str] = {
    "नेपाल",
    "काठमाडौं",
    "पोखरा",
    "ललितपुर",
    "भक्तपुर",
    "विराटनगर",
    "वीरगञ्ज",
    "नेपालगञ्ज",
    "धरान",
    "बुटवल",
    "हेटौंडा",
    "जनकपुर",
    "जनकपुरधाम",
    "चितवन",
    "इलाम",
    "धनगढी",
    "भैरहवा",
    "सुर्खेत",
    "जुम्ला",
    "मुस्ताङ",
    "मनाङ",
    "रसुवा",
    "काभ्रे",
    "सिन्धुपाल्चोक",
    "पाल्पा",
    "दाङ",
    "रुपन्देही",
    "कीर्तिपुर",
    "लुम्बिनी",
    "धुलिखेल",
    "सोलुखुम्बु",
    "ताप्लेजुङ",
    "धनकुटा",
    "दार्चुला",
    "महेन्द्रनगर",
    "म्याग्दी",
    "बागलुङ",
    "कर्णाली",
    "सुदूरपश्चिम",
    "सगरमाथा",
    "लुक्ला",
    "जोमसोम",
    "सौराहा",
    "नगरकोट",
    "बन्दीपुर",
    "बसन्तपुर",
    "टंगाल",
    "बानेश्वर",
    "सिंहदरबार",
    "दुबई",
    "टोकियो",
    "पेरिस",
    "बैंकक",
    "फ्रान्स",
    "भारत",
    "दोहा",
    "बेइजिङ",
    "मुम्बई",
    "कोलम्बो",
    "बर्लिन",
    "जेनेभा",
    "बेंगलुरु",
}

LOC_PHRASES: Tuple[Tuple[str, ...], ...] = (
    ("बागमती", "प्रदेश"),
    ("गण्डकी", "प्रदेश"),
    ("लुम्बिनी", "प्रदेश"),
    ("कोशी", "प्रदेश"),
    ("मधेश", "प्रदेश"),
    ("कर्णाली", "प्रदेश"),
    ("फेवा", "ताल"),
    ("रारा", "ताल"),
    ("पृथ्वी", "राजमार्ग"),
    ("महेन्द्र", "राजमार्ग"),
    ("हुलाकी", "राजमार्ग"),
    ("दशरथ", "रंगशाला"),
    ("पोखरा", "रंगशाला"),
    ("पशुपतिनाथ", "मन्दिर"),
    ("जानकी", "मन्दिर"),
    ("मनकामना", "मन्दिर"),
    ("बौद्धनाथ", "स्तुपा"),
    ("भक्तपुर", "दरबार", "क्षेत्र"),
    ("पाटन", "दरबार", "क्षेत्र"),
    ("त्रिभुवन", "अन्तर्राष्ट्रिय", "विमानस्थल"),
)

LOC_HEAD_SUFFIXES: Set[str] = {"ताल", "मन्दिर", "राजमार्ग", "विमानस्थल", "रंगशाला", "जिल्ला", "प्रदेश"}

ORG_HEAD_SUFFIXES: Set[str] = {
    "बैंक",
    "मन्त्रालय",
    "विश्वविद्यालय",
    "महानगरपालिका",
    "उपमहानगरपालिका",
    "नगरपालिका",
    "गाउँपालिका",
    "क्याम्पस",
    "कलेज",
    "अस्पताल",
    "क्लब",
    "संघ",
    "आयोग",
    "बोर्ड",
    "प्राधिकरण",
    "दैनिक",
    "एयरलाइन्स",
    "लिग",
    "अदालत",
    "संसद्",
    "लिमिटेड",
}

ORG_PHRASES: Tuple[Tuple[str, ...], ...] = (
    ("नेपाल", "राष्ट्र", "बैंक"),
    ("नेपाल", "टेलिकम"),
    ("नेपाल", "प्रहरी"),
    ("नेपाल", "एयरलाइन्स"),
    ("नेपाल", "पर्यटन", "बोर्ड"),
    ("नेपाल", "क्रिकेट", "संघ"),
    ("अखिल", "नेपाल", "फुटबल", "संघ"),
    ("नेपाल", "भलिबल", "संघ"),
    ("नेपाल", "तेक्वान्दो", "संघ"),
    ("नेपाल", "ओलम्पिक", "कमिटी"),
    ("त्रिभुवन", "विश्वविद्यालय"),
    ("काठमाडौं", "विश्वविद्यालय"),
    ("पोखरा", "विश्वविद्यालय"),
    ("गोरखापत्र", "संस्थान"),
    ("रेडियो", "नेपाल"),
    ("सशस्त्र", "प्रहरी", "बल"),
    ("बुद्ध", "एयर"),
    ("यती", "एयरलाइन्स"),
    ("तारा", "एयर"),
    ("दराज", "नेपाल"),
    ("पठाओ", "नेपाल"),
    ("बीबीसी", "नेपाली", "सेवा"),
)

ORG_SINGLE_TOKENS: Set[str] = {
    "इसेवा",
    "खल्ती",
    "एनसेल",
    "वर्ल्डलिंक",
    "भायनेट",
    "फोन्पे",
    "सेतोपाटी",
    "रातोपाटी",
    "गुगल",
    "सीटीईभीटी",
}

HONORIFIC_TRIGGERS: Set[str] = {
    "श्री",
    "श्रीमती",
    "सुश्री",
    "डा.",
    "प्रो.",
    "प्रा.",
    "प्रा.डा.",
    "इन्जिनियर",
    "कप्तान",
    "प्रशिक्षक",
    "मेयर",
    "सांसद",
    "प्रधानमन्त्री",
    "पूर्वप्रधानमन्त्री",
    "अध्यक्ष",
    "गभर्नर",
    "सम्पादक",
    "सचिव",
}

POSTPOSITIONS: Set[str] = {
    "मा",
    "ले",
    "को",
    "का",
    "की",
    "बाट",
    "लाई",
    "सँग",
    "देखि",
    "सम्म",
    "द्वारा",
    "अनुसार",
    "र",
    "वा",
    "।",
    ",",
    "?",
    "!",
    "हुँदै",
    "स्थित",
}

COMMON_SURNAMES: Set[str] = {
    "थापा",
    "शर्मा",
    "अधिकारी",
    "पौडेल",
    "भट्टराई",
    "श्रेष्ठ",
    "गुरुङ",
    "लामा",
    "तामाङ",
    "राई",
    "लिम्बु",
    "मगर",
    "कार्की",
    "खनाल",
    "न्यौपाने",
    "घिमिरे",
    "गौतम",
    "महर्जन",
    "शाक्य",
    "बज्राचार्य",
    "बस्नेत",
    "कोइराला",
    "भण्डारी",
    "केसी",
    "पोखरेल",
    "शेर्पा",
    "ढकाल",
    "सुवेदी",
    "अर्याल",
    "पाण्डे",
}


class GazetteerTagger:
    """Deterministic dictionary + rule baseline for Nepali NER."""

    def predict(self, tokens: Sequence[str]) -> List[str]:
        n = len(tokens)
        tags = ["O"] * n

        def _is_free(start: int, end: int) -> bool:
            return all(tags[i] == "O" for i in range(start, end))

        def _assign(start: int, end: int, label: str) -> None:
            for i in range(start, end):
                tags[i] = f"B-{label}" if i == start else f"I-{label}"

        # 1. Longest known ORG and LOC phrases first
        phrase_rules: List[Tuple[Tuple[str, ...], str]] = [
            (p, "ORG") for p in ORG_PHRASES
        ] + [(p, "LOC") for p in LOC_PHRASES]
        phrase_rules.sort(key=lambda item: len(item[0]), reverse=True)

        for phrase, label in phrase_rules:
            plen = len(phrase)
            for i in range(n - plen + 1):
                if tuple(tokens[i : i + plen]) == phrase and _is_free(i, i + plen):
                    _assign(i, i + plen, label)

        # 2. Rule-based ORG/LOC spans ending in a strong head noun (e.g., X महानगरपालिका / X मन्त्रालय)
        for i, tok in enumerate(tokens):
            if tags[i] != "O":
                continue
            if tok in ORG_HEAD_SUFFIXES and i > 0 and tokens[i - 1] not in POSTPOSITIONS:
                if tokens[i - 1] not in {"नयाँ", "साना", "स्थानीय", "राष्ट्रिय"}:
                    start = i - 1
                    _assign(start, i + 1, "ORG")
            elif tok in LOC_HEAD_SUFFIXES and i > 0 and tokens[i - 1] not in POSTPOSITIONS:
                start = i - 1
                _assign(start, i + 1, "LOC")

        # 3. Honorific-triggered PER spans (2 tokens max after honorific, stopping at postpositions/punct)
        for i, tok in enumerate(tokens):
            if tok in HONORIFIC_TRIGGERS and i + 1 < n and tags[i + 1] == "O":
                if tokens[i + 1] in POSTPOSITIONS:
                    continue
                end = i + 2
                if end < n and tags[end] == "O" and tokens[end] not in POSTPOSITIONS:
                    end += 1
                _assign(i + 1, end, "PER")

        # 4. Known surname preceded by a free token -> PER (2-token name)
        for i, tok in enumerate(tokens):
            if tok in COMMON_SURNAMES and tags[i] == "O" and i > 0:
                if tags[i - 1] == "O" and tokens[i - 1] not in POSTPOSITIONS and tokens[i - 1] not in HONORIFIC_TRIGGERS:
                    _assign(i - 1, i + 1, "PER")

        # 5. Single-token ORG and LOC gazetteer lookups
        for i, tok in enumerate(tokens):
            if tags[i] != "O":
                continue
            if tok in ORG_SINGLE_TOKENS:
                tags[i] = "B-ORG"
            elif tok in LOC_SINGLE_TOKENS:
                tags[i] = "B-LOC"

        return tags

    def predict_batch(self, sentences: Sequence[Sequence[str]]) -> List[List[str]]:
        return [self.predict(toks) for toks in sentences]
