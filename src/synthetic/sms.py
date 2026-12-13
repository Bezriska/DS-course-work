"""Build the reduced SMS split and generate synthetic English messages."""
from collections import defaultdict
import random
import re
import unicodedata

from common import BASE_COUNTS, OWNER, QUOTAS, ROOT, SEED, read_csv, write_csv

RAW = ROOT / "data/sms_spam/raw/SMSSpamCollection"
OUT = ROOT / "data/sms_spam/synthetic"
SPAM_SHARE = 0.134

SLOTS = {
    "person": "Sam Alex Jo Mira Ben Priya Noah Tess Ari Lee Jules Robin Dani Morgan Casey Riley".split(),
    "place": ["the cafe", "the library", "the station", "the park entrance", "the bus stop",
              "the front gate", "the bakery", "the gym", "the office", "the bookshop", "the food court"],
    "time": ["at 6", "after lunch", "around noon", "by half past four", "after class", "at 7:30",
             "before dinner", "in twenty minutes", "at nine", "tomorrow morning", "on Friday"],
    "item": ["the keys", "the blue bag", "the charger", "your notebook", "the tickets", "the book",
             "the headphones", "the spare umbrella", "your scarf", "the shopping list", "my lunch box"],
    "event": ["the match", "the meeting", "the film", "the workshop", "the rehearsal", "class", "the picnic"],
    "product": ["weekend stays", "garden furniture", "phone cases", "meal boxes", "fitness classes",
                "coffee pods", "sunglasses", "shoe orders", "pet supplies", "home lighting", "winter coats",
                "storage boxes"],
    "deal": ["20% off", "half price", "free delivery", "a two-for-one deal", "30% off", "a bonus gift"],
    "reward": ["a shopping voucher", "a weekend break", "a gift hamper", "a set of cinema tickets",
               "a travel voucher", "a mystery prize", "a pair of headphones"],
    "deadline": ["before Friday", "by midnight", "this weekend", "while slots last", "today", "by Sunday"],
    "brand": ["Oaklane Offers", "North Ember Deals", "Cedar Loop Rewards", "Juniper Cart", "Pebble Leaf Club",
              "Amber Row Shop", "Mossbank Select", "Blue Kettle Market"],
    "code": ["SAVE10", "GIFT20", "WEEKEND", "BONUS15", "OAK20", "TODAY", "DEAL5", "SPRING25"],
}

TEMPLATES = {
    "ham": {
        "plans": [
            "Hey {person}, does {place} {time} work for you?",
            "Still meeting {time}? I can wait at {place}.",
            "{place} was packed last time. Shall we go {time} instead?",
            "Just checking we're still on for {event} {time}.",
            "Are you coming to {event}, or should I give your spot to {person}?",
            "Yep, {time} works. I'll text when I get to {place}.",
        ],
        "logistics": [
            "Could you bring {item} when we meet {time}?",
            "I left {item} near {place}. Can you pick it up?",
            "Ask {person} if they still have {item}, please.",
            "Found {item}. I'll drop it off {time}.",
            "Sorry, running a bit late. Meet me at {place} {time}?",
            "{person} is on the way with {item}. Should be there {time}.",
        ],
        "conversation": [
            "{person} told me about {event}. How did it go?",
            "Thanks for helping with {event}, {person}. Really appreciate it.",
            "Just got back from {event}. Call me {time} and I'll tell you about it.",
            "Hey {person}, did I leave {item} with you?",
            "Yep, I saw {person} near {place} earlier. Why?",
            "Sorry I missed your call, {person}. Free to talk {time}?",
        ],
        "updates": [
            "{event} has moved to {place}. It still starts {time}.",
            "Hi {person}, I'll be at {place} {time} to collect {item}.",
            "The group for {event} is meeting at {place} {time}. See you there.",
            "{person} has cancelled {event}. Can you let the others know?",
            "{item} will be ready for collection at {place} {time}.",
            "Reminder from {person}: bring {item} to {event}.",
        ],
    },
    "spam": {
        "sale": [
            "{brand}: get {deal} on {product} {deadline}. Use {code} at checkout.",
            "FLASH OFFER from {brand}! Shop {product} {deadline} to get {deal}.",
            "This week's deal: {deal} on {product}. Enter {code} with {brand}.",
            "Save on {product} with {brand}. Your code is {code}. Redeem {deadline}.",
            "{product} SALE: {deal} with code {code}. Ends {deadline}.",
        ],
        "prize": [
            "{brand} has selected your entry for {reward}! Claim {deadline}. Ref {code}.",
            "Prize alert: {reward} is reserved for you. Claim {deadline} with reference {code}.",
            "Good news from {brand}: you qualified for {reward}. Confirm {deadline}.",
            "LAST CHANCE to claim {reward}. Quote {code} {deadline}.",
        ],
        "membership": [
            "Get {deal} on {product} when you join {brand}. Offer available {deadline}.",
            "{brand} member deal: {deal} on {product}. Enrol {deadline} to qualify.",
            "Exclusive invitation from {brand}. Register {deadline} to unlock {deal} on {product}.",
        ],
    },
}

REPHRASES = {
    "are you": "r u", "see you": "see u", "you are": "you're", "i am": "I'm",
    "do not": "don't", "cannot": "can't", "let me know": "tell me",
    "as soon as possible": "as soon as you can", "at the moment": "right now",
    "a little": "a bit", "thanks": "thank you", "message": "msg", "text message": "text",
    "tomorrow": "tmrw", "tonight": "tonite", "right now": "now", "at home": "home",
    "please": "pls", "let's": "let us", "nothing": "not anything", "something": "a thing",
    "call me back": "ring me back", "call me": "ring me", "call now": "ring now",
    "for free": "at no cost", "selected": "chosen", "reply": "respond",
    "winner": "prize winner", "voucher": "coupon", "claim": "redeem", "prize": "reward",
    "mobile phone": "mobile", "to receive": "to get", "to win": "for a chance to win",
    "offer ends": "deal ends", "special offer": "special deal", "valid until": "expires",
    "i will": "I'll", "i'll": "I will", "you will": "you'll", "you'll": "you will",
    "i have": "I've", "i've": "I have", "we are": "we're", "we will": "we'll",
    "you have": "you've", "we have": "we've", "it is": "it's", "that is": "that's",
    "can you": "could you", "could you": "can you", "would you": "will you",
    "do you want to": "would you like to", "would like": "would love",
    "want to": "wanna", "going to": "gonna", "have to": "gotta",
    "talk to you": "speak to you", "pick up": "collect", "find out": "check",
    "take care": "look after yourself", "i think": "I reckon", "i guess": "I suppose",
    "i'm sorry": "sorry", "i am sorry": "sorry", "ok": "okay", "okay": "ok",
    "thank you": "thanks", "no problem": "no worries", "am fine": "am doing fine",
    "good morning": "morning", "good night": "night", "take a look": "have a look",
    "right away": "straight away", "at least": "at a minimum", "really": "truly",
    "because": "cos", "with you": "with u", "for you": "for u", "love you": "love u",
    "let me": "lemme", "give me": "gimme", "by the way": "btw", "for your information": "fyi",
    "as well": "too", "a lot of": "lots of", "anyway": "in any case", "a few": "a couple of",
    "guaranteed": "assured", "expires": "ends", "now available": "available now",
    "congratulations": "congrats", "limited time": "a short time", "free entry": "entry at no cost",
}
PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(REPHRASES, key=len, reverse=True))) + r")(?!\w)", re.I)


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def template_key(text):
    return re.sub(r"\d+", "0", normalized(text))


def load_original():
    with RAW.open(encoding="utf-8") as file:
        return [(index, *line.rstrip("\r\n").split("\t", 1)) for index, line in enumerate(file, 1)
                if line.strip()]


def base_split(original, rng):
    groups = defaultdict(list)
    for index, label, text in original:
        groups[template_key(text)].append((index, label, text))
    by_label = defaultdict(list)
    for group in groups.values():
        labels = {row[1] for row in group}
        if len(labels) == 1:
            by_label[group[0][1]].append(group[0])
    for rows in by_label.values():
        rng.shuffle(rows)
    base = []
    offset = {"ham": 0, "spam": 0}
    for split, total in BASE_COUNTS.items():
        spam = round(total * SPAM_SHARE)
        for label, count in (("spam", spam), ("ham", total - spam)):
            start = offset[label]
            selection = by_label[label][start:start + count]
            assert len(selection) == count
            for index, raw_label, text in selection:
                base.append(dict(id=f"uci_{index:05d}", split=split, label=raw_label, text=text))
            offset[label] += count
    return base


def new_sms(label, rng):
    family = rng.choice(list(TEMPLATES[label]))
    template = rng.choice(TEMPLATES[label][family])
    values = {key: rng.choice(choices) for key, choices in SLOTS.items() if "{" + key + "}" in template}
    return template.format(**values), family


def rephrase(text, rng):
    matches = list(PATTERN.finditer(text))
    if not matches:
        # A mild typo approximates the noise in real SMS without changing the label.
        eligible = [
            match for match in re.finditer(r"(?<![\w@./-])[A-Za-z]{6,}(?![\w@./-])", text)
            if any(a.lower() != b.lower() for a, b in zip(match[0][1:-1], match[0][2:-1]))
        ]
        if not eligible:
            return None, ""
        word = rng.choice(eligible)
        positions = [i for i in range(1, len(word[0]) - 2) if word[0][i].lower() != word[0][i + 1].lower()]
        i = word.start() + rng.choice(positions)
        return text[:i] + text[i + 1] + text[i] + text[i + 2:], "internal_typo"
    match = rng.choice(matches)
    replacement = REPHRASES[match[0].lower()]
    if match[0].isupper():
        replacement = replacement.upper()
    elif match[0][0].isupper():
        replacement = replacement[0].upper() + replacement[1:]
    return text[:match.start()] + replacement + text[match.end():], "lexical_rewrite"


def main():
    rng = random.Random(SEED)
    original = load_original()
    base = base_split(original, rng)
    used = {normalized(row[2]) for row in original}
    manual_file = ROOT / "data/sms_spam/manual/messages.csv"
    if manual_file.is_file():
        used.update(normalized(row["text"]) for row in read_csv(manual_file))
    output = []
    train = [row for row in base if row["split"] == "train"]
    rng.shuffle(train)
    train.sort(key=lambda row: not bool(PATTERN.search(row["text"])))
    used_parents = set()
    generated, augmented = QUOTAS["sms"]
    for method, total in (("generated", generated), ("augmented", augmented)):
        spam = round(total * SPAM_SHARE)
        number = 0
        for label, count in (("spam", spam), ("ham", total - spam)):
            for _ in range(count):
                parent_id = ""
                if method == "generated":
                    for attempt in range(10_000):
                        text, technique = new_sms(label, rng)
                        if normalized(text) not in used:
                            break
                    else:
                        raise RuntimeError(f"No unused {label} template combinations")
                else:
                    for parent in train:
                        if parent["id"] in used_parents or parent["label"] != label:
                            continue
                        text, technique = rephrase(parent["text"], rng)
                        if text is not None and normalized(text) not in used:
                            break
                    else:
                        raise RuntimeError(f"Too few {label} training parents eligible for augmentation")
                    parent_id = parent["id"]
                    used_parents.add(parent_id)
                number += 1
                used.add(normalized(text))
                output.append(dict(id=f"sms_{OWNER}_{method}_{number:03d}", owner=OWNER, method=method,
                                   technique=technique, split="train", parent_id=parent_id, label=label, text=text))
    write_csv(OUT / "base_split.csv", base)
    write_csv(OUT / "messages.csv", output)
    print(f"SMS: {len(base)} base, {len(output)} synthetic")


if __name__ == "__main__":
    main()
