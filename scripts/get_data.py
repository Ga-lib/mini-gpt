"""Download public domain Bengali books from Bengali Wikisource.

Writes data/input.txt (the training text) and data/SOURCES.md (where it came from).
"""
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

API = "https://bn.wikisource.org/w/api.php"
AGENT = "mini-gpt/0.1 (https://github.com/Ga-lib/mini-gpt)"
MIN_CHARS = 500_000

# (page title on Wikisource, author, year the author died)
BOOKS = [
    ("কপালকুণ্ডলা (বঙ্কিমচন্দ্র চট্টোপাধ্যায়, ১৮৭০)", "Bankim Chandra Chattopadhyay", 1894),
    ("আনন্দমঠ (১৮৮৩)", "Bankim Chandra Chattopadhyay", 1894),
    ("দুর্গেশনন্দিনী", "Bankim Chandra Chattopadhyay", 1894),
    ("বিষবৃক্ষ", "Bankim Chandra Chattopadhyay", 1894),
    ("কৃষ্ণকান্তের উইল", "Bankim Chandra Chattopadhyay", 1894),
    ("গল্পগুচ্ছ (প্রথম খণ্ড)", "Rabindranath Tagore", 1941),
    ("গল্পগুচ্ছ (দ্বিতীয় খণ্ড)", "Rabindranath Tagore", 1941),
    ("গোরা", "Rabindranath Tagore", 1941),
    ("পল্লী-সমাজ", "Sarat Chandra Chattopadhyay", 1938),
    ("দেবদাস", "Sarat Chandra Chattopadhyay", 1938),
    ("শ্রীকান্ত (প্রথম পর্ব)", "Sarat Chandra Chattopadhyay", 1938),
]

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt"}
# Parts of a Wikisource page that are not the book itself.
SKIP_CLASS = re.compile(r"ws-noexport|noprint|mw-editsection|pagenum|reference|headertemplate|mw-headline-anchor|toc")


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = []  # open tags inside a skipped part

    def handle_starttag(self, tag, attrs):
        if tag in BLOCK and not self.skip:
            self.parts.append("\n")
        if tag in VOID:
            return
        a = dict(attrs)
        marked = SKIP_CLASS.search(f"{a.get('class') or ''} {a.get('id') or ''}")
        if self.skip or tag in {"style", "script", "table"} or marked:
            self.skip.append(tag)

    def handle_endtag(self, tag):
        if self.skip:
            if tag in self.skip:
                while self.skip.pop() != tag:
                    pass
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html):
    parser = TextExtractor()
    parser.feed(html)
    return "".join(parser.parts)


def clean(text):
    """Keep Bengali letters, digits, punctuation and line breaks."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[^\u0980-\u09FF\u0964\u0965\u200c\u200d\\s.,;:!?'\"()\u2018\u2019\u201c\u201d\u2014\u2013-]", "", text)
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.split("\n"))
    # A line with no Bengali letter is page furniture.
    lines = (line if re.search("[\u0985-\u09B9]", line) else "" for line in lines)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def api(**params):
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                time.sleep(1)  # be polite to a free service
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))


def natural_key(title):
    digits = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", title.translate(digits))]


def page_titles(book):
    """The book's main page plus all its chapter subpages."""
    titles, cont = [], {}
    while True:
        data = api(action="query", list="allpages", apprefix=book + "/", aplimit="max",
                   apfilterredir="nonredirects", **cont)
        titles += [p["title"] for p in data["query"]["allpages"]]
        if "continue" not in data:
            break
        cont = data["continue"]
    # With chapters, the main page is only a contents list.
    return sorted(titles, key=natural_key) or [book]


def fetch_book(book):
    texts = []
    for title in page_titles(book):
        data = api(action="parse", page=title, prop="text", redirects="1")
        if "parse" in data:
            texts.append(clean(html_to_text(data["parse"]["text"])))
    return "\n\n".join(t for t in texts if t)


def main(out_dir=Path(__file__).resolve().parent.parent / "data"):
    texts, rows, missing = [], [], []
    for title, author, died in BOOKS:
        text = fetch_book(title)
        print(f"{len(text):>9,} characters  {title}", flush=True)
        if len(text) < 5_000:
            missing.append(title)
            continue
        texts.append(text)
        link = "https://bn.wikisource.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        rows.append(f"| [{title}]({link}) | {author} | {died} | {len(text):,} |")

    corpus = "\n\n".join(texts) + "\n"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "input.txt").write_text(corpus, encoding="utf-8")
    report = [
        "# Data sources", "",
        f"Downloaded from Bengali Wikisource on {date.today()}.",
        "The authors died more than 60 years ago, so the books are in the public domain.",
        "Wikisource page text is shared under CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/", "",
        "| Book | Author | Died | Characters |", "|---|---|---|---|", *rows, "",
        f"Total: {len(corpus):,} characters, {len(set(corpus))} different characters.",
    ]
    if missing:
        report += ["", "Not found or too short, so left out: " + ", ".join(missing)]
    (out_dir / "SOURCES.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    if len(corpus) < MIN_CHARS:
        sys.exit(f"Only {len(corpus):,} characters. Need {MIN_CHARS:,}. Check the titles.")


if __name__ == "__main__":
    main()
