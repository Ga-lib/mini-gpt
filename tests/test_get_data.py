import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import get_data


class GetDataTest(unittest.TestCase):
    def test_skips_page_furniture(self):
        html = ('<div class="ws-noexport"><div>বাদ</div></div><style>.a{}</style>'
                '<p>আমি <span class="pagenum">১২</span>যাই।<br>তুমি এসো।</p>')
        self.assertEqual(get_data.clean(get_data.html_to_text(html)), "আমি যাই।\nতুমি এসো।")

    def test_clean_removes_english_lines(self):
        self.assertEqual(get_data.clean("Printed in Calcutta.\nবই"), "বই")

    def test_chapters_sort_by_bengali_number(self):
        titles = ["ক/১০", "ক/২"]
        self.assertEqual(sorted(titles, key=get_data.natural_key), ["ক/২", "ক/১০"])

    def test_writes_text_and_sources(self):
        real = get_data.fetch_book
        get_data.fetch_book = lambda title: "ক" * 60_000
        try:
            with tempfile.TemporaryDirectory() as tmp:
                get_data.main(Path(tmp))
                self.assertIn("Total:", (Path(tmp) / "SOURCES.md").read_text(encoding="utf-8"))
                self.assertGreater(len((Path(tmp) / "input.txt").read_text(encoding="utf-8")), 500_000)
        finally:
            get_data.fetch_book = real


if __name__ == "__main__":
    unittest.main()
