import unittest

from unikoodi.licences import SOURCES, book_copyright, commercial_use


class LicenceTests(unittest.TestCase):
    def test_registry_marks_non_commercial_sources(self):
        self.assertTrue(commercial_use(["goemotions", "xed", "gutenberg", "wikipedia"]))
        self.assertFalse(commercial_use(["goemotions", "dair-emotion"]))
        self.assertFalse(commercial_use(["nrc-colour"]))
        self.assertFalse(commercial_use(["openwebtext"]))  # unclear counts as no
        self.assertTrue(all(s.attribution and s.url for s in SOURCES.values()))

    def test_training_modes_use_registered_sources(self):
        try:
            from unikoodi.emotion.config import LICENCE_SOURCES
        except ImportError:  # the [emotion] extra pulls in torch via the package
            self.skipTest("needs the [emotion] extra")
        self.assertTrue(commercial_use(LICENCE_SOURCES["commercial"]))
        self.assertFalse(commercial_use(LICENCE_SOURCES["research"]))
        for names in LICENCE_SOURCES.values():
            self.assertTrue(set(names) <= set(SOURCES))


class BookCopyrightTests(unittest.TestCase):
    def test_life_plus_70_for_authors_and_translators(self):
        y = 2026
        self.assertEqual(book_copyright("Dante Alighieri, 1265-1321; Leino, Eino, 1878-1926 [Translator]",
                                        year=y), "public domain")
        self.assertEqual(book_copyright("Kivi, Aleksis, 1834-1872", year=y), "public domain")
        self.assertEqual(book_copyright("Haanpää, Pentti, 1905-1955", year=y), "public domain")  # 1955 + 70
        self.assertEqual(book_copyright("Onerva, L., 1882-1972", year=y), "us only")
        self.assertEqual(book_copyright("Plato, 428? BCE-348? BCE; Someone, 1900-1980 [Translator]", year=y),
                         "us only")  # the translation is still protected

    def test_unknown_and_ancient(self):
        self.assertEqual(book_copyright("Homer, 751? BCE-651? BCE", year=2026), "public domain")
        self.assertEqual(book_copyright("Guiguzi, active 4th century B.C.", year=2026), "public domain")
        self.assertEqual(book_copyright("Various", year=2026), "us only")
        self.assertEqual(book_copyright("Zhang, Chao, 1650-", year=2026), "us only")  # no death year
        self.assertEqual(book_copyright(None), "us only")

    def test_copyrighted_gutenberg_ebooks(self):
        header = "*** This is a COPYRIGHTED Project Gutenberg eBook. Details Below. ***"
        self.assertEqual(book_copyright("Kafka, Franz, 1883-1924", header), "copyrighted")


if __name__ == "__main__":
    unittest.main()
