import unittest

from oblivion.stream_filter import VisibleStreamFilter


def run(chunks):
    stream_filter = VisibleStreamFilter()
    return "".join(stream_filter.feed(chunk) for chunk in chunks) + stream_filter.finish()


class VisibleStreamFilterTests(unittest.TestCase):
    def test_split_think_tags(self):
        self.assertEqual(run(["<thi", "nk>secret</thi", "nk>Hello"]), "Hello")

    def test_analysis_prefix_and_tags(self):
        self.assertEqual(run(["Analysis: secret"]), "")
        self.assertEqual(
            run(["Hello <analysis>secret</analysis> world"]), "Hello  world"
        )

    def test_orphan_closing_and_unclosed_think(self):
        self.assertEqual(run(["secret</think>Visible"]), "Visible")
        self.assertEqual(run(["<think>secret"]), "")


if __name__ == "__main__":
    unittest.main()
