import io
import unittest
from unittest.mock import patch

from writer.console import tolerate_unencodable_output


class TestConsole(unittest.TestCase):
    def test_unencodable_characters_do_not_raise(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp932", write_through=True)
        with patch("sys.stdout", stream):
            with self.assertRaises(UnicodeEncodeError):
                print("café")
            tolerate_unencodable_output()
            print("曲名 — café")
        self.assertIn("曲名 ? caf?", raw.getvalue().decode("cp932"))

    def test_replaced_stream_is_left_alone(self):
        """テストなどで StringIO に差し替えられていても落ちないか"""
        with patch("sys.stdout", io.StringIO()) as stream:
            tolerate_unencodable_output()
            print("café")
        self.assertEqual(stream.getvalue(), "café\n")


if __name__ == "__main__":
    unittest.main()
