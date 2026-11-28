import unittest
from robust_data import long_marks,key,CASES,MORE_QUESTIONS,TRAIN_NAMES,DEV_NAMES

class ReadingTests(unittest.TestCase):
    def test_long_vowel_variants(self):
        self.assertEqual(long_marks("きょおわいいてんき"),"きょーわいーてんき")
        self.assertEqual(long_marks("りょおり"),"りょーり")
        self.assertEqual(long_marks("せえかつ"),"せーかつ")
        self.assertEqual(long_marks("しゅうかん"),"しゅーかん")
    def test_consonants_punctuation_and_existing_marks(self):
        self.assertEqual(long_marks("がっこお。こーひー"),"がっこー。こーひー")
        self.assertEqual(long_marks("かんたん"),"かんたん")
    def test_split_keys(self):
        self.assertEqual(key("あ。い、う！え？\n"),"あいうえ")
    def test_family_and_value_splits(self):
        self.assertEqual(len(CASES),40)
        self.assertEqual({r[0] for r in CASES},set(MORE_QUESTIONS))
        self.assertFalse(set(TRAIN_NAMES)&set(DEV_NAMES))

if __name__=="__main__":unittest.main()
