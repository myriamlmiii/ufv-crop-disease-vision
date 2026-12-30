import unittest
import csv
from report import evaluate


class ReportTest(unittest.TestCase):
    def setUp(self):
        with open("example.csv") as f:
            self.rows = list(csv.DictReader(f))

    def test_results(self):
        d = evaluate(self.rows)
        self.assertEqual(d["accuracy"],.75)
        self.assertEqual(d["per_class"]["spots"]["recall"],2/3)

    def test_leakage(self):
        self.rows[-1]["group"]="a"
        with self.assertRaises(ValueError):
            evaluate(self.rows)

    def test_missing_prediction(self):
        self.rows[-1]["pred"]=""
        with self.assertRaises(ValueError):
            evaluate(self.rows)
