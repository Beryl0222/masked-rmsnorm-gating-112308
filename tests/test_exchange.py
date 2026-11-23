"""核对交换资料的字段和数值关系。"""
import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "data" / "exchange.json"
        self.data = json.loads(source.read_text(encoding="utf-8"))

    def test_exchange_data(self):
        p=self.data['parts'][0]
        self.assertTrue(p['valid'][0][1] and p['values'][0][1]==0)
        self.assertTrue((not p['valid'][1][1]) and p['values'][1][1]!=0)
        self.assertEqual(len(self.data['delivery'][1]),2)
        self.assertEqual(set(self.data['group_packs'][0]) & set(self.data['group_packs'][1]),{1})
