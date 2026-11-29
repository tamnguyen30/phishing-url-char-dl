"""Character perturbations: deterministic, phishing-only, and of the requested size."""
import random
import unittest

import numpy as np

from robustness import CONDITIONS, PERTURBATIONS, drop_digits, evaluate, homoglyph, insert, perturb_phishing, swap, tld_com


class PerturbationTests(unittest.TestCase):
    def test_edit_sizes(self):
        rng = random.Random(0)
        for n in (1, 3):
            out = homoglyph("paypal.com", n, rng)
            self.assertEqual(sum(a != b for a, b in zip(out, "paypal.com")), n)
        self.assertEqual(len(insert("paypal.com", 3, rng)), len("paypal.com") + 3)
        swapped = swap("paypal.com", 1, rng)
        self.assertEqual(sorted(swapped), sorted("paypal.com"))
        self.assertEqual(homoglyph("xyz", 3, rng), "xyz")  # nothing to replace -> unchanged
        self.assertEqual(len(drop_digits("a-1-b2.net", 3, rng)), len("a-1-b2.net") - 3)

    def test_tld_com(self):
        rng = random.Random(0)
        self.assertEqual(tld_com("paypal-verify.xyz/login?a=1", 1, rng), "paypal-verify.com/login?a=1")
        self.assertEqual(tld_com("https://www.shop.co.uk:8080/x", 1, rng), "https://www.shop.co.com:8080/x")
        self.assertEqual(tld_com("example.com/path", 1, rng), "example.com/path")
        self.assertEqual(tld_com("192.168.0.1/login", 1, rng), "192.168.0.1/login")

    def test_only_phishing_edited_and_deterministic(self):
        urls, y = ["legit-example.com", "secure-login-paypal1.net"], [0, 1]
        for kind in PERTURBATIONS:
            a = perturb_phishing(urls, y, kind, 3, seed=42)
            self.assertEqual(a[0], urls[0])
            self.assertNotEqual(a[1], urls[1])
            self.assertEqual(a, perturb_phishing(urls, y, kind, 3, seed=42))

    def test_evaluate_reports_every_condition(self):
        urls, y = ["a.com", "b.com", "login-c.com", "verify-d.com"], np.array([0, 0, 1, 1])
        score = lambda us: np.array([0.9 if ("login" in u or "verify" in u) else 0.1 for u in us])
        out = evaluate(score, urls, y, seed=1)
        self.assertEqual(set(out), {"clean"} | {f"{k}_{n}" for k, n in CONDITIONS})
        self.assertEqual(out["clean"]["phish_recall"], 1.0)
        for cond, s in out.items():
            self.assertTrue(0 <= s["phish_recall"] <= 1, cond)


if __name__ == "__main__":
    unittest.main()
