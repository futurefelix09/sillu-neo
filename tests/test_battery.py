"""Checks the sums behind the battery estimate."""
import unittest

from battery_life import CASES, VOLTS, air_time, one_reading, sleep_mw, years


class BatteryTests(unittest.TestCase):
    def test_air_time_matches_published_lorawan_figures(self):
        # 23 bytes: 61.7 ms, 370.7 ms and 1482.8 ms in the usual LoRaWAN calculators.
        for spread, ms in ((7, 61.7), (10, 370.7), (12, 1482.8)):
            self.assertAlmostEqual(air_time(spread) * 1000, ms, delta=0.1)

    def test_life_by_hand(self):
        # 1 Ah at 3.6 V is 12,960 J. At 1 mW that is 12,960,000 seconds, or 150 days.
        case = {"usable": 1.0, "fade": 0.0}
        self.assertAlmostEqual(years(0, 1, 0, case, 1.0) * 365, 150)
        # The same energy as 24 readings of 3.6 J (86.4 J a day)
        self.assertAlmostEqual(years(3600, 0, 24, case, 1.0) * 365, 150)
        # A battery that only fades by 5% a year is empty after 20 years
        self.assertAlmostEqual(years(0, 0, 0, {"usable": 1.0, "fade": 0.05}), 20)

    def test_sleep_and_order(self):
        self.assertAlmostEqual(sleep_mw({"sleep_ua": 1000}), VOLTS)
        lives = [years(sum(one_reading(c).values()), sleep_mw(c), 24, c) for c in CASES.values()]
        self.assertEqual(lives, sorted(lives, reverse=True))


if __name__ == "__main__":
    unittest.main()
