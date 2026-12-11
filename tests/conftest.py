from __future__ import annotations

from datetime import date

import pytest

from receipt_match.generator import GoldReceipt

RECEIPT_OCR = """TAN WOON YANN
BOOK TA .K(TAMAN DAYA) SDN BHD
789417-W
NO.53 55,57 & 59, JALAN SAGU 18,
TAMAN DAYA,
81100 JOHOR BAHRU,
DATE: 25/12/2018 8:13:39 PM
CASHIER: MANIS
1 PC * 9.000 0.00 9.00
TOTAL: 9.00
ROUNDING ADJUSTMENT: 0.00
ROUNDED TOTAL (RM): 9.00
CASH 10.00
CHANGE 1.00
"""


@pytest.fixture
def receipts() -> list[GoldReceipt]:
    names = [
        "BOOK TA .K (TAMAN DAYA) SDN BHD",
        "MR D.I.Y. (JOHOR) SDN BHD",
        "AEON CO. (M) BHD",
        "SYARIKAT PERNIAGAAN GIN KEE",
        "RESTORAN WAN SHENG",
        "99 SPEED MART S/B",
        "GARDENIA BAKERIES (KL) SDN BHD",
        "UNIHAKKA INTERNATIONAL SDN BHD",
    ]
    out = []
    for i in range(40):
        out.append(
            GoldReceipt(
                f"r{i:03d}", names[i % len(names)], date(2018, 1 + i % 12, 1 + i % 27), 5.0 + i * 3.17
            )
        )
    return out
