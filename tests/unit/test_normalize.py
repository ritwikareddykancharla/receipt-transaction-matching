from __future__ import annotations

from datetime import date

from receipt_match.normalize import field_equal, norm_company, parse_amount, parse_date


def test_dates_day_first_and_iso():
    assert parse_date("25/12/2018") == date(2018, 12, 25)
    assert parse_date("12-01-19 21:13") == date(2019, 1, 12)
    assert parse_date("2018-03-04") == date(2018, 3, 4)
    assert parse_date("20180304") == date(2018, 3, 4)
    assert parse_date("25032018") == date(2018, 3, 25)
    assert parse_date("15 JAN 2019") == date(2019, 1, 15)
    assert parse_date("DATE: 02/03/2018 10:00") == date(2018, 3, 2)


def test_dates_reject_codes_and_phone_numbers():
    assert parse_date("HC03-7 - 15") is None
    assert parse_date("TEL 07-3523888") is None
    assert parse_date("no date here") is None


def test_amounts():
    assert parse_amount("RM 33.90") == 33.9
    assert parse_amount("1,234.50") == 1234.5
    assert parse_amount(12) == 12.0
    assert parse_amount("abc") is None


def test_company_normalisation_drops_legal_suffix():
    assert norm_company("MR D.I.Y. (JOHOR) SDN BHD") == "MR D I Y"
    assert norm_company("AEON CO. (M) BHD") == norm_company("AEON CO. (M) SDN BHD")


def test_field_equal():
    assert field_equal("total", "9.00", "9")
    assert not field_equal("total", "9.00", "9.01")
    assert field_equal("date", "25/12/2018", "2018-12-25")
    assert field_equal("merchant", "BOOK TA .K (TAMAN DAYA) SDN BHD", "Book Ta.K (Taman Daya) Sdn Bhd")
    assert not field_equal("merchant", "BOOK TA .K (TAMAN DAYA) SDN BHD", "BOOK TA K")
