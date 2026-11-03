import pytest

from app.core.retrieval.entities import (
    EntityKind,
    extract_entities,
    normalise_key,
    reference_keys,
)

pytestmark = pytest.mark.unit


def keys(text: str, kind: EntityKind) -> list[str]:
    return [e.key for e in extract_entities(text) if e.kind is kind]


def test_rbi_circular_and_department_numbers() -> None:
    text = (
        "Please refer to circular RBI/2024-25/12 DOR.CRE.REC.No.12/03.10.001/2024-25 dated "
        "April 2, 2024, and to DoR.AML.REC.12/14.01.001/2024-25 and RBI/DOR/2021-22/86."
    )
    assert keys(text, EntityKind.REFERENCE) == [
        "rbi/2024-25/12",
        "dor.cre.rec.no.12/03.10.001/2024-25",
        "dor.aml.rec.12/14.01.001/2024-25",
        "rbi/dor/2021-22/86",
    ]


def test_sebi_circular_numbers_old_and_new() -> None:
    text = (
        "SEBI vide circular SEBI/HO/MRD/MRD-PoD-1/P/CIR/2024/123 dated September 20, 2024, in "
        "supersession of circular CIR/MRD/DP/123/2012, read with SEBI/LAD-NRO/GN/2015-16/013."
    )
    assert keys(text, EntityKind.REFERENCE) == [
        "sebi/ho/mrd/mrd-pod-1/p/cir/2024/123",
        "cir/mrd/dp/123/2012",
        "sebi/lad-nro/gn/2015-16/013",
    ]


def test_reference_written_with_spaces_and_en_dash_gets_the_same_key() -> None:
    assert keys("vide DOR.CRE.REC.No. 12/03.10.001/2024\u201325", EntityKind.REFERENCE) == [
        "dor.cre.rec.no.12/03.10.001/2024-25"
    ]


def test_acts_regulations_and_directions() -> None:
    text = (
        "In terms of Regulation 30 of the SEBI (Listing Obligations and Disclosure Requirements) "
        "Regulations, 2015, and under Section 35A of the Banking Regulation Act, 1949 read with "
        "Section 45L of the Reserve Bank of India Act, 1934, the Master Direction \u2013 Know Your "
        "Customer (KYC) Direction, 2016 and the Prevention of Money-laundering Act, 2002 apply."
    )
    labels = [e.label for e in extract_entities(text) if e.kind is EntityKind.INSTRUMENT]
    assert labels == [
        "SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015",
        "Banking Regulation Act, 1949",
        "Reserve Bank of India Act, 1934",
        "Master Direction - Know Your Customer (KYC) Direction, 2016",
        "Prevention of Money-laundering Act, 2002",
    ]


def test_heading_in_capitals_gets_the_same_instrument_key() -> None:
    upper = "MASTER DIRECTION - KNOW YOUR CUSTOMER (KYC) DIRECTION, 2016"
    mixed = "Master Direction \u2013 Know Your Customer (KYC) Direction, 2016"
    assert keys(upper, EntityKind.INSTRUMENT) == keys(mixed, EntityKind.INSTRUMENT)
    # A heading in capitals is not read as a row of acronyms; the bracketed one still counts.
    assert keys(upper, EntityKind.ACRONYM) == ["kyc"]


def test_domain_acronyms_with_plurals_and_a_stoplist() -> None:
    text = (
        "NBFCs and PPI issuers shall complete KYC before enabling UPI; FPIs are covered under "
        "LODR. See Annex II. THE RBI and SEBI shall review payments over UPI, IMPS, NEFT and "
        "RTGS, including those by NBFC-MFIs."
    )
    assert keys(text, EntityKind.ACRONYM) == [
        "nbfc",
        "ppi",
        "kyc",
        "upi",
        "fpi",
        "lodr",
        "imps",
        "neft",
        "rtgs",
        "nbfc-mfi",
    ]


def test_reference_numbers_are_not_split_into_acronyms() -> None:
    entities = extract_entities("See SEBI/HO/CFD/CFD-PoD-1/P/CIR/2023/123.")
    assert [e.kind for e in entities] == [EntityKind.REFERENCE]


def test_normalise_key_and_document_reference_keys() -> None:
    assert normalise_key("Banking  Regulation Act,\u00a01949") == "banking regulation act 1949"
    assert reference_keys("RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24") == [
        "rbi/2023-24/85",
        "dor.str.rec.57/21.06.001/2023-24",
    ]
    assert reference_keys("Notification No. 7") == ["notificationno.7"]
