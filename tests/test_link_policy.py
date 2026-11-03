import pytest

from app.schemas.corpus import link_allowed
from app.schemas.research import Citation

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566", False),
        ("https://rbidocs.rbi.org.in/rdocs/x.pdf", False),
        ("https://rbi.org.in/", False),
        ("https://www.sebi.gov.in/legal/circulars/x.html", True),
        ("https://notrbi.org.in.example.com/", True),
    ],
)
def test_rbi_urls_are_never_links(url: str, allowed: bool) -> None:
    assert link_allowed(url) is allowed


def test_citation_json_carries_the_flag_and_reads_back() -> None:
    citation = Citation(
        chunk_id="rbi-md-kyc-2016#0001",
        doc_id="rbi-md-kyc-2016",
        title="KYC",
        url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
    )
    data = citation.model_dump(mode="json")
    assert data["link_allowed"] is False
    assert Citation.model_validate(data) == citation
