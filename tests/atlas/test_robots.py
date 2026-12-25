import pytest

from agentmap.atlas.robots import permits

FILE = "https://example.org/mirror/dumps/geo_tags.sql.gz"


@pytest.mark.parametrize(
    ("text", "open_to_us"),
    [
        ("", True),
        ("User-agent: *\nDisallow:", True),
        ("User-agent: *\nDisallow: /*.gz$", False),
        ("User-agent: *\nDisallow: /*.gz$\nAllow: /mirror/dumps/geo_tags", True),  # the longer rule wins
        ("User-agent: *\nDisallow: /mirror\nAllow: /mirror", True),  # equally long: allowed
        ("User-agent: *\nDisallow: /*.gz$x", True),
        ("User-agent: *\nDisallow: /dumps", True),  # rules begin at the root
        ("User-agent: *\nDisallow: /mirror # no\n", False),
        ("User-agent: place-research\nAllow: /\n\nUser-agent: *\nDisallow: /", False),  # agents fall under *
        ("User-agent: one\nUser-agent: Claude-Code\nDisallow: /", False),
        ("User-agent: one\n\nUser-agent: ClaudeBot\nCrawl-delay: 5\nDisallow: /mirror", False),
        ("User-agent: one\nDisallow: /\nUser-agent: *\nAllow: /", True),
        ("User-agent: *\nAllow: /\n\nUser-agent: *\nDisallow: /mirror", False),  # groups of one name are one
        ("User-agent: *\nDisallow: /mirr%6Fr", False),
        ("Disallow: /", True),  # a rule without a name before it counts for nobody
    ],
)
def test_what_is_open(text, open_to_us):
    assert permits(text, FILE) is open_to_us


def test_a_question_mark_is_part_of_the_address():
    text = "User-agent: *\nDisallow: /*?request="
    assert not permits(text, "https://example.org/wfs?request=GetFeature")
    assert permits(text, "https://example.org/wfs")
