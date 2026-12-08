"""Build stats.svg, the GitHub stats card shown on the profile README.

Reads one user's all-time contribution counts from the GitHub GraphQL API and
writes them as a self-contained SVG. Standard library only, so the workflow
needs no install step.

Environment:
    GITHUB_TOKEN  token used for the API calls (required).
    GH_USER       login whose stats are drawn (required).
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

API_URL: str = "https://api.github.com/graphql"
OUTPUT_PATH: Path = Path(__file__).resolve().parent.parent / "stats.svg"
REQUEST_TIMEOUT_SECONDS: int = 30
# GitHub returns at most 100 repositories per year from the "by repository" fields.
MAX_REPOSITORIES_PER_YEAR: int = 100

CARD_WIDTH: int = 495
CARD_HEIGHT: int = 230
ROW_HEIGHT: int = 27
FIRST_ROW_Y: int = 75
RING_RADIUS: int = 44

# Rank inputs: (median value, weight). A user at the median of every input
# lands at the 50th percentile. Same shape as the github-readme-stats rank.
RANK_COMMITS: tuple[float, float] = (1000.0, 2.0)
RANK_PULL_REQUESTS: tuple[float, float] = (50.0, 3.0)
RANK_ISSUES: tuple[float, float] = (25.0, 1.0)
RANK_REVIEWS: tuple[float, float] = (2.0, 1.0)
RANK_STARS: tuple[float, float] = (50.0, 4.0)
RANK_FOLLOWERS: tuple[float, float] = (10.0, 1.0)
# (upper bound of "top N percent", grade), best first.
RANK_LEVELS: tuple[tuple[float, str], ...] = (
    (1.0, "S"),
    (12.5, "A+"),
    (25.0, "A"),
    (37.5, "A-"),
    (50.0, "B+"),
    (62.5, "B"),
    (75.0, "B-"),
    (87.5, "C+"),
    (100.0, "C"),
)

PROFILE_QUERY: str = """
query($login: String!) {
  user(login: $login) {
    name
    login
    followers { totalCount }
    pullRequests { totalCount }
    issues { totalCount }
    contributionsCollection { contributionYears }
  }
}
"""

YEAR_QUERY: str = """
query($login: String!, $from: DateTime!, $to: DateTime!, $max: Int!) {
  user(login: $login) {
    contributionsCollection(from: $from, to: $to) {
      totalCommitContributions
      restrictedContributionsCount
      totalPullRequestReviewContributions
      commitContributionsByRepository(maxRepositories: $max) {
        repository { nameWithOwner stargazerCount isPrivate }
      }
      pullRequestContributionsByRepository(maxRepositories: $max) {
        repository { nameWithOwner stargazerCount isPrivate }
      }
    }
  }
}
"""


class StatsError(RuntimeError):
    """The stats could not be fetched, so no card should be written."""


@dataclass(frozen=True)
class Stats:
    """All-time counts for one user, as drawn on the card."""

    display_name: str
    stars: int
    commits: int
    pull_requests: int
    reviews: int
    issues: int
    contributed_to: int
    followers: int


def graphql(query: str, variables: dict[str, Any], token: str) -> dict[str, Any]:
    """Send one GraphQL query to GitHub and return its `data`, or raise StatsError."""
    body: bytes = json.dumps({"query": query, "variables": variables}).encode()
    request: urllib.request.Request = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Authorization": f"Bearer {token}", "User-Agent": "stats-card"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload: dict[str, Any] = json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise StatsError(f"GitHub API request failed: {error}") from error
    if payload.get("errors"):
        raise StatsError(f"GitHub API returned errors: {payload['errors']}")
    data: dict[str, Any] | None = payload.get("data")
    if not data or not data.get("user"):
        raise StatsError("GitHub API returned no user")
    return data


def fetch_stats(login: str, token: str) -> Stats:
    """Collect one user's all-time counts.

    Stage 1: read the profile totals and the list of years with activity.
    Stage 2: for each year, add up commits and reviews, and remember every
    repository that received a commit or a pull request. GitHub only reports
    these per time window of at most one year, hence the loop.
    Stage 3: sum the stars of the remembered repositories.

    Commits include `restrictedContributionsCount`: contributions to private
    repositories, which GitHub reports as one number without saying whether
    each was a commit, a pull request or an issue. It is non-zero only when
    the token belongs to the user or the user shows private contributions on
    their profile.
    """
    # Stage 1: profile totals and active years.
    user: dict[str, Any] = graphql(PROFILE_QUERY, {"login": login}, token)["user"]
    years: list[int] = user["contributionsCollection"]["contributionYears"]

    # Stage 2: per-year counts and repositories.
    commits: int = 0
    reviews: int = 0
    stars_by_repository: dict[str, int] = {}
    for year in years:
        variables: dict[str, Any] = {
            "login": login,
            "from": f"{year}-01-01T00:00:00Z",
            "to": f"{year}-12-31T23:59:59Z",
            "max": MAX_REPOSITORIES_PER_YEAR,
        }
        collection: dict[str, Any] = graphql(YEAR_QUERY, variables, token)["user"][
            "contributionsCollection"
        ]
        commits += collection["totalCommitContributions"]
        commits += collection["restrictedContributionsCount"]
        reviews += collection["totalPullRequestReviewContributions"]
        for field in ("commitContributionsByRepository", "pullRequestContributionsByRepository"):
            for entry in collection[field]:
                repository: dict[str, Any] = entry["repository"]
                stars_by_repository[repository["nameWithOwner"]] = repository["stargazerCount"]

    # Stage 3: stars across every repository contributed to.
    return Stats(
        display_name=user["name"] or user["login"],
        stars=sum(stars_by_repository.values()),
        commits=commits,
        pull_requests=user["pullRequests"]["totalCount"],
        reviews=reviews,
        issues=user["issues"]["totalCount"],
        contributed_to=len(stars_by_repository),
        followers=user["followers"]["totalCount"],
    )


def exponential_cdf(x: float) -> float:
    """Map a count to 0..1 where 1.0 input (the median) gives 0.5."""
    return 1 - 2 ** -x


def log_normal_cdf(x: float) -> float:
    """Like exponential_cdf but with a long tail, for counts that vary by orders of magnitude."""
    return x / (1 + x)


def rank(stats: Stats) -> tuple[str, float]:
    """Turn the counts into a grade and the "top N percent" it stands for.

    Each count is divided by its median and squashed to 0..1, then the six
    values are averaged by weight. Example: commits 2000 (median 1000) gives
    exponential_cdf(2.0) = 0.75; a user at every median scores 0.5 overall,
    which is top 50 percent, grade B+.

    The stars input is the card's own number, stars of repositories
    contributed to, so the grade is more generous than one computed from
    owned repositories only.
    """
    scored: list[tuple[float, float]] = [
        (exponential_cdf(stats.commits / RANK_COMMITS[0]), RANK_COMMITS[1]),
        (exponential_cdf(stats.pull_requests / RANK_PULL_REQUESTS[0]), RANK_PULL_REQUESTS[1]),
        (exponential_cdf(stats.issues / RANK_ISSUES[0]), RANK_ISSUES[1]),
        (exponential_cdf(stats.reviews / RANK_REVIEWS[0]), RANK_REVIEWS[1]),
        (log_normal_cdf(stats.stars / RANK_STARS[0]), RANK_STARS[1]),
        (log_normal_cdf(stats.followers / RANK_FOLLOWERS[0]), RANK_FOLLOWERS[1]),
    ]
    total_weight: float = sum(weight for _, weight in scored)
    top_percent: float = (1 - sum(value * weight for value, weight in scored) / total_weight) * 100
    grade: str = next(level for bound, level in RANK_LEVELS if top_percent <= bound)
    return grade, top_percent


def compact(value: int) -> str:
    """Format a count the short way: 950 -> "950", 2543 -> "2.5k", 10480 -> "10.5k"."""
    if value < 1000:
        return str(value)
    return f"{value / 1000:.1f}".rstrip("0").rstrip(".") + "k"


def render(stats: Stats) -> str:
    """Draw the card: a title, six label/value rows, and a ring showing the grade."""
    grade, top_percent = rank(stats)
    rows: list[tuple[str, int]] = [
        ("Total stars (contributed repos)", stats.stars),
        ("Commits", stats.commits),
        ("Pull requests", stats.pull_requests),
        ("PR reviews", stats.reviews),
        ("Issues", stats.issues),
        ("Contributed to", stats.contributed_to),
    ]
    row_svg: str = "\n".join(
        f'  <text x="25" y="{FIRST_ROW_Y + index * ROW_HEIGHT}" class="label">{escape(label)}</text>\n'
        f'  <text x="262" y="{FIRST_ROW_Y + index * ROW_HEIGHT}" class="value">{compact(value)}</text>'
        for index, (label, value) in enumerate(rows)
    )
    circumference: float = 2 * math.pi * RING_RADIUS
    filled: float = circumference * (100 - top_percent) / 100
    title: str = escape(f"{stats.display_name}'s GitHub Stats")
    ring_x: int = CARD_WIDTH - 85
    ring_y: int = FIRST_ROW_Y + int(2.5 * ROW_HEIGHT) - 5
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{CARD_WIDTH}" height="{CARD_HEIGHT}" viewBox="0 0 {CARD_WIDTH} {CARD_HEIGHT}" role="img" aria-label="{title}">
  <title>{title}</title>
  <style>
    text {{ font-family: -apple-system, "Segoe UI", Ubuntu, Helvetica, Arial, sans-serif; }}
    .title {{ font-size: 18px; font-weight: 600; fill: #58a6ff; }}
    .label {{ font-size: 14px; fill: #8b949e; }}
    .value {{ font-size: 14px; font-weight: 700; fill: #f0f6fc; }}
    .grade {{ font-size: 26px; font-weight: 800; fill: #f0f6fc; }}
  </style>
  <rect x="0.5" y="0.5" width="{CARD_WIDTH - 1}" height="{CARD_HEIGHT - 1}" rx="6" fill="#0d1117" stroke="#30363d"/>
  <text x="25" y="38" class="title">{title}</text>
{row_svg}
  <circle cx="{ring_x}" cy="{ring_y}" r="{RING_RADIUS}" fill="none" stroke="#30363d" stroke-width="7"/>
  <circle cx="{ring_x}" cy="{ring_y}" r="{RING_RADIUS}" fill="none" stroke="#58a6ff" stroke-width="7" stroke-linecap="round" stroke-dasharray="{filled:.1f} {circumference:.1f}" transform="rotate(-90 {ring_x} {ring_y})"/>
  <text x="{ring_x}" y="{ring_y + 9}" class="grade" text-anchor="middle">{grade}</text>
</svg>
"""


def main() -> int:
    """Fetch the stats and write the card; exit non-zero without touching the file on failure."""
    token: str | None = os.environ.get("GITHUB_TOKEN")
    login: str | None = os.environ.get("GH_USER")
    if not token or not login:
        print("GITHUB_TOKEN and GH_USER must be set", file=sys.stderr)
        return 1
    try:
        stats: Stats = fetch_stats(login, token)
    except StatsError as error:
        print(error, file=sys.stderr)
        return 1
    OUTPUT_PATH.write_text(render(stats), encoding="utf-8")
    print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
