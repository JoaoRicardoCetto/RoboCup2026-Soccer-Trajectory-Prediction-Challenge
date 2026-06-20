from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen


DEFAULT_ROBOCUP_DATA_URL = (
    "https://alab.idsci.nagasaki-u.ac.jp/robocupdata/rc2024-roundrobin/"
)


@dataclass(frozen=True)
class DataArchive:
    name: str
    url: str
    kind: str
    teams: tuple[str, ...]
    last_modified: str | None
    size: str | None

    @property
    def mentions(self) -> str:
        return ", ".join(self.teams)


def fetch_index(base_url: str = DEFAULT_ROBOCUP_DATA_URL, timeout: float = 30.0) -> str:
    request = Request(base_url, headers={"User-Agent": "stp-challenge-catalog/1.0"})
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def parse_archive_kind(name: str) -> str:
    lower_name = name.lower()
    if lower_name.endswith("_csv.zip"):
        return "csv"
    if lower_name.endswith("_rcg.zip"):
        return "rcg"
    return "other"


def parse_archive_teams(name: str) -> tuple[str, ...]:
    stem = re.sub(r"_(csv|rcg)\.zip$", "", name, flags=re.IGNORECASE)
    return tuple(part.lower() for part in stem.split("-") if part)


def clean_cell_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"<[^>]+>", "", value)
    cleaned = unescape(cleaned).replace("\xa0", " ").strip()
    if not cleaned or cleaned == "-":
        return None
    return cleaned


def archive_from_match(match: re.Match[str], base_url: str) -> DataArchive | None:
    href = unescape(match.group("href"))
    label = unescape(match.group("label")).strip()
    name = Path(label).name
    if not name.lower().endswith(".zip"):
        return None

    return DataArchive(
        name=name,
        url=urljoin(base_url, href),
        kind=parse_archive_kind(name),
        teams=parse_archive_teams(name),
        last_modified=clean_cell_text(match.groupdict().get("modified")),
        size=clean_cell_text(match.groupdict().get("size")),
    )


def parse_apache_index(html: str, base_url: str) -> list[DataArchive]:
    archives: list[DataArchive] = []
    table_row_pattern = re.compile(
        r'<tr[^>]*>.*?'
        r'<td\s+class="indexcolname">\s*'
        r'<a\s+href="(?P<href>[^"]+)"[^>]*>(?P<label>[^<]+)</a>\s*</td>'
        r'\s*<td\s+class="indexcollastmod">(?P<modified>.*?)</td>'
        r'\s*<td\s+class="indexcolsize">(?P<size>.*?)</td>',
        re.IGNORECASE | re.DOTALL,
    )
    row_pattern = re.compile(
        r'<a\s+href="(?P<href>[^"]+)"[^>]*>(?P<label>[^<]+)</a>'
        r"\s*(?P<modified>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})?"
        r"\s*(?P<size>[0-9.]+[KMGTP]?)?",
        re.IGNORECASE,
    )

    for match in table_row_pattern.finditer(html):
        archive = archive_from_match(match, base_url)
        if archive:
            archives.append(archive)

    if not archives:
        for match in row_pattern.finditer(html):
            archive = archive_from_match(match, base_url)
            if archive:
                archives.append(archive)

    return sorted(archives, key=lambda archive: archive.name)


def filter_archives(
    archives: list[DataArchive],
    teams: list[str] | None = None,
    kind: str = "all",
    require_all_teams: bool = False,
) -> list[DataArchive]:
    normalized_teams = [team.lower() for team in teams or []]
    filtered: list[DataArchive] = []

    for archive in archives:
        if kind != "all" and archive.kind != kind:
            continue

        if normalized_teams:
            archive_team_set = set(archive.teams)
            if require_all_teams:
                if not all(team in archive_team_set for team in normalized_teams):
                    continue
            elif archive_team_set.isdisjoint(normalized_teams):
                continue

        filtered.append(archive)

    return filtered


def build_catalog_report(
    base_url: str,
    archives: list[DataArchive],
    teams: list[str],
    kind: str,
    require_all_teams: bool,
    limit: int | None,
) -> str:
    shown_archives = archives[:limit] if limit is not None else archives
    team_filter = ", ".join(teams) if teams else "none"
    team_mode = "all selected teams" if require_all_teams else "any selected team"

    lines = [
        "# RoboCup2D Data Catalog",
        "",
        f"- Source URL: `{base_url}`",
        f"- Kind filter: `{kind}`",
        f"- Team filter: `{team_filter}`",
        f"- Team match mode: `{team_mode}`",
        f"- Matching archives: {len(archives)}",
        "",
    ]

    if not shown_archives:
        lines.append("No matching archives were found.")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| Archive | Kind | Teams | Last Modified | Size | URL |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )

    for archive in shown_archives:
        modified = archive.last_modified or ""
        size = archive.size or ""
        lines.append(
            f"| `{archive.name}` | `{archive.kind}` | {archive.mentions} | "
            f"{modified} | {size} | {archive.url} |"
        )

    if limit is not None and len(archives) > limit:
        lines.append("")
        lines.append(f"Showing first {limit} archives only.")

    lines.extend(
        [
            "",
            "## Usage Notes",
            "",
            "- The catalog command does not download archives.",
            "- Prefer CSV archives for template extraction; RCG archives require an extra conversion step.",
            "- Several archives are multi-GB, so select a small candidate set before downloading manually.",
            "",
        ]
    )
    return "\n".join(lines)
