from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSummary:
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str = ""
    library_name: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> ModelSummary:
        return cls(
            id=data.get("id", data.get("modelId", "")),
            author=data.get("author", ""),
            downloads=data.get("downloads", 0),
            likes=data.get("likes", 0),
            pipeline_tag=data.get("pipeline_tag", ""),
            library_name=data.get("library_name", ""),
            tags=data.get("tags", []),
        )


@dataclass(frozen=True)
class ModelDetail:
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str = ""
    library_name: str = ""
    tags: list[str] = field(default_factory=list)
    card_data: dict = field(default_factory=dict)
    siblings: list[dict] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> ModelDetail:
        return cls(
            id=data.get("id", data.get("modelId", "")),
            author=data.get("author", ""),
            downloads=data.get("downloads", 0),
            likes=data.get("likes", 0),
            pipeline_tag=data.get("pipeline_tag", ""),
            library_name=data.get("library_name", ""),
            tags=data.get("tags", []),
            card_data=data.get("cardData", {}),
            siblings=data.get("siblings", []),
        )


@dataclass(frozen=True)
class DatasetSummary:
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> DatasetSummary:
        return cls(
            id=data.get("id", ""),
            author=data.get("author", ""),
            downloads=data.get("downloads", 0),
            likes=data.get("likes", 0),
            tags=data.get("tags", []),
        )


@dataclass(frozen=True)
class SpaceSummary:
    id: str
    author: str = ""
    likes: int = 0
    sdk: str = ""
    subdomain: str = ""
    host: str = ""
    runtime_stage: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> SpaceSummary:
        runtime = data.get("runtime") or {}
        return cls(
            id=data.get("id", ""),
            author=data.get("author", ""),
            likes=data.get("likes", 0),
            sdk=data.get("sdk", ""),
            subdomain=data.get("subdomain", ""),
            host=data.get("host", ""),
            runtime_stage=runtime.get("stage", ""),
            tags=data.get("tags", []),
        )


@dataclass(frozen=True)
class PaperInfo:
    id: str
    title: str = ""
    summary: str = ""
    published_at: str = ""
    upvotes: int = 0
    authors: list[str] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> PaperInfo:
        raw = data.get("paper", data)
        author_list = raw.get("authors", [])
        author_names = [a.get("name", "") for a in author_list if isinstance(a, dict)]
        return cls(
            id=raw.get("id", ""),
            title=raw.get("title", ""),
            summary=raw.get("summary", ""),
            published_at=raw.get("publishedAt", ""),
            upvotes=raw.get("upvotes", 0),
            authors=author_names,
        )


# --- Result types ---


@dataclass(frozen=True)
class HubSearchModelsResult:
    success: bool
    models: list[ModelSummary] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class ModelInfoResult:
    success: bool
    model: ModelDetail | None = None
    error: str = ""


@dataclass(frozen=True)
class HubSearchDatasetsResult:
    success: bool
    datasets: list[DatasetSummary] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class HubSearchSpacesResult:
    success: bool
    spaces: list[SpaceSummary] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class SearchPapersResult:
    success: bool
    papers: list[PaperInfo] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class DocSearchResult:
    success: bool
    results: list[dict] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class SpaceRunResult:
    success: bool
    output: object = None
    error: str = ""
