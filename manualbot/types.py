from dataclasses import dataclass, field

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Block:
    id: str
    page: int
    source: str
    box: Box
    source_boxes: tuple[Box, ...]
    size: float
    color: int
    style: str
    critical: bool
    preserve: tuple[str, ...]
    mode: str = 'inline'  # inline | appendix | keep
    keep_reason: str = ''
    anchor: Box | None = None
    centered: bool = False
    native_glyph: tuple[str, str, str] | None = None  # embedded font, character, CID


@dataclass
class PagePlan:
    page: int
    blocks: list[Block]
    graphics: list[Box]
    links: list[Box]
    footer: Box | None = None
    footer_existing: bool = False
    has_text: bool = True
    ambiguous: bool = False
    # Cheap preflight routing. These describe the page; they do not alter layout.
    layout_strategy: str = 'exact_overlay'
    complexity: float = 0.0
    region_count: int = 0
    selected: bool = True
    source_spans: tuple[Box, ...] | None = None
    preserved_spans: dict[str, list[Box]] = field(default_factory=dict)
    merged_tables: tuple[Box, ...] = ()


@dataclass(frozen=True)
class Issue:
    page: int
    block: str
    reason: str
    level: str = 'warning'


@dataclass
class Report:
    pages: int = 0
    inline: int = 0
    appendix: int = 0
    footer_pages: int = 0
    issues: list[Issue] = field(default_factory=list)
    overflow: dict[str, str] = field(default_factory=dict)
    selected_source_chars: int = 0
    placed_source_chars: int = 0
    supplement_pages: int = 0
    supplement_source_chars: int = 0
    supplement_locations: dict[str, int] = field(default_factory=dict)
    missing_blocks: int = 0
    layout_requests: list[dict] = field(default_factory=list)
    local_layout_blocks: int = 0
    model_layout_blocks: int = 0
    region_requests: list[dict] = field(default_factory=list)
    model_layout_regions: int = 0
