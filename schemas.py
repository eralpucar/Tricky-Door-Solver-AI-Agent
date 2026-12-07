"""
Ortak Veri Sözleşmeleri (schemas.py)
- Tüm modüller bu şemalarla konuşur; kod içinde hiçbir bölüme özgü sabit eşya/mekan ismi yer almaz.
- Nesne konumları Gemini'nin doğal `box_2d: [ymin, xmin, ymax, xmax]` (0..1000) formatıyla piksel hassasiyetinde alınır.
"""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class DetectedObject(BaseModel):
    id: str = Field(
        description="Nesnenin tutarlı kimliği (aynı nesne için listedeki mevcut kimliği AYNEN kullanın, örn: 'locked_panel', 'wall_frame')."
    )
    label: str = Field(description="Oyuncuya gösterilecek kısa ve net açıklama.")
    box_2d: list[int] = Field(
        default_factory=lambda: [450, 450, 550, 550],
        description="[ymin, xmin, ymax, xmax] 0..1000 ölçeğinde nesnenin TAM tıklanabilir alanı (küçük anahtar, mücevher gözü, mum, sap vb. için tam üstünü çerçeveleyin).",
    )
    cell: str = Field(
        default="E5",
        description="Yaklaşık 10x8 hücre etiketi (A1..J8); box_2d üzerinden otomatik doğrulanır.",
    )
    category: Literal[
        "pickup",
        "obstacle",
        "zoom_zone",
        "clue",
        "minigame_trigger",
        "exit_portal",
    ] = Field(description="Nesnenin etkileşim kategorisi.")
    requirement_hint: Optional[str] = Field(
        default=None,
        description="Kilitli/engelli ise neye ihtiyaç duyduğuna dair görsel ipucu (örn: 'needs multi-key', 'needs cleaning tool', 'needs cutting tool').",
    )
    confidence: float = Field(default=0.88, description="0.0 - 1.0 arası görsel güven skoru.")


class InventoryItem(BaseModel):
    slot: str = Field(description="Envanter slot kodu: 'INV_1' .. 'INV_7'.")
    id: str = Field(description="Eşyanın benzersiz kimliği (birden fazla benzer eşya varsa her birine farklı id verin: key_a, key_b, part_1, part_2 vb.).")
    label: str = Field(description="Eşyanın okunabilir adı.")
    has_plus: bool = Field(
        default=False,
        description="Slotun sağ üst köşesinde '+' ikonu var mı?",
    )
    count_current: int = Field(default=1, description="Sayaçlı eşyalarda mevcut miktar (örn: 2/4 ise 2).")
    count_total: int = Field(default=1, description="Sayaçlı eşyalarda toplam gereken miktar (örn: 2/4 ise 4).")
    icon_sig: list[int] = Field(default_factory=list, description="Envanter slotunun renkli görsel imzası.")


class ScenePercept(BaseModel):
    """VLM'in yüksek çözünürlüklü temiz ekran görüntüsünden çıkardığı yapısal gözlem."""

    location_id: str = Field(
        description="Bu görünümün mekan kimliği. Eğer daha önce gezilen mekanlardan biriyse listedeki mevcut kimliği AYNEN kullanın."
    )
    scene_type: Literal["room", "closeup", "item_inspect", "minigame", "cutscene"] = Field(
        description="Ekranın genel türü."
    )
    scene_summary: str = Field(description="Görünümün tek cümlelik özeti.")
    has_back_button: bool = Field(
        default=False,
        description="Sağ altta yuvarlak geri dönüş oku veya yakın çekim penceresi var mı?",
    )
    back_cell: Optional[str] = Field(default="BACK")
    objects: list[DetectedObject] = Field(default_factory=list, description="Ekrandaki TÜM etkileşimli nesneler.")
    inventory: list[InventoryItem] = Field(default_factory=list, description="Alt tepsideki görünür envanter eşyaları.")
    has_more_inventory_left: bool = Field(default=False)
    has_more_inventory_right: bool = Field(default=False)
    is_important_clue: bool = Field(default=False)
    clue_notes: list[str] = Field(default_factory=list)
    uncertain_cells: list[str] = Field(default_factory=list)


class SceneObservation(ScenePercept):
    image_hash: str
    screenshot_path: Optional[str] = None


# ============================================================================
# KÜRESEL STRIPS PLANLAMA ŞEMALARI
# ============================================================================


class ProposedOperator(BaseModel):
    action_type: Literal["combine", "disassemble", "use_item"] = Field(
        description="use_item: envanterdeki 1 veya daha fazla eşyayı (örn. 4 anahtar veya süpürge) sahnedeki engele uygula | combine: envanter eşyalarını birleştir | disassemble: aletle eşyadan parça ayır."
    )
    item_ids: list[str] = Field(
        default_factory=list,
        description="Kullanılacak envanter eşyalarının id listesi (tek eşya için ['cleaning_rag'], çok kilitli kapı için ['key_a','key_b','key_c'] gibi).",
    )
    target_location_id: Optional[str] = Field(
        default=None,
        description="use_item için hedef nesnenin bulunduğu sahnenin location_id değeri.",
    )
    target_object_id: Optional[str] = Field(
        default=None,
        description="use_item için hedef engelin object id değeri.",
    )
    produced_item_id: Optional[str] = Field(
        default=None,
        description="combine/disassemble (veya eşya üreten use_item) sonucunda envantere eklenecek yeni eşya id'si (varsa).",
    )
    consumes_items: bool = Field(
        default=False,
        description="Anahtar, mücevher, malzeme gibi tek kullanımlıksa True; süpürge, bıçak, balta gibi kalıcı aletse False.",
    )
    cost: float = Field(
        default=1.2,
        description="1.0-1.6: Kesin fiziksel eşleşme (temizlik aracı->kir/ağ, tüm anahtarlar->çoklu kilit, kesici alet->bağ/ip). 2.0+: Zayıf tahmin.",
    )
    explanation_tr: str = Field(description="Bu hamlenin Türkçe kısa açıklaması.")


class OperatorProposalBatch(BaseModel):
    operators: list[ProposedOperator] = Field(default_factory=list)


# ============================================================================
# MİNİ-BULMACA YAPISAL ÇIKARIM ŞEMALARI
# ============================================================================


class SliderPieceSpec(BaseModel):
    piece_id: str
    cells: list[tuple[int, int]]
    move_axis: Literal["omni", "horizontal", "vertical"]
    goal_cells: list[tuple[int, int]] = Field(default_factory=list)


class DirectionalSliderSpec(BaseModel):
    rows: int
    cols: int
    walls: list[tuple[int, int]] = Field(default_factory=list)
    pieces: list[SliderPieceSpec] = Field(default_factory=list)
    slide_mode: Literal["step", "glide"] = Field(default="step")


class ScalePotTarget(BaseModel):
    pot_name: str
    weight_value: int
    ingredient_label: str


class ScaleBalanceSpec(BaseModel):
    fixed_weights: dict[str, int] = Field(default_factory=dict)
    pots: list[ScalePotTarget] = Field(default_factory=list)


class ButtonPermutationSpec(BaseModel):
    slot_labels: list[str]
    goal_slots: dict[str, str]
    button_cells: dict[str, str] = Field(default_factory=dict)
    known_transitions: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)


class SequenceStepSpec(BaseModel):
    order: int
    cell: str
    label: str
    point_2d: Optional[list[int]] = Field(
        default=None,
        description="İsteğe bağlı [y, x] (0..1000) tam tıklama noktası.",
    )


class MinigameExtraction(BaseModel):
    puzzle_family: Literal[
        "directional_slider",
        "scale_balance",
        "button_permutation",
        "clue_sequence",
        "missing_prerequisite",
    ]
    summary_tr: str
    missing_item_hint: Optional[str] = None
    slider: Optional[DirectionalSliderSpec] = None
    scale: Optional[ScaleBalanceSpec] = None
    buttons: Optional[ButtonPermutationSpec] = None
    sequence_steps: list[SequenceStepSpec] = Field(default_factory=list)


# ============================================================================
# AJAN ÇIKTISI (OPERATÖRE GÖSTERİLEN KARAR)
# ============================================================================


class AgentAction(BaseModel):
    action_type: Literal[
        "click",
        "use_item",
        "combine",
        "inspect_item",
        "scroll_inventory",
        "back",
        "solve_minigame",
        "zoom_scan",
        "done",
    ]
    instruction_tr: str
    item_slot: Optional[str] = None
    secondary_slots: list[str] = Field(default_factory=list)
    target_cell: Optional[str] = None
    target_box_2d: Optional[list[int]] = Field(
        default=None,
        description="Hedefin [ymin, xmin, ymax, xmax] (0..1000) tam kutusu; yeşil nişangah tam merkezine çizilir.",
    )
    sequence_cells: list[tuple[int, str, str]] = Field(default_factory=list)
    reason_tr: str
    active_plan: list[str] = Field(default_factory=list)
    solver_steps: list[str] = Field(default_factory=list)
    solver_stats: Optional[dict[str, float | int | str]] = None
