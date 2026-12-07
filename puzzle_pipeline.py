"""
Uçtan Uca Mini-Bulmaca Çıkarım ve Çözüm Hattı (puzzle_pipeline.py)
- Mini-bulmaca ekranını (`10x8` ızgaralı) + `ClueBank` içindeki tüm ipucu görsellerini yan yana
  `gemini-4-argon` modeline gönderir.
- Çıkarılan bulmaca şemasını ilgili klasik arama motoruna (`DirectionalBlockSliderProblem`,
  `ScaleBalanceProblem`, `ButtonPermutationProblem` veya `SequenceClue`) yönlendirip optimal hamleleri üretir.
"""

from __future__ import annotations
from PIL import Image
from perception import draw_som_grid
from schemas import AgentAction, MinigameExtraction
from solvers import (
    ButtonPermutationProblem,
    DirectionalBlockSliderProblem,
    ScaleBalanceProblem,
    describe_slider_pieces_tr,
    generic_astar,
    generic_bfs,
    group_consecutive_slider_moves,
)
from vlm_client import GeminiVLMClient
from world_memory import WorldMemory

MINIGAME_EXTRACTION_PROMPT = """You are the formal puzzle-specification extractor for a classical AI solver.
You are given:
1. The current mini-game screenshot with a 10x8 coordinate grid (A1..J8).
2. Previously captured clue screenshots and transcribed clue notes from earlier rooms.

Classify this puzzle into ONE `puzzle_family` and extract its exact parameters:
- `directional_slider`: A 2D grid/track puzzle where colored gems ('omni': can move 4 directions) and elongated bars
  ('horizontal' bars move left/right only; 'vertical' bars move up/down only) slide to place gems into colored target slots.
- `scale_balance`: Weighing scales with fixed metal weights (e.g., 10, 4), numbered empty bowls/pots,
  and colored bottles/jars mapped to pot numbers on a recipe note! Read the recipe carefully for exact color->number pairs.
- `button_permutation`: Rows/rings/ovals of tokens (and any empty recesses `'E'`) rotated or shifted by control buttons.
  Extract ALL slots (including empty recesses `'E'`) in `slot_labels`, `goal_slots` (including `'E'` for slots that must end up empty),
  and `button_cells` (A1..J8). IMPORTANT: When buttons sit inside visible oval/circular tracks with directional rotation arrows
  (e.g., clockwise 3-slot rings), extract the exact `(source_idx, dest_idx)` cycles directly into `known_transitions`!
  Only leave `known_transitions` empty if button wiring is genuinely invisible.
- `clue_sequence`: Tapping buttons, lights, statues, or pillars in a specific order dictated by an earlier visual clue
  (e.g., observed color sequence or numbered I-IV diagram matching corners). Output `sequence_steps`!
- `missing_prerequisite`: A piece/gem/jar/clue is still missing before the puzzle can be solved; explain in `missing_item_hint`.
"""


def extract_minigame_spec(
    raw_image: Image.Image,
    memory: WorldMemory,
    vlm_client: GeminiVLMClient,
) -> MinigameExtraction:
    gridded = draw_som_grid(raw_image)
    images: list[tuple[str, Image.Image]] = [("Current Minigame Screen (10x8 Grid)", gridded)]
    images.extend(memory.clue_bank.as_vlm_images(max_images=10))

    clue_txt = "\n".join(f"- {c}" for c in memory.clue_bank.text_notes) or "None recorded yet."
    prompt = (
        f"Recorded text clues from earlier scenes:\n{clue_txt}\n\n"
        "Extract the exact formal puzzle specification so our classical A*/BFS solver can compute the optimal solution."
    )
    return vlm_client.ask_structured(
        prompt=prompt,
        schema_cls=MinigameExtraction,
        images=images,
        use_reasoning=True,
        system_instruction=MINIGAME_EXTRACTION_PROMPT,
        timeout_sec=None,  # Mini-bulmacalarda zaman aşımı kapalı (çoklu ipucu görseli + derin analiz için)
    )


def solve_extracted_minigame(spec: MinigameExtraction) -> AgentAction:
    """Çıkarılan (veya operatörün düzenlediği) `MinigameExtraction` nesnesini klasik AI ile çözer."""
    if spec.puzzle_family == "missing_prerequisite":
        return AgentAction(
            action_type="back",
            target_cell="BACK",
            instruction_tr=(
                f"Bu bulmaca için eksik önkoşul var ({spec.missing_item_hint or spec.summary_tr}). "
                "Şimdilik BACK ile geri çıkıp eksik parçayı/ipucunu topla."
            ),
            reason_tr=spec.summary_tr,
        )

    if spec.puzzle_family == "clue_sequence" and spec.sequence_steps:
        ordered = sorted(spec.sequence_steps, key=lambda s: s.order)
        seq_tuples = [(s.order, s.cell, s.label) for s in ordered]
        steps_txt = [f"{s.order}. {s.cell} karesine tıkla ({s.label})" for s in ordered]
        return AgentAction(
            action_type="solve_minigame",
            target_cell=ordered[0].cell,
            sequence_cells=seq_tuples,
            instruction_tr="İpucu eşleşmesi bulundu! Görseldeki numaralı sırayla tıkla:\n  " + "\n  ".join(steps_txt),
            reason_tr=spec.summary_tr,
            solver_steps=steps_txt,
            solver_stats={"algorithm": "Clue-Graph Pattern Matcher", "steps": len(steps_txt)},
        )

    if spec.puzzle_family == "scale_balance" and spec.scale is not None:
        prob = ScaleBalanceProblem(spec.scale)
        res_astar = generic_astar(prob, max_expansions=1_000_000)
        res_bfs = generic_bfs(prob, max_expansions=1_000_000)
        if res_astar.solved:
            formatted = [f"{i}. {m}" for i, m in enumerate(res_astar.moves, 1)]
            return AgentAction(
                action_type="solve_minigame",
                instruction_tr=(
                    "Terazi & İksir Bulmacası A* ile optimal çözüldü! Sırayla uygula:\n  "
                    + "\n  ".join(formatted)
                ),
                reason_tr=spec.summary_tr,
                solver_steps=res_astar.moves,
                solver_stats={
                    "algorithm": "A* (Scale Balance)",
                    "moves": len(res_astar.moves),
                    "astar_expanded": res_astar.expanded_nodes,
                    "bfs_expanded": res_bfs.expanded_nodes,
                    "elapsed_ms": round(res_astar.elapsed_ms, 2),
                },
            )

    if spec.puzzle_family == "directional_slider" and spec.slider is not None:
        prob_s = DirectionalBlockSliderProblem(spec.slider)
        res_astar = generic_astar(prob_s, max_expansions=1_000_000)
        if res_astar.solved:
            grouped = group_consecutive_slider_moves(res_astar.moves)
            legend = describe_slider_pieces_tr(spec.slider)
            legend_block = "📌 Taş Rehberi:\n  - " + "\n  - ".join(legend) + "\n\n" if legend else ""
            formatted = [f"{i}. {m}" for i, m in enumerate(grouped, 1)]
            return AgentAction(
                action_type="solve_minigame",
                instruction_tr=(
                    f"{legend_block}Kayan Blok Bulmacası A* ile çözüldü ({len(grouped)} gruplanmış adım / {len(res_astar.moves)} birim kaydırma):\n  "
                    + "\n  ".join(formatted)
                ),
                reason_tr=spec.summary_tr,
                solver_steps=grouped,
                solver_stats={
                    "algorithm": "A* (Manhattan Heuristic)",
                    "unit_moves": len(res_astar.moves),
                    "grouped_steps": len(grouped),
                    "astar_expanded": res_astar.expanded_nodes,
                    "elapsed_ms": round(res_astar.elapsed_ms, 2),
                },
            )
        return AgentAction(
            action_type="solve_minigame",
            instruction_tr=(
                "VLM'in okuduğu ızgarada çözüm yolu çıkmadı (tek bir hücre yanlış okunmuş olabilir). "
                "Lütfen bulmaca ızgarasını kontrol edip tekrar çöz."
            ),
            reason_tr=spec.summary_tr,
        )

    if spec.puzzle_family == "button_permutation" and spec.buttons is not None:
        if spec.buttons.known_transitions:
            prob_b = ButtonPermutationProblem(spec.buttons)
            res_astar = generic_astar(prob_b, max_expansions=1_000_000)
            if res_astar.solved:
                formatted = [f"{i}. {m}" for i, m in enumerate(res_astar.moves, 1)]
                return AgentAction(
                    action_type="solve_minigame",
                    instruction_tr="Buton Permütasyon Bulmacası A* ile çözüldü:\n  " + "\n  ".join(formatted),
                    reason_tr=spec.summary_tr,
                    solver_steps=res_astar.moves,
                    solver_stats={
                        "algorithm": "A* (Permutation Heuristic)",
                        "moves": len(res_astar.moves),
                        "astar_expanded": res_astar.expanded_nodes,
                        "elapsed_ms": round(res_astar.elapsed_ms, 2),
                    },
                )
        # Geçişler bilinmiyorsa online model öğrenme talimatı döndür
        btn_list = [f"{b} ({c})" for b, c in spec.buttons.button_cells.items()]
        first_cell = next(iter(spec.buttons.button_cells.values()), None)
        return AgentAction(
            action_type="solve_minigame",
            target_cell=first_cell,
            instruction_tr=(
                "Butonların kaydırma kuralını öğrenmek için her butona 1'er kez basarak geçişleri gözlemleyin "
                f"(Butonlar: {', '.join(btn_list) or 'ekrandaki oklar'})."
            ),
            reason_tr="Online Geçiş Öğrenme (Model-Based Exploration): Buton permütasyonları gözlemleniyor.",
        )

    return AgentAction(
        action_type="solve_minigame",
        instruction_tr=f"Mini-bulmaca algılandı: {spec.summary_tr}",
        reason_tr=spec.summary_tr,
    )
