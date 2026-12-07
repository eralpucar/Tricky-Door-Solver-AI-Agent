"""
Sunum İçin Algoritma Karşılaştırma Deneyleri (benchmarks.py)
Aynı mini-bulmaca durum uzayları üzerinde:
  - Uninformed Search: BFS, Depth-Limited DFS
  - Informed Search: A* (Admissible Heuristic)
  - Markov Decision Process: Value Iteration
  - Reinforcement Learning: Tabular Q-Learning
algoritmalarını çalıştırıp çözüm uzunluğu, genişletilen düğüm/durum sayısı ve süre (ms) tablosu üretir.
"""

from __future__ import annotations
from schemas import ButtonPermutationSpec, ScaleBalanceSpec, ScalePotTarget
from solvers import (
    ButtonPermutationProblem,
    DirectionalBlockSliderProblem,
    ScaleBalanceProblem,
    ascii_to_slider_spec,
    generic_astar,
    generic_bfs,
    generic_dfs,
    solve_with_q_learning,
    solve_with_value_iteration,
)


def build_benchmark_problems() -> dict[str, object]:
    # 1) 5 Kaplı Gerçek Terazi & İksir Dengesi
    scale_spec = ScaleBalanceSpec(
        fixed_weights={"Weight_8": 8, "Weight_3": 3},
        pots=[
            ScalePotTarget(pot_name="Pot_2", weight_value=2, ingredient_label="Dark Green"),
            ScalePotTarget(pot_name="Pot_4", weight_value=4, ingredient_label="Light Green"),
            ScalePotTarget(pot_name="Pot_5", weight_value=5, ingredient_label="Orange"),
            ScalePotTarget(pot_name="Pot_6", weight_value=6, ingredient_label="Blue"),
            ScalePotTarget(pot_name="Pot_7", weight_value=7, ingredient_label="Pink"),
        ],
    )

    # 2) 2B Yön Kısıtlı Mücevher ve Blok Kaydırma Tahtası
    slider_ascii = """
    #   #   #   #   #   #
    .   R  V1   .  V2   .
    .  H1  V1   .  V2   .
    .   .   .  H2  H2   G
    #   #   #   #   #   #
    MODE: step
    GOAL G: [(2, 0)]
    GOAL R: [(2, 5)]
    """
    slider_spec = ascii_to_slider_spec(slider_ascii)

    # 3) 8 Yuvalı 2 Sıralı Buton Permütasyon Bulmacası
    btn_spec = ButtonPermutationSpec(
        slot_labels=["P", "B", "P", "B", "B", "P", "P", "B"],
        goal_slots={
            "0": "B", "1": "B", "2": "B", "3": "B",
            "4": "P", "5": "P", "6": "P", "7": "P",
        },
        button_cells={"L_Ring": "C5", "M_Ring": "E5", "R_Ring": "G5"},
        known_transitions={
            "L_Ring": [(0, 1), (1, 5), (5, 4), (4, 0)],
            "M_Ring": [(1, 2), (2, 6), (6, 5), (5, 1)],
            "R_Ring": [(2, 3), (3, 7), (7, 6), (6, 2)],
        },
    )

    return {
        "Scale Balance (5 Pots)": ScaleBalanceProblem(scale_spec),
        "Directional Gem Slider (2D)": DirectionalBlockSliderProblem(slider_spec),
        "Bug Marble Permutation (8 Slots)": ButtonPermutationProblem(btn_spec),
    }


def run_all_benchmarks() -> list[dict[str, object]]:
    problems = build_benchmark_problems()
    rows: list[dict[str, object]] = []

    for pname, prob in problems.items():
        runners = [
            generic_bfs(prob),  # type: ignore[arg-type]
            generic_dfs(prob, max_depth=22),  # type: ignore[arg-type]
            generic_astar(prob),  # type: ignore[arg-type]
            solve_with_value_iteration(prob, max_states=5000),  # type: ignore[arg-type]
            solve_with_q_learning(prob, episodes=900),  # type: ignore[arg-type]
        ]
        for stats in runners:
            rows.append(
                {
                    "Puzzle": pname,
                    "Algorithm": stats.algorithm,
                    "Solved": stats.solved,
                    "Plan Length": len(stats.moves),
                    "Expanded / Updates": stats.expanded_nodes,
                    "Time (ms)": round(stats.elapsed_ms, 2),
                }
            )
    return rows


if __name__ == "__main__":
    results = run_all_benchmarks()
    header = f"{'Puzzle':<34} | {'Algorithm':<30} | {'Solved':<6} | {'Len':<4} | {'Expanded':<9} | {'ms':<7}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{str(r['Puzzle']):<34} | {str(r['Algorithm']):<30} | "
            f"{str(r['Solved']):<6} | {int(r['Plan Length']):<4} | "
            f"{int(r['Expanded / Updates']):<9} | {float(r['Time (ms)']):<7.2f}"
        )
