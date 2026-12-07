"""
Klasik Arama (A*, BFS, DFS), MDP Value Iteration & Q-Learning Mini-Bulmaca Çözücüleri (solvers.py)
Kod içinde hiçbir bulmacanın çözümü ezberlenmemiştir; tamamı durum uzayı aramasıyla çözülür:
1. DirectionalBlockSliderProblem: 2B ızgarada her yöne giden mücevherler ('omni') + yalnız yatay ('horizontal')
   ve yalnız dikey ('vertical') kayan çok hücreli bloklar (A* + Admissible Manhattan Sezgiseli).
2. ScaleBalanceProblem: Gerçek terazi fiziği! Boş kapların ağırlığı 0'dır; bir kap yalnız karşı kefeyle arasındaki
   fark kabın hacmine eşitlendiğinde doldurulabilir ve dolduktan sonra kendi hacmi kadar ağırlık olarak kullanılabilir!
3. ButtonPermutationProblem + Online Transition Learner: Butonların hangi yuvaları kaydırdığını 1'er gözlemle
   öğrenir (`infer_permutation_from_observation`) ve A*/BFS ile hedef dizilime ulaştırır.
4. MDP Value Iteration & Tabular Q-Learning: BLG521E ders müfredatındaki RL ve MDP konularıyla aynı bulmaca
   durum uzayını çözüp klasik aramayla karşılaştırmak için genel çözücüler.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import heapq
import random
import time
from typing import Generic, Hashable, Optional, TypeVar
from schemas import ButtonPermutationSpec, DirectionalSliderSpec, ScaleBalanceSpec, SliderPieceSpec

S = TypeVar("S", bound=Hashable)


@dataclass
class SearchStats:
    algorithm: str
    solved: bool
    moves: list[str]
    expanded_nodes: int
    max_frontier: int
    elapsed_ms: float


class SearchProblem(ABC, Generic[S]):
    @abstractmethod
    def initial_state(self) -> S: ...

    @abstractmethod
    def is_goal(self, state: S) -> bool: ...

    @abstractmethod
    def get_neighbors(self, state: S) -> list[tuple[str, S]]: ...

    def heuristic(self, state: S) -> float:
        return 0.0


# ============================================================================
# 1. GENEL ARAMA MOTORLARI (A*, BFS, DFS)
# ============================================================================


def generic_astar(problem: SearchProblem[S], max_expansions: int = 200_000) -> SearchStats:
    t0 = time.perf_counter()
    start = problem.initial_state()
    counter = 0
    pq: list[tuple[float, int, int, S, list[str]]] = [(problem.heuristic(start), 0, counter, start, [])]
    best_g: dict[S, int] = {start: 0}
    expanded = 0
    max_q = 1

    while pq and expanded < max_expansions:
        max_q = max(max_q, len(pq))
        _, g, _, state, path = heapq.heappop(pq)
        if problem.is_goal(state):
            return SearchStats("A*", True, path, expanded, max_q, (time.perf_counter() - t0) * 1000.0)
        if g > best_g.get(state, 10**9):
            continue
        expanded += 1

        for action_desc, nxt in problem.get_neighbors(state):
            ng = g + 1
            if ng < best_g.get(nxt, 10**9):
                best_g[nxt] = ng
                counter += 1
                f = ng + problem.heuristic(nxt)
                heapq.heappush(pq, (f, ng, counter, nxt, path + [action_desc]))

    return SearchStats("A*", False, [], expanded, max_q, (time.perf_counter() - t0) * 1000.0)


def generic_bfs(problem: SearchProblem[S], max_expansions: int = 200_000) -> SearchStats:
    t0 = time.perf_counter()
    start = problem.initial_state()
    if problem.is_goal(start):
        return SearchStats("BFS", True, [], 0, 1, (time.perf_counter() - t0) * 1000.0)

    q: deque[tuple[S, list[str]]] = deque([(start, [])])
    visited: set[S] = {start}
    expanded = 0
    max_q = 1

    while q and expanded < max_expansions:
        max_q = max(max_q, len(q))
        state, path = q.popleft()
        expanded += 1
        for action_desc, nxt in problem.get_neighbors(state):
            if nxt in visited:
                continue
            if problem.is_goal(nxt):
                return SearchStats(
                    "BFS", True, path + [action_desc], expanded, max_q, (time.perf_counter() - t0) * 1000.0
                )
            visited.add(nxt)
            q.append((nxt, path + [action_desc]))

    return SearchStats("BFS", False, [], expanded, max_q, (time.perf_counter() - t0) * 1000.0)


def generic_dfs(problem: SearchProblem[S], max_depth: int = 30, max_expansions: int = 150_000) -> SearchStats:
    t0 = time.perf_counter()
    start = problem.initial_state()
    stack: list[tuple[S, list[str]]] = [(start, [])]
    best_depth: dict[S, int] = {start: 0}
    expanded = 0
    max_q = 1

    while stack and expanded < max_expansions:
        max_q = max(max_q, len(stack))
        state, path = stack.pop()
        if problem.is_goal(state):
            return SearchStats("DFS", True, path, expanded, max_q, (time.perf_counter() - t0) * 1000.0)
        if len(path) >= max_depth:
            continue
        expanded += 1
        for action_desc, nxt in reversed(problem.get_neighbors(state)):
            nd = len(path) + 1
            if nd < best_depth.get(nxt, 10**9):
                best_depth[nxt] = nd
                stack.append((nxt, path + [action_desc]))

    return SearchStats("DFS", False, [], expanded, max_q, (time.perf_counter() - t0) * 1000.0)


# ============================================================================
# 2. ÇÖZÜCÜ A: 2B YÖN KISITLI BLOK & MÜCEVHER KAYDIRMA (DirectionalBlockSlider)
# ============================================================================


@dataclass(frozen=True)
class _PieceDef:
    piece_id: str
    offsets: tuple[tuple[int, int], ...]
    move_axis: str  # "omni" | "horizontal" | "vertical"
    goal_anchors: tuple[tuple[int, int], ...]


class DirectionalBlockSliderProblem(SearchProblem[tuple[tuple[int, int], ...]]):
    """
    2B ızgarada:
    - 'omni' taşlar (örn. Kırmızı/Yeşil mücevherler) 4 yöne hareket edebilir.
    - 'horizontal' bloklar yalnız sağa/sola, 'vertical' bloklar yalnız yukarı/aşağı kayar.
    - `slide_mode='step'` her adımda 1 hücre, `'glide'` ise engele çarpana kadar kaydırır.
    """

    DIRS_TR = {
        (-1, 0): "Yukarı ↑",
        (1, 0): "Aşağı ↓",
        (0, -1): "Sola ←",
        (0, 1): "Sağa →",
    }

    def __init__(self, spec: DirectionalSliderSpec):
        self.rows = spec.rows
        self.cols = spec.cols
        self.walls = {tuple(w) for w in spec.walls}
        self.slide_mode = spec.slide_mode

        piece_defs: list[_PieceDef] = []
        init_anchors: list[tuple[int, int]] = []
        for p in spec.pieces:
            sorted_cells = sorted(tuple(c) for c in p.cells)
            r0, c0 = sorted_cells[0]
            offsets = tuple((r - r0, c - c0) for r, c in sorted_cells)
            goal_anchors: list[tuple[int, int]] = []
            if p.goal_cells:
                g_sorted = sorted(tuple(c) for c in p.goal_cells)
                if len(g_sorted) == len(offsets):
                    goal_anchors.append(g_sorted[0])
                else:
                    # Tek hücreli mücevher için birden fazla alternatif hedef yuva verilmişse
                    goal_anchors.extend(g_sorted)
            piece_defs.append(_PieceDef(p.piece_id, offsets, p.move_axis, tuple(goal_anchors)))
            init_anchors.append((r0, c0))

        self.pieces = tuple(piece_defs)
        self._start = tuple(init_anchors)

    def initial_state(self) -> tuple[tuple[int, int], ...]:
        return self._start

    def is_goal(self, state: tuple[tuple[int, int], ...]) -> bool:
        for p_def, anchor in zip(self.pieces, state):
            if p_def.goal_anchors and anchor not in p_def.goal_anchors:
                return False
        return True

    def _allowed_dirs(self, axis: str) -> tuple[tuple[int, int], ...]:
        if axis == "horizontal":
            return ((0, -1), (0, 1))
        if axis == "vertical":
            return ((-1, 0), (1, 0))
        return ((-1, 0), (1, 0), (0, -1), (0, 1))

    def _can_place(
        self,
        p_idx: int,
        anchor: tuple[int, int],
        occupied_others: set[tuple[int, int]],
    ) -> bool:
        ar, ac = anchor
        for dr, dc in self.pieces[p_idx].offsets:
            nr, nc = ar + dr, ac + dc
            if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                return False
            if (nr, nc) in self.walls or (nr, nc) in occupied_others:
                return False
        return True

    def get_neighbors(
        self, state: tuple[tuple[int, int], ...]
    ) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
        neighbors: list[tuple[str, tuple[tuple[int, int], ...]]] = []
        occupied_by: list[set[tuple[int, int]]] = [
            {(ar + dr, ac + dc) for dr, dc in p.offsets}
            for p, (ar, ac) in zip(self.pieces, state)
        ]

        for idx, p_def in enumerate(self.pieces):
            occupied_others: set[tuple[int, int]] = set()
            for j, cells in enumerate(occupied_by):
                if j != idx:
                    occupied_others |= cells

            ar, ac = state[idx]
            for dr, dc in self._allowed_dirs(p_def.move_axis):
                if self.slide_mode == "step":
                    cand = (ar + dr, ac + dc)
                    if self._can_place(idx, cand, occupied_others):
                        nxt = list(state)
                        nxt[idx] = cand
                        neighbors.append(
                            (f"[{p_def.piece_id}] taşını 1 birim {self.DIRS_TR[(dr, dc)]} kaydır", tuple(nxt))
                        )
                else:
                    steps = 0
                    curr = (ar, ac)
                    while self._can_place(idx, (curr[0] + dr, curr[1] + dc), occupied_others):
                        curr = (curr[0] + dr, curr[1] + dc)
                        steps += 1
                    if steps > 0:
                        nxt = list(state)
                        nxt[idx] = curr
                        neighbors.append(
                            (
                                f"[{p_def.piece_id}] taşını sonuna kadar ({steps} br) {self.DIRS_TR[(dr, dc)]} kaydır",
                                tuple(nxt),
                            )
                        )
        return neighbors

    def heuristic(self, state: tuple[tuple[int, int], ...]) -> float:
        """Admissible alt sınır: step modunda Manhattan uzaklığı, glide modunda eksen farkı."""
        h = 0.0
        for p_def, (ar, ac) in zip(self.pieces, state):
            if not p_def.goal_anchors:
                continue
            if self.slide_mode == "step":
                h += min(abs(ar - gr) + abs(ac - gc) for gr, gc in p_def.goal_anchors)
            else:
                best = 2
                for gr, gc in p_def.goal_anchors:
                    if (ar, ac) == (gr, gc):
                        best = 0
                        break
                    if ar == gr or ac == gc:
                        best = min(best, 1)
                h += best
        return h


def group_consecutive_slider_moves(moves: list[str]) -> list[str]:
    """
    Ardışık aynı taş ve aynı yönlü 1-birimlik hamleleri tek satırda birleştirir:
    Örn: 4x '[green_gem] taşını 1 birim Sola ← kaydır' -> '[green_gem] taşını 4 birim Sola ← kaydır'
    """
    if not moves:
        return []
    import re

    pat = re.compile(r"^\[(.+?)\] taşını (\d+) birim (.+?) kaydır$")
    grouped: list[tuple[str, int, str, str]] = []
    for m in moves:
        mt = pat.match(m.strip())
        if not mt:
            grouped.append(("", 1, "", m))
            continue
        pid, cnt_s, direction = mt.group(1), int(mt.group(2)), mt.group(3)
        if grouped and grouped[-1][0] == pid and grouped[-1][2] == direction:
            prev_pid, prev_cnt, prev_dir, _ = grouped[-1]
            new_cnt = prev_cnt + cnt_s
            grouped[-1] = (prev_pid, new_cnt, prev_dir, f"[{prev_pid}] taşını {new_cnt} birim {prev_dir} kaydır")
        else:
            grouped.append((pid, cnt_s, direction, m))
    return [item[3] for item in grouped]


def describe_slider_pieces_tr(spec: DirectionalSliderSpec) -> list[str]:
    """Tahtadaki her parçanın soldan sağa / yukarıdan aşağıya hangi taş olduğunu açıklar."""
    v_bars = sorted(
        [p for p in spec.pieces if p.move_axis == "vertical"],
        key=lambda p: (min(c for _, c in p.cells), min(r for r, _ in p.cells)),
    )
    h_bars = sorted(
        [p for p in spec.pieces if p.move_axis == "horizontal"],
        key=lambda p: (min(r for r, _ in p.cells), min(c for _, c in p.cells)),
    )
    legend: list[str] = []
    for idx, p in enumerate(v_bars, 1):
        r0, c0 = min(r for r, _ in p.cells), min(c for _, c in p.cells)
        legend.append(f"[{p.piece_id}] = Soldan {idx}. dikey çubuk (satır {r0 + 1}, sütun {c0 + 1})")
    for idx, p in enumerate(h_bars, 1):
        r0, c0 = min(r for r, _ in p.cells), min(c for _, c in p.cells)
        side = "üst" if r0 < spec.rows / 2 else "alt"
        lr = "sol" if c0 < spec.cols / 2 else "sağ"
        legend.append(f"[{p.piece_id}] = {lr.capitalize()}-{side} yatay çubuk (satır {r0 + 1}, sütun {c0 + 1})")
    return legend


def slider_spec_to_ascii(spec: DirectionalSliderSpec) -> str:
    """Kullanıcının tahtayı 3 saniyede gözle kontrol edip düzeltebilmesi için okunabilir metin formatı."""
    grid = [["." for _ in range(spec.cols)] for _ in range(spec.rows)]
    for r, c in spec.walls:
        if 0 <= r < spec.rows and 0 <= c < spec.cols:
            grid[r][c] = "#"
    goals_lines: list[str] = []
    for p in spec.pieces:
        for r, c in p.cells:
            if 0 <= r < spec.rows and 0 <= c < spec.cols:
                grid[r][c] = p.piece_id
        if p.goal_cells:
            goals_lines.append(f"GOAL {p.piece_id}: {[(r, c) for r, c in p.goal_cells]}")
    rows_str = "\n".join(" ".join(f"{cell:>3}" for cell in row) for row in grid)
    meta_str = f"MODE: {spec.slide_mode}\n" + "\n".join(goals_lines)
    return f"{rows_str}\n{meta_str}"


def ascii_to_slider_spec(text: str) -> DirectionalSliderSpec:
    """Düzenlenebilir ASCII ızgarayı tekrar DirectionalSliderSpec nesnesine çevirir (`H*` yatay, `V*` dikey, diğerleri omni)."""
    grid_rows: list[list[str]] = []
    slide_mode = "step"
    goals: dict[str, list[tuple[int, int]]] = {}

    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper().startswith("MODE:"):
            mode_val = line.split(":", 1)[1].strip().lower()
            slide_mode = "glide" if mode_val == "glide" else "step"
        elif line.upper().startswith("GOAL "):
            rest = line[5:].strip()
            pid, coords_txt = rest.split(":", 1)
            import ast

            parsed_coords = ast.literal_eval(coords_txt.strip())
            goals[pid.strip()] = [(int(r), int(c)) for r, c in parsed_coords]
        else:
            grid_rows.append(line.split())

    rows = len(grid_rows)
    cols = max((len(r) for r in grid_rows), default=0)
    walls: list[tuple[int, int]] = []
    piece_cells: dict[str, list[tuple[int, int]]] = {}

    for r, row in enumerate(grid_rows):
        for c, tok in enumerate(row):
            if tok == ".":
                continue
            if tok == "#":
                walls.append((r, c))
            else:
                piece_cells.setdefault(tok, []).append((r, c))

    pieces: list[SliderPieceSpec] = []
    for pid, cells in piece_cells.items():
        u = pid.upper()
        if u.startswith("H"):
            axis = "horizontal"
        elif u.startswith("V"):
            axis = "vertical"
        else:
            axis = "omni"
        pieces.append(
            SliderPieceSpec(
                piece_id=pid,
                cells=cells,
                move_axis=axis,  # type: ignore[arg-type]
                goal_cells=goals.get(pid, []),
            )
        )

    return DirectionalSliderSpec(
        rows=rows,
        cols=cols,
        walls=walls,
        pieces=pieces,
        slide_mode=slide_mode,  # type: ignore[arg-type]
    )


# ============================================================================
# 3. ÇÖZÜCÜ B: GERÇEK FİZİKLİ TERAZİ & BÜYÜLÜ MÜREKKEP (ScaleBalanceProblem)
# ============================================================================


class ScaleBalanceProblem(SearchProblem[frozenset[str]]):
    """
    Gerçek Oyun Fiziği (Durum = doldurulmuş kaplar kümesi `frozenset[str]`):
    - Başlangıçta yalnız sabit metal ağırlıklar (`fixed_weights`, örn: 8 ve 3) ağırlık olarak kullanılabilir.
    - Boş bir kabın ağırlığı 0'dır.
    - Boş `p` kabını (hacmi `V_p`) doldurabilmek için mevcut kullanılabilir ağırlıkları (sabit ağırlıklar +
      DAHA ÖNCE DOLDURULMUŞ kaplar) Sol Kefe ve Sağ Kefe'ye öyle yerleştirmeliyiz ki:
        `sum(Karşı_Kefe) - sum(Kabın_Olduğu_Kefe) == V_p`
      (böylece `p` kabına iksir döküldüğü anda `sum + V_p == sum(Karşı_Kefe)` olur ve terazi dengelenir!).
    - Doldurulan `p` kabı artık bundan sonraki adımlarda `V_p` birimlik bir ağırlık olarak kullanılabilir!
    """

    def __init__(self, spec: ScaleBalanceSpec):
        self.fixed_weights = dict(spec.fixed_weights)
        self.pots = {p.pot_name: (p.weight_value, p.ingredient_label) for p in spec.pots}
        self._all_pots = frozenset(self.pots.keys())

    def initial_state(self) -> frozenset[str]:
        return frozenset()

    def is_goal(self, state: frozenset[str]) -> bool:
        return state == self._all_pots

    def _available_weights(self, filled: frozenset[str]) -> list[tuple[str, int]]:
        avail = [(name, val) for name, val in self.fixed_weights.items()]
        for p_name in sorted(filled):
            val, _ = self.pots[p_name]
            avail.append((f"Dolu_{p_name}", val))
        return avail

    @staticmethod
    def _find_pan_arrangement(
        avail: list[tuple[str, int]], target_diff: int
    ) -> Optional[tuple[list[str], list[str]]]:
        """
        `sum(left_pan) - sum(right_pan) == target_diff` (boş kap Sağ Kefe'ye konacak şekilde)
        sağlayan en az elemanlı kefe yerleşimini bulur.
        """
        n = len(avail)
        best_pair: Optional[tuple[int, list[str], list[str]]] = None

        def dfs(idx: int, diff: int, left: list[str], right: list[str]) -> None:
            nonlocal best_pair
            used_cnt = len(left) + len(right)
            if best_pair is not None and used_cnt >= best_pair[0]:
                return
            if idx == n:
                if diff == target_diff:
                    best_pair = (used_cnt, list(left), list(right))
                return
            name, w = avail[idx]
            # 1) Masada bırak
            dfs(idx + 1, diff, left, right)
            # 2) Sol kefeye koy (+w)
            left.append(f"{name}({w})")
            dfs(idx + 1, diff + w, left, right)
            left.pop()
            # 3) Sağ kefeye (boş kabın yanına) koy (-w)
            right.append(f"{name}({w})")
            dfs(idx + 1, diff - w, left, right)
            right.pop()

        dfs(0, 0, [], [])
        if best_pair is None:
            return None
        return best_pair[1], best_pair[2]

    def get_neighbors(self, state: frozenset[str]) -> list[tuple[str, frozenset[str]]]:
        avail = self._available_weights(state)
        out: list[tuple[str, frozenset[str]]] = []
        for pot_name, (cap, ingredient) in sorted(self.pots.items(), key=lambda x: x[1][0]):
            if pot_name in state:
                continue
            arrangement = self._find_pan_arrangement(avail, cap)
            if arrangement is not None:
                left_items, right_items = arrangement
                right_desc = " + ".join(right_items + [f"Boş_{pot_name}({cap})"])
                left_desc = " + ".join(left_items)
                step_text = (
                    f"Sol Kefe: [{left_desc}] | Sağ Kefe: [{right_desc}] koy -> "
                    f"'{ingredient}' şişesini {pot_name} ({cap}) kabına dök!"
                )
                out.append((step_text, state | {pot_name}))
        return out

    def heuristic(self, state: frozenset[str]) -> float:
        # Her doldurulmamış kap en az 1 ölçüm/doldurma adımı gerektirir (Admissible!)
        return float(len(self._all_pots - state))


# ============================================================================
# 4. ÇÖZÜCÜ C: BUTON PERMÜTASYON & ONLINE GEÇİŞ ÖĞRENİCİ (ButtonPermutation)
# ============================================================================


def infer_permutation_from_observation(
    before_slots: list[str], after_slots: list[str]
) -> list[tuple[int, int]]:
    """
    Bir butona 1 kez basıldıktan önceki ve sonraki yuva etiketlerini karşılaştırarak
    `(kaynak_yuva, hedef_yuva)` permütasyonunu otomatik öğrenir (Online Model Learning).
    Not: Aynı renkten birden fazla varsa minimum kayma uzaklıklı birebir eşleşmeyi bulur.
    """
    if len(before_slots) != len(after_slots):
        raise ValueError("Önceki ve sonraki yuva sayıları eşit olmalı.")
    n = len(before_slots)
    changed_indices = [i for i in range(n) if before_slots[i] != after_slots[i]]
    if not changed_indices:
        return []

    # Aynı sembol sayılarını koruyan en küçük toplam yer değiştirmeli permütasyonu bul
    used_src: set[int] = set()
    mapping: list[tuple[int, int]] = []

    # Önce değişmeyen ama döngü dışında kalan yuvaları sabitlemeyi dene; tutmazsa tüm yuvalardan eşle
    remaining_dst = list(range(n))
    for dst in list(remaining_dst):
        if before_slots[dst] == after_slots[dst]:
            used_src.add(dst)
            remaining_dst.remove(dst)

    for dst in remaining_dst:
        target_tok = after_slots[dst]
        candidates = [
            s for s in range(n) if s not in used_src and before_slots[s] == target_tok
        ]
        if not candidates:
            # Sabit varsayılan bir yuva aslında döngünün parçasıymış; tam eşleştirmeye geç
            return _full_bipartite_permutation(before_slots, after_slots)
        best_src = min(candidates, key=lambda s: abs(s - dst))
        used_src.add(best_src)
        mapping.append((best_src, dst))

    return sorted(mapping)


def _full_bipartite_permutation(before: list[str], after: list[str]) -> list[tuple[int, int]]:
    n = len(before)
    used: set[int] = set()
    out: list[tuple[int, int]] = []
    for dst in range(n):
        cands = [s for s in range(n) if s not in used and before[s] == after[dst]]
        if not cands:
            return []
        src = min(cands, key=lambda s: (0 if s != dst else 1, abs(s - dst)))
        used.add(src)
        if src != dst:
            out.append((src, dst))
    return out


class ButtonPermutationProblem(SearchProblem[tuple[str, ...]]):
    def __init__(self, spec: ButtonPermutationSpec):
        self._start = tuple(spec.slot_labels)
        self.buttons = {
            bname: [(int(s), int(d)) for s, d in pairs]
            for bname, pairs in spec.known_transitions.items()
            if pairs
        }
        self.button_cells = dict(spec.button_cells)
        self.goal_slots = {int(k): v for k, v in spec.goal_slots.items()}

    def initial_state(self) -> tuple[str, ...]:
        return self._start

    def is_goal(self, state: tuple[str, ...]) -> bool:
        return all(state[idx] == val for idx, val in self.goal_slots.items())

    def get_neighbors(self, state: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
        out: list[tuple[str, tuple[str, ...]]] = []
        for bname, pairs in self.buttons.items():
            nxt = list(state)
            for src, dst in pairs:
                nxt[dst] = state[src]
            nxt_t = tuple(nxt)
            if nxt_t != state:
                cell_info = f" ({self.button_cells[bname]})" if bname in self.button_cells else ""
                out.append((f"Butona Tıkla: {bname}{cell_info}", nxt_t))
        return out

    def heuristic(self, state: tuple[str, ...]) -> float:
        max_changed = max((len(p) for p in self.buttons.values()), default=1)
        misplaced = sum(1 for idx, val in self.goal_slots.items() if state[idx] != val)
        return misplaced / float(max(1, max_changed))


# ============================================================================
# 5. DERS MÜFREDATI EK MODÜLÜ: MDP VALUE ITERATION & TABULAR Q-LEARNING
# ============================================================================


def solve_with_value_iteration(
    problem: SearchProblem[S],
    gamma: float = 0.96,
    step_cost: float = -1.0,
    goal_reward: float = 100.0,
    tol: float = 1e-5,
    max_states: int = 10_000,
) -> SearchStats:
    """
    Sonlu bir SearchProblem durum uzayını deterministik Markov Karar Süreci (MDP) olarak kurar
    ve Bellman Optimality denklemiyle (Value Iteration) optimal politikayı bulur.
    """
    t0 = time.perf_counter()
    start = problem.initial_state()

    # Erişilebilir durum uzayını çıkar
    q: deque[S] = deque([start])
    transitions: dict[S, list[tuple[str, S]]] = {start: []}
    while q and len(transitions) < max_states:
        s = q.popleft()
        if problem.is_goal(s):
            transitions[s] = []
            continue
        nbrs = problem.get_neighbors(s)
        transitions[s] = nbrs
        for _, nxt in nbrs:
            if nxt not in transitions and len(transitions) < max_states:
                transitions[nxt] = []
                q.append(nxt)

    values: dict[S, float] = {s: (goal_reward if problem.is_goal(s) else 0.0) for s in transitions}
    iters = 0
    while iters < 500:
        iters += 1
        delta = 0.0
        for s, nbrs in transitions.items():
            if problem.is_goal(s) or not nbrs:
                continue
            best_v = max(step_cost + gamma * values.get(nxt, 0.0) for _, nxt in nbrs)
            delta = max(delta, abs(best_v - values[s]))
            values[s] = best_v
        if delta < tol:
            break

    # Optimal politikayı (greedy rollout) çıkar
    curr = start
    moves: list[str] = []
    seen: set[S] = {curr}
    while not problem.is_goal(curr) and len(moves) < 100:
        nbrs = transitions.get(curr, [])
        if not nbrs:
            break
        best_act, best_nxt = max(nbrs, key=lambda item: step_cost + gamma * values.get(item[1], -1e9))
        moves.append(best_act)
        curr = best_nxt
        if curr in seen:
            break
        seen.add(curr)

    solved = problem.is_goal(curr)
    return SearchStats(
        f"MDP Value Iteration ({iters} iter)",
        solved,
        moves if solved else [],
        len(transitions),
        len(transitions),
        (time.perf_counter() - t0) * 1000.0,
    )


def solve_with_q_learning(
    problem: SearchProblem[S],
    episodes: int = 800,
    alpha: float = 0.35,
    gamma: float = 0.96,
    epsilon: float = 0.25,
    seed: int = 42,
) -> SearchStats:
    """Tablo tabanlı Q-Learning (Model-Free RL) ile optimal bulmaca politikası öğrenir."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    start = problem.initial_state()
    q_table: dict[tuple[S, int], float] = {}
    nbr_cache: dict[S, list[tuple[str, S]]] = {}
    total_updates = 0

    def get_nbrs(st: S) -> list[tuple[str, S]]:
        if st not in nbr_cache:
            nbr_cache[st] = problem.get_neighbors(st)
        return nbr_cache[st]

    for ep in range(episodes):
        s = start
        eps = max(0.05, epsilon * (1.0 - ep / float(episodes)))
        for _ in range(45):
            if problem.is_goal(s):
                break
            nbrs = get_nbrs(s)
            if not nbrs:
                break
            if rng.random() < eps:
                a_idx = rng.randrange(len(nbrs))
            else:
                a_idx = max(range(len(nbrs)), key=lambda i: q_table.get((s, i), 0.0))

            _, nxt = nbrs[a_idx]
            reward = 100.0 if problem.is_goal(nxt) else -1.0
            nxt_nbrs = get_nbrs(nxt)
            max_next_q = (
                0.0
                if (problem.is_goal(nxt) or not nxt_nbrs)
                else max(q_table.get((nxt, j), 0.0) for j in range(len(nxt_nbrs)))
            )
            old_q = q_table.get((s, a_idx), 0.0)
            q_table[(s, a_idx)] = old_q + alpha * (reward + gamma * max_next_q - old_q)
            total_updates += 1
            s = nxt

    # Öğrenilen Q-tablosundan açgözlü (greedy) çözüm yolunu çıkar
    curr = start
    moves: list[str] = []
    seen: set[S] = {curr}
    while not problem.is_goal(curr) and len(moves) < 80:
        nbrs = get_nbrs(curr)
        if not nbrs:
            break
        best_i = max(range(len(nbrs)), key=lambda i: q_table.get((curr, i), -1e9))
        act, nxt = nbrs[best_i]
        moves.append(act)
        curr = nxt
        if curr in seen:
            break
        seen.add(curr)

    solved = problem.is_goal(curr)
    return SearchStats(
        f"Tabular Q-Learning ({episodes} ep)",
        solved,
        moves if solved else [],
        total_updates,
        len(nbr_cache),
        (time.perf_counter() - t0) * 1000.0,
    )
