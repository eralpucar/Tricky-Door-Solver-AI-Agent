"""
Küresel Dinamik STRIPS Planlayıcı — Deterministik Python Yüklemli A* + h_max (planner.py)
ÖNEMLİ MİMARİ FARK:
- VLM artık ham STRIPS string yüklemleri (`resolved(...)` vs `cleared(...)` yazım hatası riski!) ÜRETMEZ!
- VLM yalnızca `(action_type, item_ids, target_location_id, target_object_id, produced_item_id, consumes_items, cost)`
  alanlarını doldurur; `precond`, `add_effects`, `del_effects` ve `goal_predicates` kümelerini **%100 deterministik
  olarak Python** inşa eder! Böylece süpürge->örümcek ağı veya 4 anahtar->kapak eşleşmeleri ASLA düşmez!
"""

from __future__ import annotations
from dataclasses import dataclass
import heapq
from typing import Optional
from schemas import OperatorProposalBatch, ProposedOperator
from vlm_client import GeminiVLMClient
from world_memory import WorldMemory

STRIPS_PROMPT_SYSTEM = """You are the symbolic STRIPS action proposer for an escape-room AI agent.
You receive:
1. ALL held inventory items (including items scrolled off-screen!).
2. ALL unresolved obstacles across visited rooms (`location_id` + `object_id` + `requirement_hint`).
3. Accumulated clues and recipes (`clue_notes`).
4. Failed/blacklisted operator names (NEVER propose them again).

HOW TO PROPOSE ACTIONS:
- `use_item`: Use 1 OR MORE held items on an obstacle (`target_location_id` and `target_object_id`).
  * Example 1 (single reusable tool): `item_ids=["cleaning_brush"]`, `target_location_id="workshop"`, `target_object_id="dust_layer"`, `consumes_items=False`, `cost=1.0`.
  * Example 2 (multi-item / multi-key lock!): If an obstacle requires N keys/parts (e.g., `needs N keys` or N slots) and the inventory holds all N matching items,
    propose ONE `use_item` action listing ALL N item IDs in `item_ids` (`item_ids=["key_a","key_b","key_c"]`, `consumes_items=True`, `cost=1.0`)!
    If fewer than N required items are held, DO NOT propose unlocking it yet — wait until all N items are collected!
  * Example 3 (cutting / harvesting): `item_ids=["cutting_blade"]` on `hanging_cord` (`consumes_items=False`, `produced_item_id="cord"`, `cost=1.0`).
- `combine`: Combine 2 to 5 held items in inventory (`metal_head + wooden_shaft + cutting_blade -> produced_item_id="assembled_tool"`, `cost=1.1`).
- `disassemble`: Use a sharp held tool on another held item to extract a needed component (`cost=1.4`).

STRICT REALISM:
- NEVER propose prying locks/containers/doors with blades!
- NEVER propose using unrelated items on puzzle boards or locks!
- If no realistic action is currently ready, return `operators=[]`.
"""


@dataclass(frozen=True)
class STRIPSOperator:
    name: str
    action_type: str  # "combine" | "disassemble" | "use_item"
    item_ids: tuple[str, ...]
    target_location_id: Optional[str]
    target_object_id: Optional[str]
    consumes_items: bool
    precond: frozenset[str]
    add_effects: frozenset[str]
    del_effects: frozenset[str]
    cost: float
    explanation_tr: str


def compute_h_max(
    state: frozenset[str],
    goals: set[str],
    operators: list[STRIPSOperator],
) -> float:
    if any(g in state for g in goals):
        return 0.0
    fact_cost: dict[str, float] = {f: 0.0 for f in state}
    changed = True
    while changed:
        changed = False
        for op in operators:
            if all(p in fact_cost for p in op.precond):
                pre_max = max((fact_cost[p] for p in op.precond), default=0.0)
                new_c = pre_max + op.cost
                for eff in op.add_effects:
                    if new_c < fact_cost.get(eff, float("inf")) - 1e-6:
                        fact_cost[eff] = new_c
                        changed = True
    return min((fact_cost.get(g, float("inf")) for g in goals), default=float("inf"))


def strips_astar_search(
    initial_state: frozenset[str],
    goal_predicates: set[str],
    operators: list[STRIPSOperator],
    blacklisted_ops: set[str],
    max_expansions: int = 2500,
) -> tuple[Optional[list[STRIPSOperator]], int]:
    if not goal_predicates or not operators:
        return None, 0
    usable_ops = [op for op in operators if op.name not in blacklisted_ops]
    if not usable_ops:
        return None, 0

    h0 = compute_h_max(initial_state, goal_predicates, usable_ops)
    if h0 == float("inf"):
        return None, 0

    counter = 0
    pq: list[tuple[float, float, int, frozenset[str], list[STRIPSOperator]]] = [
        (h0, 0.0, counter, initial_state, [])
    ]
    best_g: dict[frozenset[str], float] = {initial_state: 0.0}
    expanded = 0

    while pq and expanded < max_expansions:
        _, g, _, state, plan = heapq.heappop(pq)
        if any(goal in state for goal in goal_predicates):
            return plan, expanded
        if g > best_g.get(state, float("inf")) + 1e-9:
            continue
        expanded += 1
        for op in usable_ops:
            if op.precond.issubset(state):
                nxt_state = (state - op.del_effects) | op.add_effects
                nxt_g = g + op.cost
                if nxt_g + 1e-9 < best_g.get(nxt_state, float("inf")):
                    best_g[nxt_state] = nxt_g
                    h = compute_h_max(nxt_state, goal_predicates, usable_ops)
                    if h < float("inf"):
                        counter += 1
                        heapq.heappush(pq, (nxt_g + h, nxt_g, counter, nxt_state, plan + [op]))
    return None, expanded


def _resolve_id(raw_id: str, candidates: set[str]) -> Optional[str]:
    """VLM'in yazdığı id tam eşleşmezse alt-dize (fuzzy) olarak en yakın adayı bulur."""
    clean = raw_id.strip()
    if clean in candidates:
        return clean
    low = clean.lower()
    for c in candidates:
        if c.lower() == low:
            return c
    for c in candidates:
        if low in c.lower() or c.lower() in low:
            return c
    return None


class GlobalSTRIPSPlanner:
    def __init__(self, vlm_client: GeminiVLMClient):
        self.vlm_client = vlm_client
        self.blacklisted_operators: set[str] = set()
        self.operators: dict[str, STRIPSOperator] = {}
        self.goals: set[str] = set()
        self._last_world_sig: str = ""
        self.last_expanded_nodes: int = 0

    def blacklist(self, op_name: str) -> None:
        self.blacklisted_operators.add(op_name)

    @staticmethod
    def build_world_facts(memory: WorldMemory) -> frozenset[str]:
        facts: set[str] = set()
        for item in memory.all_known_inventory.values():
            if item.count_current >= item.count_total:
                facts.add(f"has({item.id})")
        for obs_key in memory.global_unresolved_obstacles():
            facts.add(f"obstacle({obs_key})")
        return frozenset(facts)

    def refresh_domain(self, memory: WorldMemory) -> None:
        inv_items = [
            f"{i.id} (label='{i.label}', plus={i.has_plus}, count={i.count_current}/{i.count_total})"
            for i in sorted(memory.all_known_inventory.values(), key=lambda x: x.id)
        ]
        unres = memory.global_unresolved_obstacles()
        obstacles = [
            f"location_id='{k.split(':', 1)[0]}', object_id='{k.split(':', 1)[1]}', label='{o.label}', hint='{o.requirement_hint or 'none'}'"
            for k, o in sorted(unres.items())
        ]
        clues = list(memory.clue_bank.text_notes)
        world_sig = f"{inv_items}||{obstacles}||{len(clues)}"
        if world_sig == self._last_world_sig or not inv_items:
            return
        self._last_world_sig = world_sig

        prompt = (
            f"Held inventory items (including off-screen items):\n{inv_items}\n\n"
            f"Unresolved obstacles across all visited rooms:\n{obstacles}\n\n"
            f"Clues / recipes:\n{clues}\n\n"
            f"Blacklisted failed operators:\n{sorted(self.blacklisted_operators)}\n\n"
            "Propose realistic STRIPS actions using the exact IDs above."
        )
        batch = self.vlm_client.ask_structured(
            prompt=prompt,
            schema_cls=OperatorProposalBatch,
            images=None,
            use_reasoning=False,
            system_instruction=STRIPS_PROMPT_SYSTEM,
        )

        known_inv_ids = set(memory.all_known_inventory.keys())
        locs_set = set(memory.nodes.keys())

        for p in batch.operators:
            op = self._build_deterministic_operator(p, known_inv_ids, locs_set, unres)
            if op is not None:
                self.operators[op.name] = op
                for eff in op.add_effects:
                    if eff.startswith("resolved(") or eff.startswith("crafted("):
                        self.goals.add(eff)

    @staticmethod
    def _build_deterministic_operator(
        p: ProposedOperator,
        known_inv_ids: set[str],
        locs_set: set[str],
        unres: dict[str, object],
    ) -> Optional[STRIPSOperator]:
        """VLM önerisinden %100 tutarlı sembolik STRIPS yüklemlerini Python tarafında inşa eder."""
        resolved_items: list[str] = []
        for raw_iid in p.item_ids:
            m = _resolve_id(raw_iid, known_inv_ids)
            if m is None:
                return None
            if m not in resolved_items:
                resolved_items.append(m)
        if not resolved_items:
            return None

        precond: set[str] = {f"has({iid})" for iid in resolved_items}
        add_eff: set[str] = set()
        del_eff: set[str] = {f"has({iid})" for iid in resolved_items} if p.consumes_items else set()

        if p.action_type == "use_item":
            if not p.target_object_id:
                return None
            # Hedef (location_id, object_id) çiftini gerçek çözülmemiş engellerden bul
            matched_key: Optional[str] = None
            raw_loc = (p.target_location_id or "").strip()
            raw_obj = p.target_object_id.strip()
            if ":" in raw_obj and not raw_loc:
                raw_loc, raw_obj = raw_obj.split(":", 1)

            loc_match = _resolve_id(raw_loc, locs_set) if raw_loc else None
            if loc_match:
                loc_objs = {
                    k.split(":", 1)[1] for k in unres if k.startswith(f"{loc_match}:")
                }
                obj_match = _resolve_id(raw_obj, loc_objs)
                if obj_match:
                    matched_key = f"{loc_match}:{obj_match}"
            if matched_key is None:
                # Tüm odalardaki engellerde nesne adını ara
                for k in unres:
                    _, oid = k.split(":", 1)
                    if oid == raw_obj or raw_obj.lower() in oid.lower() or oid.lower() in raw_obj.lower():
                        matched_key = k
                        break
            if matched_key is None:
                return None

            t_loc, t_obj = matched_key.split(":", 1)
            precond.add(f"obstacle({matched_key})")
            add_eff.add(f"resolved({matched_key})")
            if p.produced_item_id:
                add_eff.add(f"has({p.produced_item_id.strip()})")
            name = f"use({','.join(resolved_items)} -> {matched_key})"
            return STRIPSOperator(
                name=name,
                action_type="use_item",
                item_ids=tuple(resolved_items),
                target_location_id=t_loc,
                target_object_id=t_obj,
                consumes_items=p.consumes_items,
                precond=frozenset(precond),
                add_effects=frozenset(add_eff),
                del_effects=frozenset(del_eff),
                cost=max(0.5, float(p.cost)),
                explanation_tr=p.explanation_tr,
            )

        # combine veya disassemble
        if len(resolved_items) < 2 and p.action_type == "combine":
            return None
        prod = (p.produced_item_id or f"crafted_{'_'.join(resolved_items)}").strip()
        add_eff.add(f"has({prod})")
        add_eff.add(f"crafted({prod})")
        name = f"{p.action_type}({','.join(resolved_items)} -> {prod})"
        return STRIPSOperator(
            name=name,
            action_type=p.action_type,
            item_ids=tuple(resolved_items),
            target_location_id=None,
            target_object_id=None,
            consumes_items=p.consumes_items,
            precond=frozenset(precond),
            add_effects=frozenset(add_eff),
            del_effects=frozenset(del_eff),
            cost=max(0.5, float(p.cost)),
            explanation_tr=p.explanation_tr,
        )

    def plan_next(
        self,
        memory: WorldMemory,
        max_operator_cost: float = 1.85,
    ) -> Optional[list[STRIPSOperator]]:
        if not memory.all_known_inventory:
            return None
        self.refresh_domain(memory)
        initial_state = self.build_world_facts(memory)
        active_goals = {g for g in self.goals if g not in initial_state}
        filtered_ops: list[STRIPSOperator] = []
        for op in self.operators.values():
            if op.cost > max_operator_cost:
                continue
            if (
                op.action_type == "use_item"
                and op.target_location_id
                and op.target_object_id
                and op.item_ids
                and op.target_location_id in memory.nodes
                and op.target_object_id in memory.nodes[op.target_location_id].objects
            ):
                t_obj = memory.nodes[op.target_location_id].objects[op.target_object_id]
                sig_items = "+".join(op.item_ids)
                if memory.is_use_blocked(op.target_location_id, sig_items, t_obj):
                    continue
            filtered_ops.append(op)

        plan, expanded = strips_astar_search(
            initial_state=initial_state,
            goal_predicates=active_goals,
            operators=filtered_ops,
            blacklisted_ops=self.blacklisted_operators,
        )
        self.last_expanded_nodes = expanded
        return plan
