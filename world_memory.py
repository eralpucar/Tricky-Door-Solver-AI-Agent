"""
[Döngü Korumalı Küresel Sahne Grafiği ve İkon-Kanonik Hafıza (world_memory.py)
Gerçek oyun kaydından yakalanan 3 döngü hatasını kesin olarak önler:
1. Envanter İkon Özeti (`icon_hash` eşleştirme): VLM bir eşyaya farklı turlarda farklı isim verse bile
   (`knife` -> `dagger`, `recipe_scroll` -> `clue_scroll`), görsel ikon özetiyle aynı kanonik `id`'ye kilitler!
   Böylece '+' ikonlu eşya ASLA 11 kez üst üste tıklanmaz!
2. Uzamsal Kova Tabu (`spatial_sig`): Tıklamalar ve eşya kullanımları VLM'in değişken kelimeleriyle değil,
   ekrandaki `(bx, by)` koordinat kovasıyla izlenir; aynı noktaya aynı eşya ikinci kez denenemez!
3. Güvenli Geri Çıkış: `'back'` aksiyonu ASLA kara listeye (`tabu_actions`) alınmaz ve `inspect` pencereleri
   oda geçiş grafiğini kirletmez!
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from PIL import Image
from perception import (
    ClueBank,
    box_2d_to_cell_and_center,
    compute_center_dhash,
    hamming_distance,
    local_target_rms_diff,
)
from schemas import DetectedObject, InventoryItem, SceneObservation


def _rgb_sig_distance(sig1: list[int], sig2: list[int]) -> float:
    """27 elemanlı 3x3 RGB imzası arasındaki ortalama kanal farkını hesaplar."""
    if not sig1 or not sig2 or len(sig1) != len(sig2):
        return 999.0
    return sum(abs(a - b) for a, b in zip(sig1, sig2)) / float(len(sig1))


def spatial_bucket(box_2d: Optional[list[int]], cell: Optional[str] = None) -> tuple[int, int]:
    """0..1000 koordinatlarını hassas ~22x22 uzamsal kovaya çevirir (aynı hücredeki iki küçük eşyayı birbirinden ayırır!)."""
    if box_2d and len(box_2d) == 4:
        _, (cx, cy) = box_2d_to_cell_and_center(box_2d)
        return (cx // 45, cy // 45)
    if cell:
        c = cell.strip().upper()
        return (hash(c) % 97, 0)
    return (-1, -1)


@dataclass
class LocationNode:
    location_id: str
    scene_type: str
    summary: str
    has_back_button: bool
    back_cell: str
    center_hash: str = ""
    objects: dict[str, DetectedObject] = field(default_factory=dict)
    visit_count: int = 1
    deep_swept: bool = False
    scanned_quadrants: set[int] = field(default_factory=set)
    last_image: Optional[Image.Image] = None


@dataclass
class PendingTransition:
    from_location: str
    action_sig: str
    spatial_key: Optional[tuple[str, str, int, int]]
    target_cell: Optional[str]
    target_box_2d: Optional[list[int]]
    target_object_id: Optional[str]
    plan_operator_name: Optional[str]
    inv_signature_before: str
    image_before: Optional[Image.Image]


class WorldMemory:
    def __init__(self, clue_bank: Optional[ClueBank] = None):
        self.nodes: dict[str, LocationNode] = {}
        # edges[from_loc][action_sig] = (to_loc, target_box_2d, human_label)
        self.edges: dict[str, dict[str, tuple[str, Optional[list[int]], str]]] = {}
        self.parent_location: dict[str, str] = {}

        # Renkli 3x3 ikon imzası -> Kanonik item_id (kırmızı yakut ile gri anahtarı ASLA karıştırmaz!)
        self.icon_registry: list[tuple[list[int], str, str]] = []  # [(icon_sig, canonical_id, label)]
        self.visible_inventory: dict[str, InventoryItem] = {}
        self.all_known_inventory: dict[str, InventoryItem] = {}

        # Durum kümeleri
        self.tabu_actions: set[tuple[str, str]] = set()
        self.tabu_spatial: set[tuple[str, str, int, int]] = set()  # (loc_id, kind_or_item, bx, by)
        self.explored_spatial: set[tuple[str, int, int]] = set()   # (loc_id, bx, by)
        self.resolved_obstacles: set[str] = set()                  # "loc_id:obj_id"
        self.inspected_plus_ids: set[str] = set()                  # kanonik item_id

        self.clue_bank = clue_bank or ClueBank()
        self.current_location_id: Optional[str] = None
        self.last_non_inspect_location: Optional[str] = None
        self.pending: Optional[PendingTransition] = None
        self.step_count: int = 0
        self.replan_count: int = 0

    @property
    def known_location_summaries(self) -> dict[str, str]:
        return {
            lid: node.summary
            for lid, node in self.nodes.items()
            if node.scene_type != "item_inspect"
        }

    @property
    def known_objects_by_location(self) -> dict[str, list[str]]:
        return {
            lid: sorted(node.objects.keys())
            for lid, node in self.nodes.items()
            if node.scene_type != "item_inspect"
        }

    @property
    def known_inventory_names(self) -> dict[str, str]:
        return {iid: item.label for iid, item in self.all_known_inventory.items()}

    def _canonicalize_inventory(self, items: list[InventoryItem]) -> None:
        """
        1) Renkli 3x3 RGB imzası çok yakın olan (`dist <= 11.0`) eşyaları eski kanonik kimliğine eşler.
        2) ÖNEMLİ: Aynı ekranda aynı anda görünen İKİ FARKLI SLOT ASLA aynı `id` değerini alamaz!
           (Böylece 4 farklı anahtar veya yakut+anahtar hiçbir zaman birbirinin üzerine yazılmaz!)
        """
        used_in_this_frame: set[str] = set()
        for item in items:
            matched_id: Optional[str] = None
            matched_label: Optional[str] = None
            best_dist = 999.0
            if item.icon_sig:
                for reg_sig, reg_id, reg_lbl in self.icon_registry:
                    if reg_id in used_in_this_frame:
                        continue
                    d = _rgb_sig_distance(item.icon_sig, reg_sig)
                    if d <= 11.0 and d < best_dist:
                        best_dist = d
                        matched_id = reg_id
                        matched_label = reg_lbl

            if matched_id is not None:
                item.id = matched_id
                if matched_label:
                    item.label = matched_label
            else:
                # Eğer VLM aynı frame içinde iki slota yanlışlıkla aynı id verdiyse benzersiz yap
                base_id = item.id
                suffix = 2
                while item.id in used_in_this_frame:
                    item.id = f"{base_id}_{suffix}"
                    suffix += 1
                if item.icon_sig:
                    self.icon_registry.append((item.icon_sig, item.id, item.label))
            used_in_this_frame.add(item.id)

    @staticmethod
    def _inv_signature(items: list[InventoryItem]) -> str:
        return "|".join(sorted(f"{i.id}:{i.count_current}/{i.count_total}" for i in items))

    def is_click_blocked(self, loc_id: str, obj: DetectedObject) -> bool:
        bx, by = spatial_bucket(obj.box_2d, obj.cell)
        if (loc_id, "click", bx, by) in self.tabu_spatial:
            return True
        if not obj.box_2d and (loc_id, f"click:{obj.cell}") in self.tabu_actions:
            return True
        return False

    def is_frontier_explored(self, loc_id: str, obj: DetectedObject) -> bool:
        bx, by = spatial_bucket(obj.box_2d, obj.cell)
        return (loc_id, bx, by) in self.explored_spatial or self.is_click_blocked(loc_id, obj)

    def is_use_blocked(self, loc_id: str, item_id: str, obj: DetectedObject) -> bool:
        bx, by = spatial_bucket(obj.box_2d, obj.cell)
        if (loc_id, f"use:{item_id}", bx, by) in self.tabu_spatial:
            return True
        if (loc_id, f"use:{item_id}->{obj.cell}") in self.tabu_actions:
            return True
        return False

    def _resolve_visual_location(self, obs: SceneObservation, raw_image: Image.Image) -> str:
        """
        `flash-lite` yakın çekime girildiğinde arka plandaki odayı görüp aynı `location_id` ('cabin_interior')
        verirse, orta %50 görüntünün `center_hash` farkından bunun YENİ bir yakın çekim olduğunu %100 yakalar!
        """
        if obs.scene_type == "item_inspect":
            return f"inspect_popup_{self.last_non_inspect_location or 'scene'}"

        c_hash = compute_center_dhash(raw_image)
        best_nid: Optional[str] = None
        best_dist = 99
        for nid, node in self.nodes.items():
            if node.scene_type == "item_inspect" or not node.center_hash:
                continue
            # 'room' sahnelerinde küçük yazı/meşale değişimlerinde sahte düğüm açmamak için eşik 18,
            # 'closeup' sahnelerinde farklı yakın çekimleri net ayırmak için eşik 12!
            if (node.scene_type == "room") != (obs.scene_type == "room"):
                continue
            thresh = 18 if obs.scene_type == "room" else 12
            d = hamming_distance(c_hash, node.center_hash)
            if d <= thresh and d < best_dist:
                best_dist = d
                best_nid = nid

        if best_nid is not None:
            return best_nid

        # Görsel olarak YENİ bir sahne/yakın çekim! Eğer VLM eski bir ismi tekrar kullandıysa benzersiz yap:
        cand = obs.location_id
        if cand in self.nodes:
            cand = f"{cand}_{obs.scene_type}_{c_hash[:4]}"
        return cand

    def update_from_observation(
        self,
        obs: SceneObservation,
        raw_image: Image.Image,
    ) -> list[str]:
        events: list[str] = []
        self._canonicalize_inventory(obs.inventory)

        c_hash = compute_center_dhash(raw_image)
        obs.location_id = self._resolve_visual_location(obs, raw_image)
        if obs.scene_type != "item_inspect":
            self.last_non_inspect_location = obs.location_id

        loc_id = obs.location_id
        curr_inv_sig = self._inv_signature(obs.inventory)

        # 1) Önceki hamlenin etkisini değerlendir
        if self.pending is not None:
            p = self.pending
            loc_changed = loc_id != p.from_location
            inv_changed = curr_inv_sig != p.inv_signature_before
            patch_diff = (
                local_target_rms_diff(p.image_before, raw_image, p.target_cell, p.target_box_2d)
                if p.image_before is not None
                else 0.0
            )
            meaningful_patch_change = patch_diff >= 13.0

            if loc_changed:
                # ÖNEMLİ: `inspect:` aksiyonlarını ASLA oda navigasyon kenarı olarak kaydetme!
                if not p.action_sig.startswith("inspect:") and obs.scene_type != "item_inspect":
                    if not p.from_location.startswith("inspect_popup_"):
                        self.add_edge(
                            p.from_location,
                            p.action_sig,
                            loc_id,
                            p.target_box_2d,
                            f"{p.action_sig} -> {loc_id}",
                        )
                        if p.action_sig != "back" and (
                            obs.scene_type in ("closeup", "minigame") or obs.has_back_button
                        ):
                            self.parent_location.setdefault(loc_id, p.from_location)
                            self.add_edge(loc_id, "back", p.from_location, None, f"Geri Çık -> {p.from_location}")
                events.append(f"Görünüm geçişi: {p.from_location} -> {loc_id}")

            elif inv_changed or meaningful_patch_change:
                events.append(f"İlerleme algılandı (envanter={inv_changed}, yerel_fark={patch_diff:.1f}).")
                if p.target_object_id:
                    still_there = any(o.id == p.target_object_id for o in obs.objects)
                    if not still_there:
                        self.resolved_obstacles.add(f"{p.from_location}:{p.target_object_id}")
                    elif p.spatial_key:
                        self.tabu_spatial.add(p.spatial_key)
            else:
                # ÖNEMLİ: 'back' aksiyonu ASLA kara listeye alınmaz!
                if p.action_sig != "back":
                    self.tabu_actions.add((p.from_location, p.action_sig))
                    if p.spatial_key is not None:
                        self.tabu_spatial.add(p.spatial_key)
                    self.replan_count += 1
                    events.append(f"Değişim yok (No-Op): {p.action_sig} bu noktada kara listeye alındı.")

        # 2) Sahne düğümünü güncelle
        prev_objs = self.nodes[loc_id].objects if loc_id in self.nodes else {}
        curr_obj_map = {o.id: o for o in obs.objects}
        for old_id, old_obj in prev_objs.items():
            if old_id not in curr_obj_map and old_obj.category == "obstacle":
                self.resolved_obstacles.add(f"{loc_id}:{old_id}")

        if loc_id in self.nodes:
            node = self.nodes[loc_id]
            node.visit_count += 1
            node.scene_type = obs.scene_type
            node.summary = obs.scene_summary
            node.has_back_button = obs.has_back_button
            node.back_cell = obs.back_cell or "BACK"
            node.center_hash = c_hash
            node.objects = curr_obj_map
            node.last_image = raw_image.copy()
        else:
            self.nodes[loc_id] = LocationNode(
                location_id=loc_id,
                scene_type=obs.scene_type,
                summary=obs.scene_summary,
                has_back_button=obs.has_back_button,
                back_cell=obs.back_cell or "BACK",
                center_hash=c_hash,
                objects=curr_obj_map,
                last_image=raw_image.copy(),
            )
            self.edges.setdefault(loc_id, {})

        # 3) Envanter belleğini güncelle
        self.visible_inventory = {item.id: item for item in obs.inventory}
        if not obs.has_more_inventory_left and not obs.has_more_inventory_right:
            self.all_known_inventory = dict(self.visible_inventory)
        else:
            self.all_known_inventory.update(self.visible_inventory)

        # 4) İpuçlarını kaydet
        self.clue_bank.add_clue(obs, raw_image)
        self.current_location_id = loc_id
        self.pending = None
        return events

    def add_edge(
        self,
        from_loc: str,
        action_sig: str,
        to_loc: str,
        box_2d: Optional[list[int]],
        label: str,
    ) -> None:
        if from_loc != to_loc:
            self.edges.setdefault(from_loc, {})[action_sig] = (to_loc, box_2d, label)

    def record_decision(
        self,
        from_loc: str,
        action_sig: str,
        obs: SceneObservation,
        raw_image: Image.Image,
        target_cell: Optional[str] = None,
        target_box_2d: Optional[list[int]] = None,
        target_object_id: Optional[str] = None,
        plan_operator_name: Optional[str] = None,
        spatial_kind: Optional[str] = None,
    ) -> None:
        self.step_count += 1
        bx, by = spatial_bucket(target_box_2d, target_cell)
        s_key: Optional[tuple[str, str, int, int]] = None
        if spatial_kind and bx >= 0:
            s_key = (from_loc, spatial_kind, bx, by)
            if spatial_kind == "click":
                self.explored_spatial.add((from_loc, bx, by))

        self.pending = PendingTransition(
            from_location=from_loc,
            action_sig=action_sig,
            spatial_key=s_key,
            target_cell=target_cell,
            target_box_2d=target_box_2d,
            target_object_id=target_object_id,
            plan_operator_name=plan_operator_name,
            inv_signature_before=self._inv_signature(obs.inventory),
            image_before=raw_image.copy(),
        )

    def mark_last_failed_manual(self) -> Optional[str]:
        if self.pending is None:
            return None
        p = self.pending
        if p.action_sig != "back":
            self.tabu_actions.add((p.from_location, p.action_sig))
            if p.spatial_key is not None:
                self.tabu_spatial.add(p.spatial_key)
        self.replan_count += 1
        op_name = p.plan_operator_name
        self.pending = None
        return op_name

    def peek_done_points_for_image(self, raw_image: Image.Image) -> list[tuple[int, int]]:
        """
        Görüntü VLM'e gitmeden önce `center_dhash` ile hangi sahnede olduğumuzu bulur ve o sahnede
        daha önce tıklanmış `(bx, by)` koordinat kovalarını 0..1000 merkez noktalarına çevirir!
        """
        c_hash = compute_center_dhash(raw_image)
        matched_lid: Optional[str] = None
        best_d = 99
        for lid, node in self.nodes.items():
            if not node.center_hash or node.scene_type == "item_inspect":
                continue
            thresh = 18 if node.scene_type == "room" else 12
            d = hamming_distance(c_hash, node.center_hash)
            if d <= thresh and d < best_d:
                best_d = d
                matched_lid = lid
        if not matched_lid:
            return []
        pts: list[tuple[int, int]] = []
        for lid, bx, by in self.explored_spatial:
            if lid == matched_lid and bx >= 0 and by >= 0:
                pts.append((min(980, bx * 45 + 22), min(820, by * 45 + 22)))
        return pts

    def global_unresolved_obstacles(self) -> dict[str, DetectedObject]:
        out: dict[str, DetectedObject] = {}
        for lid, node in self.nodes.items():
            if node.scene_type == "item_inspect":
                continue
            for oid, obj in node.objects.items():
                key = f"{lid}:{oid}"
                if key in self.resolved_obstacles:
                    continue
                if obj.category in ("obstacle", "minigame_trigger"):
                    out[key] = obj
        return out

    def bfs_navigation_path(
        self, start_loc: str, goal_loc: str
    ) -> Optional[list[tuple[str, str, Optional[list[int]], str]]]:
        if start_loc == goal_loc:
            return []
        if start_loc.startswith("inspect_popup_") and self.last_non_inspect_location:
            sub = self.bfs_navigation_path(self.last_non_inspect_location, goal_loc)
            if sub is not None:
                return [("back", self.last_non_inspect_location, None, "İnceleme penceresini kapat")] + sub

        q: deque[tuple[str, list[tuple[str, str, Optional[list[int]], str]]]] = deque([(start_loc, [])])
        visited = {start_loc}
        while q:
            curr, path = q.popleft()
            for act_sig, (nxt, box_2d, label) in self.edges.get(curr, {}).items():
                if act_sig != "back" and (curr, act_sig) in self.tabu_actions:
                    continue
                step = (act_sig, nxt, box_2d, label)
                if nxt == goal_loc:
                    return path + [step]
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [step]))
        return None

    def find_nearest_frontier(
        self, start_loc: str
    ) -> Optional[tuple[str, DetectedObject, list[tuple[str, str, Optional[list[int]], str]]]]:
        best: Optional[
            tuple[int, float, str, DetectedObject, list[tuple[str, str, Optional[list[int]], str]]]
        ] = None
        priority_order = {
            "exit_portal": 0,
            "pickup": 1,
            "clue": 2,
            "zoom_zone": 3,
            "minigame_trigger": 4,
            "obstacle": 5,
        }
        for lid, node in self.nodes.items():
            if node.scene_type == "item_inspect":
                continue
            path = self.bfs_navigation_path(start_loc, lid)
            if path is None:
                continue
            for obj in node.objects.values():
                if self.is_frontier_explored(lid, obj):
                    continue
                rank = (len(path), priority_order.get(obj.category, 6) - obj.confidence * 0.4)
                if best is None or rank < (best[0], best[1]):
                    best = (rank[0], rank[1], lid, obj, path)
        if best is None:
            return None
        return (best[2], best[3], best[4])
