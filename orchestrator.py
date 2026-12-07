"""
Döngü Korumalı Ana Hibrit Ajan Orkestratörü (orchestrator.py)
Öncelik Sırası (İnsan Kaçış Odası Stratejisi):
  0. Bitiş portalı açıksa bitir (`exit_portal`).
  1. Mini-bulmaca ekranı açıksa klasik A*/BFS çözücüyü çalıştır (`minigame`).
  2. Ekrandaki TÜM doğrudan toplanabilir (`pickup`) eşyaları `box_2d` tam merkezinden topla!
  3. Yüksek güvenli (`cost <= 1.75`) kesin STRIPS eşleşmelerini uygula (örn. `süpürge -> örümcek ağı`, `bıçak -> ip`).
  4. Sahne grafiğindeki incelenmemiş yakın çekim / ipucu / tetikleyici noktaları BFS ile keşfet!
  5. Envanterdeki '+' ikonlu eşyayı (görsel `icon_hash` bazında) YALNIZ 1 KEZ incele (asla döngüye girmez!).
  6. Yakın çekim veya eşya inceleme penceresindeysek hemen `BACK` ile çık.
  7. Tüm açık noktalar bittiyse 2x yakınlaştırmalı çeyrek tarama (`crop_quadrant`) ile gizli nesne ara.
"""

from __future__ import annotations
from pathlib import Path
import pickle
from typing import Optional
from PIL import Image
from perception import (
    ClueBank,
    crop_quadrant,
    draw_action_overlay,
    normalize_detected_object,
    perceive_scene,
)
from planner import GlobalSTRIPSPlanner, STRIPSOperator
from puzzle_pipeline import extract_minigame_spec, solve_extracted_minigame
from schemas import AgentAction, DetectedObject, MinigameExtraction, SceneObservation, ScenePercept
from vlm_client import GeminiVLMClient
from world_memory import WorldMemory


class HybridTrickyDoorsAgent:
    def __init__(
        self,
        vlm_client: Optional[GeminiVLMClient] = None,
        run_dir: Optional[Path] = None,
    ):
        self.vlm_client = vlm_client or GeminiVLMClient()
        self.run_dir = run_dir or Path("runs/latest")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.clue_bank = ClueBank(save_dir=self.run_dir / "clues")
        self.memory = WorldMemory(clue_bank=self.clue_bank)
        self.planner = GlobalSTRIPSPlanner(self.vlm_client)
        self.last_minigame_spec: Optional[MinigameExtraction] = None
        self.last_events: list[str] = []

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.pkl"

    def save_checkpoint(self) -> None:
        data = {
            "version": 5,
            "memory": self.memory,
            "clue_bank": self.clue_bank,
            "blacklisted_ops": self.planner.blacklisted_operators,
            "operators": self.planner.operators,
            "goals": self.planner.goals,
        }
        tmp = self.checkpoint_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(data, f)
        tmp.replace(self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        try:
            with open(self.checkpoint_path, "rb") as f:
                data = pickle.load(f)
            if data.get("version") != 5:
                return False
            self.memory = data["memory"]
            self.clue_bank = data["clue_bank"]
            self.memory.clue_bank = self.clue_bank
            self.planner.blacklisted_operators = data.get("blacklisted_ops", set())
            self.planner.operators = data.get("operators", {})
            self.planner.goals = data.get("goals", set())
            return True
        except Exception:
            return False

    def reset_memory(self) -> None:
        self.clue_bank = ClueBank(save_dir=self.run_dir / "clues")
        self.memory = WorldMemory(clue_bank=self.clue_bank)
        self.planner = GlobalSTRIPSPlanner(self.vlm_client)
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()

    def mark_previous_failed(self) -> None:
        failed_op = self.memory.mark_last_failed_manual()
        if failed_op:
            self.planner.blacklist(failed_op)

    def observe_and_decide(
        self,
        raw_image: Image.Image,
        force_minigame: bool = False,
    ) -> tuple[SceneObservation, AgentAction, Image.Image]:
        shot_path = str(self.run_dir / f"step_{self.memory.step_count + 1:03d}.jpg")
        done_pts = self.memory.peek_done_points_for_image(raw_image)
        obs, _ = perceive_scene(
            raw_image=raw_image,
            vlm_client=self.vlm_client,
            known_locations=self.memory.known_location_summaries,
            known_inventory_names=self.memory.known_inventory_names,
            done_points_norm=done_pts,
            save_path=shot_path,
        )

        pending_op_before = self.memory.pending.plan_operator_name if self.memory.pending else None
        replan_before = self.memory.replan_count
        self.last_events = self.memory.update_from_observation(obs, raw_image)
        if pending_op_before and self.memory.replan_count > replan_before:
            self.planner.blacklist(pending_op_before)

        action = self._select_action(obs, raw_image, force_minigame=force_minigame)
        annotated = draw_action_overlay(raw_image, action)
        annotated.save(self.run_dir / "latest_target.png")
        self.save_checkpoint()
        return obs, action, annotated

    def _select_action(
        self,
        obs: SceneObservation,
        raw_image: Image.Image,
        force_minigame: bool = False,
    ) -> AgentAction:
        loc_id = obs.location_id

        # 0) Bitiş kapısı / portalı
        for obj in obs.objects:
            if obj.category == "exit_portal" and not self.memory.is_click_blocked(loc_id, obj):
                act = AgentAction(
                    action_type="done",
                    target_cell=obj.cell,
                    target_box_2d=obj.box_2d,
                    instruction_tr=f"Bitiş kapısı/portalı hazır! Yeşil nişangahın ortasına ({obj.cell} - {obj.label}) tıkla.",
                    reason_tr="Bölüm çıkış koşulu sağlandı.",
                )
                self.memory.record_decision(
                    loc_id,
                    f"click:{obj.cell}",
                    obs,
                    raw_image,
                    target_cell=obj.cell,
                    target_box_2d=obj.box_2d,
                    spatial_kind="click",
                )
                return act

        # 1) Mini-Bulmaca ekranı
        if force_minigame or obs.scene_type == "minigame":
            spec = extract_minigame_spec(raw_image, self.memory, self.vlm_client)
            self.last_minigame_spec = spec
            act = solve_extracted_minigame(spec)
            self.memory.record_decision(loc_id, "minigame_solve", obs, raw_image, target_cell=act.target_cell)
            return act

        # 2) Ekrandaki TÜM doğrudan toplanabilir ('pickup') nesneleri piksel merkezinden topla!
        for obj in sorted(obs.objects, key=lambda o: -o.confidence):
            if obj.category == "pickup" and not self.memory.is_click_blocked(loc_id, obj):
                act_sig = f"click:{obj.cell}"
                act = AgentAction(
                    action_type="click",
                    target_cell=obj.cell,
                    target_box_2d=obj.box_2d,
                    instruction_tr=f"Yeşil nişangahın tam ortasındaki '{obj.label}' ({obj.cell}) eşyasına tıkla ve al.",
                    reason_tr=f"Doğrudan toplanabilir eşya (güven={obj.confidence:.2f}).",
                )
                self.memory.record_decision(
                    loc_id,
                    act_sig,
                    obs,
                    raw_image,
                    target_cell=obj.cell,
                    target_box_2d=obj.box_2d,
                    target_object_id=obj.id,
                    spatial_kind="click",
                )
                return act

        # 3) Eşya inceleme ('item_inspect') penceresi açıksa: içindeki tıklanabilir alt parçaya tıkla veya hemen kapat!
        if obs.scene_type == "item_inspect":
            for obj in obs.objects:
                if obj.category in ("pickup", "obstacle", "clue") and not self.memory.is_click_blocked(loc_id, obj):
                    act = AgentAction(
                        action_type="click",
                        target_cell=obj.cell,
                        target_box_2d=obj.box_2d,
                        instruction_tr=f"İnceleme penceresindeki '{obj.label}' ({obj.cell}) noktasına tıkla.",
                        reason_tr="İncelenen eşya üzerindeki alt parça / ipucu kontrol ediliyor.",
                    )
                    self.memory.record_decision(
                        loc_id,
                        f"click:{obj.cell}",
                        obs,
                        raw_image,
                        target_cell=obj.cell,
                        target_box_2d=obj.box_2d,
                        spatial_kind="click",
                    )
                    return act
            return self._build_navigation_action(
                obs,
                raw_image,
                "back",
                None,
                reason_tr="Eşya inceleme penceresi kontrol edildi; kapatıp sahneye dönülüyor.",
            )

        # 4) Yüksek Güvenli STRIPS Planı (cost <= 1.75: örn. süpürge->örümcek ağı, bıçak->ip, balta yapımı)
        strict_plan = self.planner.plan_next(self.memory, max_operator_cost=1.75)
        if strict_plan:
            planned_act = self._execute_strips_step(obs, raw_image, strict_plan)
            if planned_act is not None:
                return planned_act

        # 5) Sahne Grafiğinde İncelenmemiş Noktaları Keşfet (BFS Frontier Exploration)
        frontier = self.memory.find_nearest_frontier(loc_id)
        if frontier is not None:
            target_loc, target_obj, nav_path = frontier
            if not nav_path:
                act_sig = f"click:{target_obj.cell}"
                act = AgentAction(
                    action_type="click",
                    target_cell=target_obj.cell,
                    target_box_2d=target_obj.box_2d,
                    instruction_tr=f"Yeşil nişangahla işaretli '{target_obj.label}' ({target_obj.cell}) noktasını incele.",
                    reason_tr=f"BFS Keşif: İncelenmemiş '{target_obj.category}' noktası.",
                )
                self.memory.record_decision(
                    loc_id,
                    act_sig,
                    obs,
                    raw_image,
                    target_cell=target_obj.cell,
                    target_box_2d=target_obj.box_2d,
                    target_object_id=target_obj.id,
                    spatial_kind="click",
                )
                return act
            else:
                first_sig, _, nav_box, nav_label = nav_path[0]
                return self._build_navigation_action(
                    obs,
                    raw_image,
                    first_sig,
                    nav_box,
                    reason_tr=(
                        f"BFS Sahne Navigasyonu: '{target_loc}' sahnesindeki "
                        f"'{target_obj.label}' noktasına gidiliyor ({nav_label})."
                    ),
                )

        # 6) '+' İkonlu Envanter Eşyasını İncele (İkon özeti sayesinde ÖMRÜ BOYUNCA EN FAZLA 1 KEZ!)
        for item in obs.inventory:
            if item.has_plus and item.id not in self.memory.inspected_plus_ids:
                self.memory.inspected_plus_ids.add(item.id)
                act = AgentAction(
                    action_type="inspect_item",
                    item_slot=item.slot,
                    target_cell=item.slot,
                    instruction_tr=f"Envanterdeki '{item.label}' (`{item.slot}`) eşyasına 1 kez tıklayıp içeriğini gör.",
                    reason_tr=f"'+' işaretli '{item.id}' ilk kez inceleniyor (tekrarlanmayacak).",
                )
                self.memory.record_decision(loc_id, f"inspect:{item.id}", obs, raw_image, target_cell=item.slot)
                return act

        # 7) Yakın çekimde ('closeup') BACK ile çıkmadan HEMEN ÖNCE 1 kez Derin Tarama yap:
        # Saman demeti/bebek, köşedeki katlı kağıtlar (altında anahtar saklayan!) gibi nesneleri yakala!
        node = self.memory.nodes[loc_id]
        if obs.scene_type == "closeup":
            if not node.deep_swept and not self.vlm_client.is_mock:
                node.deep_swept = True
                from perception import SCENE_SYSTEM_PROMPT, draw_clean_vlm_input

                done_pts = self.memory.peek_done_points_for_image(raw_image)
                masked_img = draw_clean_vlm_input(raw_image, done_points_norm=done_pts)
                deep = self.vlm_client.ask_structured(
                    prompt=(
                        "Before leaving this closeup, perform a DEEP HIDDEN-OBJECT SWEEP across the LEFT, CENTER, and RIGHT corners! "
                        "List EVERY separate object not marked with purple `DONE`: tied bundles of straw/twigs/cloth, "
                        "folded or blank papers/notes on corners (clicking papers lifts them to reveal hidden keys!), "
                        "books, stands, small metal rings peeking under objects, and sockets!"
                    ),
                    schema_cls=ScenePercept,
                    images=[("Closeup Deep Sweep", masked_img)],
                    use_reasoning=True,
                    system_instruction=SCENE_SYSTEM_PROMPT,
                )
                for extra in deep.objects:
                    norm_o = normalize_detected_object(extra)
                    if not self.memory.is_frontier_explored(loc_id, norm_o):
                        node.objects[norm_o.id] = norm_o
                        act = AgentAction(
                            action_type="click",
                            target_cell=norm_o.cell,
                            target_box_2d=norm_o.box_2d,
                            instruction_tr=(
                                f"[Derin Yakın Çekim Taraması] Yeşil nişangahın ortasındaki '{norm_o.label}' ({norm_o.cell}) nesnesine tıkla."
                            ),
                            reason_tr="Yakın çekimden çıkmadan önce kenardaki/kağıt altındaki nesneler tarandı.",
                        )
                        self.memory.record_decision(
                            loc_id,
                            f"click:{norm_o.cell}",
                            obs,
                            raw_image,
                            target_cell=norm_o.cell,
                            target_box_2d=norm_o.box_2d,
                            target_object_id=norm_o.id,
                            spatial_kind="click",
                        )
                        return act

            return self._build_navigation_action(
                obs,
                raw_image,
                "back",
                None,
                reason_tr="Bu yakın çekimdeki tüm nesneler (derin tarama dahil) tamamlandı; ana sahneye çıkılıyor (BACK).",
            )

        # 8) Tüm odalar gezildikten sonra orta güvenli STRIPS kombinasyonlarını dene (cost <= 2.4)
        relaxed_plan = self.planner.plan_next(self.memory, max_operator_cost=2.4)
        if relaxed_plan:
            planned_act = self._execute_strips_step(obs, raw_image, relaxed_plan)
            if planned_act is not None:
                return planned_act

        # 9) Takılma Sigortası: Ana odada gözden kaçan küçük eşyalar için 2x çeyrek yakınlaştırma taraması!
        node = self.memory.nodes[loc_id]
        if obs.scene_type == "room" and len(node.scanned_quadrants) < 4 and not self.vlm_client.is_mock:
            q_idx = next(i for i in range(4) if i not in node.scanned_quadrants)
            node.scanned_quadrants.add(q_idx)
            q_label, (qx0, qy0, qx1, qy1), zoomed_img = crop_quadrant(raw_image, q_idx)
            sub_percept = self.vlm_client.ask_structured(
                prompt=(
                    f"This is a 2x zoomed quadrant ({q_label}) of '{loc_id}'. "
                    "Find ANY tiny overlooked keys, handles, tools, tokens, cords, or hidden mechanisms! "
                    "Return `box_2d: [ymin, xmin, ymax, xmax]` in 0..1000 relative to THIS cropped image."
                ),
                schema_cls=ScenePercept,
                images=[(f"2x Crop {q_label}", zoomed_img)],
                use_reasoning=False,
            )
            w, h = raw_image.size
            for sub_obj in sub_percept.objects:
                if len(sub_obj.box_2d) == 4:
                    sy1, sx1, sy2, sx2 = sub_obj.box_2d
                    # Çeyrek kutuyu tam ekran 0..1000 koordinatına geri dönüştür!
                    fy1 = int(((qy0 + (sy1 / 1000.0) * (qy1 - qy0)) / h) * 1000)
                    fx1 = int(((qx0 + (sx1 / 1000.0) * (qx1 - qx0)) / w) * 1000)
                    fy2 = int(((qy0 + (sy2 / 1000.0) * (qy1 - qy0)) / h) * 1000)
                    fx2 = int(((qx0 + (sx2 / 1000.0) * (qx1 - qx0)) / w) * 1000)
                    mapped = normalize_detected_object(
                        DetectedObject(
                            id=sub_obj.id,
                            label=sub_obj.label,
                            box_2d=[fy1, fx1, fy2, fx2],
                            category=sub_obj.category,
                            requirement_hint=sub_obj.requirement_hint,
                            confidence=sub_obj.confidence,
                        )
                    )
                    if not self.memory.is_frontier_explored(loc_id, mapped):
                        node.objects[mapped.id] = mapped
                        act = AgentAction(
                            action_type="zoom_scan",
                            target_cell=mapped.cell,
                            target_box_2d=mapped.box_2d,
                            instruction_tr=(
                                f"[Yakın Tarama Buldu!] Yeşil nişangahın ortasındaki '{mapped.label}' ({mapped.cell}) noktasına tıkla."
                            ),
                            reason_tr=f"2x çeyrek taraması ({q_label}) gözden kaçan nesneyi yakaladı.",
                        )
                        self.memory.record_decision(
                            loc_id,
                            f"click:{mapped.cell}",
                            obs,
                            raw_image,
                            target_cell=mapped.cell,
                            target_box_2d=mapped.box_2d,
                            target_object_id=mapped.id,
                            spatial_kind="click",
                        )
                        return act

        return self._build_navigation_action(
            obs,
            raw_image,
            "back",
            None,
            reason_tr="Bu görünüm tamamlandı; üst sahneye çıkılıyor.",
        )

    def _execute_strips_step(
        self,
        obs: SceneObservation,
        raw_image: Image.Image,
        plan: list[STRIPSOperator],
    ) -> Optional[AgentAction]:
        op = plan[0]
        loc_id = obs.location_id
        plan_trace = [f"{i}. {step.name} — {step.explanation_tr}" for i, step in enumerate(plan, 1)]
        vis_slots = {item.id: item.slot for item in obs.inventory}

        for needed_id in op.item_ids:
            if needed_id in self.memory.all_known_inventory and needed_id not in vis_slots:
                scroll_cell = "INV_RIGHT" if obs.has_more_inventory_right else "INV_LEFT"
                act_sig = f"scroll:{scroll_cell}:{needed_id}"
                if (loc_id, act_sig) not in self.memory.tabu_actions:
                    act = AgentAction(
                        action_type="scroll_inventory",
                        target_cell=scroll_cell,
                        instruction_tr=f"'{needed_id}' eşyasını görmek için `{scroll_cell}` okuna tıkla.",
                        reason_tr=f"STRIPS planı '{needed_id}' eşyasına ihtiyaç duyuyor.",
                        active_plan=plan_trace,
                    )
                    self.memory.record_decision(loc_id, act_sig, obs, raw_image, target_cell=scroll_cell)
                    return act

        if op.action_type in ("combine", "disassemble") and len(op.item_ids) >= 2:
            if all(iid in vis_slots for iid in op.item_ids):
                slots = [vis_slots[iid] for iid in op.item_ids]
                act_sig = f"{op.action_type}:{'+'.join(sorted(op.item_ids))}"
                if ("GLOBAL", act_sig) not in self.memory.tabu_actions:
                    verb = "birleştir" if op.action_type == "combine" else "üzerinde kullanarak kes/ayır"
                    act = AgentAction(
                        action_type="combine",
                        item_slot=slots[0],
                        secondary_slots=slots[1:],
                        target_cell=slots[0],
                        instruction_tr=(
                            f"Envanterde `{slots[0]}` ({op.item_ids[0]}) eşyasını aç ve "
                            f"`{', '.join(slots[1:])}` ({', '.join(op.item_ids[1:])}) ile {verb}."
                        ),
                        reason_tr=f"STRIPS Planı: {op.explanation_tr}",
                        active_plan=plan_trace,
                    )
                    self.memory.record_decision(
                        "GLOBAL", act_sig, obs, raw_image, target_cell=slots[0], plan_operator_name=op.name
                    )
                    return act

        if op.action_type == "use_item" and op.item_ids and op.target_location_id and op.target_object_id:
            target_loc = op.target_location_id
            target_obj_id = op.target_object_id
            sig_items = "+".join(op.item_ids)

            if target_loc == loc_id:
                target_obj = self.memory.nodes[loc_id].objects.get(target_obj_id)
                slots = [vis_slots[iid] for iid in op.item_ids if iid in vis_slots]
                if (
                    target_obj
                    and len(slots) == len(op.item_ids)
                    and not self.memory.is_use_blocked(loc_id, sig_items, target_obj)
                ):
                    act_sig = f"use:{sig_items}->{target_obj.cell}"
                    if len(slots) == 1:
                        instr = (
                            f"Envanterden `{slots[0]}` ({op.item_ids[0]}) seç -> "
                            f"yeşil nişangahın ortasındaki '{target_obj.label}' ({target_obj.cell}) üzerine tıkla."
                        )
                    else:
                        pairs = ", ".join(f"{s} ({iid})" for s, iid in zip(slots, op.item_ids))
                        instr = (
                            f"Envanterdeki [{pairs}] eşyalarını sırayla seçip "
                            f"yeşil nişangahın ortasındaki '{target_obj.label}' ({target_obj.cell}) üzerine tak!"
                        )
                    act = AgentAction(
                        action_type="use_item",
                        item_slot=slots[0],
                        secondary_slots=slots[1:],
                        target_cell=target_obj.cell,
                        target_box_2d=target_obj.box_2d,
                        instruction_tr=instr,
                        reason_tr=f"STRIPS Planı: {op.explanation_tr}",
                        active_plan=plan_trace,
                    )
                    self.memory.record_decision(
                        loc_id,
                        act_sig,
                        obs,
                        raw_image,
                        target_cell=target_obj.cell,
                        target_box_2d=target_obj.box_2d,
                        target_object_id=target_obj.id,
                        plan_operator_name=op.name,
                        spatial_kind=f"use:{sig_items}",
                    )
                    return act
            elif target_loc in self.memory.nodes:
                nav_path = self.memory.bfs_navigation_path(loc_id, target_loc)
                if nav_path:
                    first_sig, _, nav_box, nav_label = nav_path[0]
                    return self._build_navigation_action(
                        obs,
                        raw_image,
                        first_sig,
                        nav_box,
                        reason_tr=f"Çapraz-Sahne STRIPS Planı: '{target_loc}' sahnesine gidiliyor ({op.explanation_tr} | {nav_label}).",
                        active_plan=plan_trace,
                    )
        return None

    def _build_navigation_action(
        self,
        obs: SceneObservation,
        raw_image: Image.Image,
        act_sig: str,
        nav_box_2d: Optional[list[int]],
        reason_tr: str,
        active_plan: Optional[list[str]] = None,
    ) -> AgentAction:
        loc_id = obs.location_id
        if act_sig == "back":
            back_cell = obs.back_cell or "BACK"
            act = AgentAction(
                action_type="back",
                target_cell=back_cell,
                instruction_tr=f"Sağ alttaki yuvarlak Geri okuna (`{back_cell}`) veya pencere dışına tıklayarak geri çık.",
                reason_tr=reason_tr,
                active_plan=active_plan or [],
            )
            self.memory.record_decision(loc_id, "back", obs, raw_image, target_cell=back_cell)
            return act

        cell = act_sig.replace("click:", "")
        act = AgentAction(
            action_type="click",
            target_cell=cell,
            target_box_2d=nav_box_2d,
            instruction_tr=f"Diğer mekana/yakın çekime geçmek için yeşil nişangaha (`{cell}`) tıkla.",
            reason_tr=reason_tr,
            active_plan=active_plan or [],
        )
        self.memory.record_decision(
            loc_id, act_sig, obs, raw_image, target_cell=cell, target_box_2d=nav_box_2d
        )
        return act
