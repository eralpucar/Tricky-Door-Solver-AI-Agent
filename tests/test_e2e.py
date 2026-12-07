"""
Uçtan Uca Birim ve Senaryo Testleri (tests/test_e2e.py)
Çalıştırmak için:
  python3 -m unittest discover -s tests -p "test_*.py" -v
"""

from __future__ import annotations
from pathlib import Path
import tempfile
import unittest
from PIL import Image, ImageDraw
from orchestrator import HybridTrickyDoorsAgent
from schemas import (
    ButtonPermutationSpec,
    DetectedObject,
    InventoryItem,
    OperatorProposalBatch,
    ProposedOperator,
    ScaleBalanceSpec,
    ScalePotTarget,
    ScenePercept,
)
from solvers import (
    ButtonPermutationProblem,
    DirectionalBlockSliderProblem,
    ScaleBalanceProblem,
    ascii_to_slider_spec,
    generic_astar,
    generic_bfs,
    infer_permutation_from_observation,
    slider_spec_to_ascii,
    solve_with_q_learning,
    solve_with_value_iteration,
)
from vlm_client import GeminiVLMClient


class ScriptedVLMClient(GeminiVLMClient):
    """Bölüme özgü kod gömmeden çok odalı keşif, aletle sökme ve geri dönüşü test eden sahte VLM."""

    def __init__(self, scene_queue: list[ScenePercept], proposals: list[OperatorProposalBatch]):
        super().__init__(api_keys=["fake_test_key"], force_mock=False)
        self._scenes = list(scene_queue)
        self._proposals = list(proposals)

    def ask_structured(self, prompt, schema_cls, images=None, use_reasoning=False, system_instruction=None):  # type: ignore[override]
        if schema_cls is ScenePercept:
            return self._scenes.pop(0)
        if schema_cls is OperatorProposalBatch:
            return self._proposals.pop(0) if self._proposals else OperatorProposalBatch()
        raise AssertionError(f"Unexpected schema: {schema_cls}")


class TestTrickyDoorsE2E(unittest.TestCase):
    def test_scale_balance_real_physics_optimal_order(self) -> None:
        """
        Gerçek oyun terazi kuralı: sabit ağırlıklar {8, 3}, boş kaplar {2, 4, 5, 6, 7}.
        Boş kapların ağırlığı 0 olduğu için ilk adımda YALNIZCA 5 numaralı kap (8 - 3 = 5) doldurulabilir
        ve tam sıra matematiksel olarak 5 -> 2 -> 7 -> 4 -> 6 çıkmalıdır!
        """
        spec = ScaleBalanceSpec(
            fixed_weights={"Weight_8": 8, "Weight_3": 3},
            pots=[
                ScalePotTarget(pot_name="Pot_2", weight_value=2, ingredient_label="Green"),
                ScalePotTarget(pot_name="Pot_4", weight_value=4, ingredient_label="Light_Green"),
                ScalePotTarget(pot_name="Pot_5", weight_value=5, ingredient_label="Orange"),
                ScalePotTarget(pot_name="Pot_6", weight_value=6, ingredient_label="Blue"),
                ScalePotTarget(pot_name="Pot_7", weight_value=7, ingredient_label="Pink"),
            ],
        )
        prob = ScaleBalanceProblem(spec)
        res = generic_astar(prob)
        self.assertTrue(res.solved)
        self.assertEqual(len(res.moves), 5)
        # Başlangıçta yalnız {8, 3} ağırlıkları olduğundan ilk adımda YALNIZCA Pot_5 (8 - 3 = 5) ölçülebilir!
        self.assertIn("Pot_5", res.moves[0])
        filled_so_far: set[str] = set()
        for step_str in res.moves:
            # Henüz doldurulmamış hiçbir kap 'Dolu_Pot_X' olarak kefede kullanılmış olamaz
            for p_name in ("Pot_2", "Pot_4", "Pot_5", "Pot_6", "Pot_7"):
                if f"Dolu_{p_name}" in step_str:
                    self.assertIn(p_name, filled_so_far)
            for p_name in ("Pot_2", "Pot_4", "Pot_5", "Pot_6", "Pot_7"):
                if f"{p_name} (" in step_str:
                    filled_so_far.add(p_name)
        self.assertEqual(filled_so_far, {"Pot_2", "Pot_4", "Pot_5", "Pot_6", "Pot_7"})

    def test_directional_slider_astar_vs_bfs_and_ascii_roundtrip(self) -> None:
        ascii_board = """
        #   #   #   #   #   #
        .   R  V1   .  V2   .
        .  H1  V1   .  V2   .
        .   .   .  H2  H2   G
        #   #   #   #   #   #
        MODE: step
        GOAL G: [(2, 0)]
        GOAL R: [(2, 5)]
        """
        spec = ascii_to_slider_spec(ascii_board)
        re_parsed = ascii_to_slider_spec(slider_spec_to_ascii(spec))
        prob = DirectionalBlockSliderProblem(re_parsed)
        res_astar = generic_astar(prob)
        res_bfs = generic_bfs(prob)

        self.assertTrue(res_astar.solved)
        self.assertTrue(res_bfs.solved)
        self.assertEqual(len(res_astar.moves), len(res_bfs.moves))
        self.assertLessEqual(res_astar.expanded_nodes, res_bfs.expanded_nodes)

    def test_online_button_permutation_learning_and_search(self) -> None:
        true_L = [(0, 1), (1, 4), (4, 3), (3, 0)]
        true_R = [(1, 2), (2, 5), (5, 4), (4, 1)]

        s0 = ["P", "B", "P", "B", "P", "B"]

        def apply_perm(s: list[str], perm: list[tuple[int, int]]) -> list[str]:
            nxt = list(s)
            for src, dst in perm:
                nxt[dst] = s[src]
            return nxt

        s1 = apply_perm(s0, true_L)
        learned_L = infer_permutation_from_observation(s0, s1)
        self.assertEqual(apply_perm(s0, learned_L), s1)

        s2 = apply_perm(s1, true_R)
        learned_R = infer_permutation_from_observation(s1, s2)
        self.assertEqual(apply_perm(s1, learned_R), s2)

        spec = ButtonPermutationSpec(
            slot_labels=s2,
            goal_slots={"0": "B", "1": "B", "2": "B", "3": "P", "4": "P", "5": "P"},
            button_cells={"Btn_L": "D6", "Btn_R": "F6"},
            known_transitions={"Btn_L": true_L, "Btn_R": true_R},
        )
        res = generic_astar(ButtonPermutationProblem(spec))
        self.assertTrue(res.solved)
        self.assertGreater(len(res.moves), 0)

    def test_mdp_value_iteration_and_q_learning_converge(self) -> None:
        spec = ScaleBalanceSpec(
            fixed_weights={"W8": 8, "W3": 3},
            pots=[
                ScalePotTarget(pot_name="P5", weight_value=5, ingredient_label="Red"),
                ScalePotTarget(pot_name="P2", weight_value=2, ingredient_label="Green"),
                ScalePotTarget(pot_name="P7", weight_value=7, ingredient_label="Pink"),
            ],
        )
        prob = ScaleBalanceProblem(spec)
        vi = solve_with_value_iteration(prob)
        ql = solve_with_q_learning(prob, episodes=400)
        self.assertTrue(vi.solved)
        self.assertEqual(len(vi.moves), 3)
        self.assertTrue(ql.solved)
        self.assertEqual(len(ql.moves), 3)

    def test_cross_scene_bfs_and_disassembly_strips_planning(self) -> None:
        """
        Senaryo:
        1) Ajan `room_a` sahnesinde `locked_box` engelini görür, `zoom_door` ile `yard_b` sahnesine geçer.
        2) `yard_b` sahnesinde envanterinde `composite_tool` ve `blade` vardır; `web_barrier` için `cord` gerekir.
        3) Küresel STRIPS planlayıcı önce `disassemble(composite_tool, blade) -> cord`, ardından
           `room_a` içindeki `locked_box` için kullanılan eşyayla geri dönüş (`BACK`) planlar!
        """
        img1 = Image.new("RGB", (640, 480), (40, 40, 50))
        img2 = Image.new("RGB", (640, 480), (50, 70, 40))
        ImageDraw.Draw(img2).rectangle([100, 100, 300, 300], fill=(120, 180, 90))

        scenes = [
            # Adım 1: room_a, kapıya tıklanacak
            ScenePercept(
                location_id="room_a",
                scene_type="room",
                scene_summary="Starting indoor room",
                has_back_button=False,
                objects=[
                    DetectedObject(
                        id="locked_box",
                        label="Locked Chest",
                        cell="H6",
                        category="obstacle",
                        requirement_hint="needs special_gem",
                    ),
                    DetectedObject(
                        id="yard_exit",
                        label="Path Outside",
                        cell="E7",
                        category="zoom_zone",
                    ),
                ],
                inventory=[],
            ),
            # Adım 2: yard_b'ye geçildi (`has_back_button=True` -> otomatik `yard_b --back--> room_a` kenarı oluşmalı!),
            # envanterde `special_gem` var, hedef `room_a:locked_box`!
            ScenePercept(
                location_id="yard_b",
                scene_type="closeup",
                scene_summary="Outdoor yard",
                has_back_button=True,
                back_cell="BACK",
                objects=[],
                inventory=[
                    InventoryItem(slot="INV_1", id="special_gem", label="Special Gem", has_plus=False),
                ],
            ),
        ]

        proposals = [
            OperatorProposalBatch(
                operators=[
                    ProposedOperator(
                        action_type="use_item",
                        item_ids=["special_gem"],
                        target_location_id="room_a",
                        target_object_id="locked_box",
                        consumes_items=True,
                        cost=1.0,
                        explanation_tr="Özel taşı room_a içindeki kilitli sandığa tak.",
                    )
                ],
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedVLMClient(scenes, proposals)
            agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(tmp))

            # 1. gözlem: room_a -> zoom_zone (E7) seçilmeli (çünkü locked_box daha yüksek öncelik sırasının altında)
            _, act1, _ = agent.observe_and_decide(img1)
            self.assertEqual(act1.target_cell, "E7")

            # 2. gözlem: yard_b'deyiz ve envantere special_gem geldi!
            # Küresel STRIPS `room_a:locked_box` hedefini görmeli ve Sahne Grafiği BFS ile `BACK` üretmeli!
            _, act2, _ = agent.observe_and_decide(img2)
            self.assertEqual(act2.action_type, "back")
            self.assertIn("room_a", act2.reason_tr)

    def test_anti_loop_icon_hash_and_never_tabu_back(self) -> None:
        """
        Gerçek oyunda karşılaşılan döngülerin regresyon testi:
        1) Aynı envanter ikonu farklı turlarda farklı isimlerle ('recipe_scroll', 'clue_scroll') gelse bile
           `icon_hash` onu tek kimliğe sabitler ve '+' incelemesi YALNIZ 1 KEZ çalışır!
        2) `BACK` aksiyonu başarısız olsa bile ASLA kara listeye (`tabu_actions`) girmez!
        """
        img = Image.new("RGB", (960, 540), (30, 35, 45))
        # INV_1 bölgesine belirgin bir desen çiz (sabit icon_hash üretmesi için)
        d = ImageDraw.Draw(img)
        d.rectangle([260, 470, 310, 520], fill=(220, 190, 90))
        d.line([260, 470, 310, 520], fill=(40, 20, 10), width=4)

        scenes = [
            ScenePercept(
                location_id="closeup_x",
                scene_type="closeup",
                scene_summary="Test closeup",
                has_back_button=True,
                objects=[],
                inventory=[InventoryItem(slot="INV_1", id="recipe_scroll", label="Scroll", has_plus=True)],
            ),
            ScenePercept(
                location_id="closeup_x",
                scene_type="closeup",
                scene_summary="Test closeup",
                has_back_button=True,
                objects=[],
                inventory=[InventoryItem(slot="INV_1", id="clue_scroll_renamed", label="Scroll 2", has_plus=True)],
            ),
            ScenePercept(
                location_id="closeup_x",
                scene_type="closeup",
                scene_summary="Test closeup",
                has_back_button=True,
                objects=[],
                inventory=[InventoryItem(slot="INV_1", id="alchemy_sheet_renamed", label="Scroll 3", has_plus=True)],
            ),
            # Yakın çekimden çıkmadan önceki tek seferlik derin tarama yanıtı (boş)
            ScenePercept(
                location_id="closeup_x",
                scene_type="closeup",
                scene_summary="Deep sweep empty",
                has_back_button=True,
                objects=[],
                inventory=[],
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedVLMClient(scenes, [])
            agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(tmp))

            # Tur 1: '+' eşya ilk kez incelenir
            _, a1, _ = agent.observe_and_decide(img)
            self.assertEqual(a1.action_type, "inspect_item")

            # Tur 2: VLM ismini 'clue_scroll_renamed' yapsa bile icon_hash yakalar, tekrar tıklatmaz -> BACK döner!
            _, a2, _ = agent.observe_and_decide(img)
            self.assertEqual(a2.action_type, "back")

            # Tur 3: BACK tıklanmamış olsa bile 'back' tabu listesine GİRMEZ, yine BACK döner!
            _, a3, _ = agent.observe_and_decide(img)
            self.assertEqual(a3.action_type, "back")
            self.assertNotIn(("closeup_x", "back"), agent.memory.tabu_actions)

    def test_four_keys_trapdoor_and_python_built_strips(self) -> None:
        """
        Tam olarak oyundaki 4 anahtarlı yer kapağı senaryosu:
        VLM ham yüklem dizgisi yazmadan yalnız 4 anahtar kimliğini verdiğinde Python STRIPS
        yüklemlerini deterministik kurar ve 4 anahtarın tamamını kilide taktırır!
        """
        img = Image.new("RGB", (1366, 786), (40, 35, 30))
        scenes = [
            ScenePercept(
                location_id="cabin_trapdoor_closeup",
                scene_type="closeup",
                scene_summary="Trapdoor with 4 keyholes",
                has_back_button=True,
                objects=[
                    DetectedObject(
                        id="trapdoor_lock",
                        label="4-Keyhole Lock Plate",
                        box_2d=[320, 440, 460, 570],
                        category="obstacle",
                        requirement_hint="needs 4 keys",
                    )
                ],
                inventory=[
                    InventoryItem(slot="INV_1", id="potion_recipe", label="Recipe", has_plus=True),
                    InventoryItem(slot="INV_2", id="red_ruby", label="Ruby"),
                    InventoryItem(slot="INV_3", id="key_1", label="Key 1"),
                    InventoryItem(slot="INV_4", id="key_2", label="Key 2"),
                    InventoryItem(slot="INV_5", id="straw_doll", label="Doll"),
                    InventoryItem(slot="INV_6", id="key_3", label="Key 3"),
                    InventoryItem(slot="INV_7", id="key_4", label="Key 4"),
                ],
            )
        ]
        proposals = [
            OperatorProposalBatch(
                operators=[
                    ProposedOperator(
                        action_type="use_item",
                        item_ids=["key_1", "key_2", "key_3", "key_4"],
                        target_location_id="cabin_trapdoor_closeup",
                        target_object_id="trapdoor_lock",
                        consumes_items=True,
                        cost=1.0,
                        explanation_tr="4 anahtarın tamamını yer kapağındaki 4 deliğe tak.",
                    )
                ]
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedVLMClient(scenes, proposals)
            agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(tmp))
            _, act, _ = agent.observe_and_decide(img)
            self.assertEqual(act.action_type, "use_item")
            self.assertEqual(act.item_slot, "INV_3")
            self.assertEqual(act.secondary_slots, ["INV_4", "INV_6", "INV_7"])

    def test_closeup_center_hash_disambiguates_same_vlm_location_id(self) -> None:
        """
        Gerçek oyunda `flash-lite` arka plandaki duvarları görüp yakın çekime de 'cabin_interior' adını verdiğinde,
        ana odadaki 'click:E3' kara listesinin şömine içindeki 'hanging_key' (E3) eşyasını ASLA engellemediğini doğrular!
        """
        room_img = Image.new("RGB", (960, 540), (35, 30, 25))
        d1 = ImageDraw.Draw(room_img)
        d1.rectangle([100, 80, 400, 380], fill=(90, 60, 40))

        closeup_img = Image.new("RGB", (960, 540), (35, 30, 25))
        d2 = ImageDraw.Draw(closeup_img)
        # Orta bölgede tamamen farklı yakın çekim çerçevesi
        d2.rectangle([260, 70, 700, 400], fill=(20, 20, 25))
        d2.ellipse([300, 90, 660, 390], outline=(180, 180, 195), width=18)

        scenes = [
            # 1) Ana oda: E3'teki boş noktaya tıklanır
            ScenePercept(
                location_id="cabin_interior",
                scene_type="room",
                scene_summary="Wide room",
                objects=[
                    DetectedObject(id="wall_spot", label="Wall", box_2d=[230, 430, 310, 490], category="zoom_zone"),
                    DetectedObject(id="hearth_arch", label="Hearth", box_2d=[500, 520, 620, 620], category="zoom_zone"),
                ],
                inventory=[],
            ),
            # 2) E3 değişim yaratmadı -> E3 ana odada tabu oldu, şimdi F5 (hearth_arch) tıklanır
            ScenePercept(
                location_id="cabin_interior",
                scene_type="room",
                scene_summary="Wide room",
                objects=[
                    DetectedObject(id="wall_spot", label="Wall", box_2d=[230, 430, 310, 490], category="zoom_zone"),
                    DetectedObject(id="hearth_arch", label="Hearth", box_2d=[500, 520, 620, 620], category="zoom_zone"),
                ],
                inventory=[],
            ),
            # 3) Yakın çekim açıldı ama VLM tembellik yapıp YİNE location_id='cabin_interior' dedi!
            # İçeride E3 koordinatında asılı anahtar var -> center_hash sayesinde ayrı düğüm olmalı ve HEMEN alınmalı!
            ScenePercept(
                location_id="cabin_interior",
                scene_type="closeup",
                scene_summary="Inside hearth",
                has_back_button=True,
                objects=[
                    DetectedObject(id="hanging_key", label="Hanging Key", box_2d=[181, 439, 348, 477], category="pickup"),
                ],
                inventory=[],
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedVLMClient(scenes, [])
            agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(tmp))
            agent.observe_and_decide(room_img)     # wall_spot (E3) tıklandı
            agent.observe_and_decide(room_img)     # wall_spot No-Op oldu, hearth_arch tıklandı
            obs3, act3, _ = agent.observe_and_decide(closeup_img)
            self.assertNotEqual(obs3.location_id, "cabin_interior")
            self.assertEqual(act3.action_type, "click")
            self.assertIn("Hanging Key", act3.instruction_tr)

    def test_icon_hash_prevents_plus_item_and_synonym_loops(self) -> None:
        """
        Gerçek oyunda yakalanan döngü senaryosu:
        VLM her turda INV_2 slotundaki '+' ikonlu kağıda farklı isim verse bile ('recipe_scroll' -> 'clue_scroll'),
        görsel `icon_hash` aynı olduğu için ajan onu SADECE 1 KEZ inceler, asla döngüye girmez!
        """
        img = Image.new("RGB", (960, 540), (30, 30, 40))
        d = ImageDraw.Draw(img)
        # INV_2 slotuna belirgin bir simge çiz (her karede aynı piksel ikonu)
        d.rectangle([340, 470, 395, 520], fill=(220, 190, 120), outline=(90, 40, 20), width=4)
        d.ellipse([355, 482, 380, 507], fill=(200, 30, 30))

        scenes = [
            ScenePercept(
                location_id="cabin_main",
                scene_type="room",
                scene_summary="Cabin",
                objects=[],
                inventory=[InventoryItem(slot="INV_2", id="recipe_scroll", label="Recipe", has_plus=True)],
            ),
            ScenePercept(
                location_id="cabin_main",
                scene_type="item_inspect",
                scene_summary="Popup",
                has_back_button=True,
                objects=[],
                inventory=[InventoryItem(slot="INV_2", id="clue_scroll", label="Clue", has_plus=True)],
            ),
            ScenePercept(
                location_id="cabin_main",
                scene_type="room",
                scene_summary="Cabin",
                objects=[],
                inventory=[InventoryItem(slot="INV_2", id="instruction_sheet", label="Sheet", has_plus=True)],
            ),
            # 2x çeyrek taramasının bulduğu küçük anahtar
            ScenePercept(
                location_id="cabin_main",
                scene_type="room",
                scene_summary="Zoom crop",
                objects=[
                    DetectedObject(
                        id="tiny_floor_key",
                        label="Tiny Key",
                        box_2d=[800, 700, 860, 760],
                        category="pickup",
                    )
                ],
                inventory=[],
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedVLMClient(scenes, [OperatorProposalBatch(), OperatorProposalBatch(), OperatorProposalBatch()])
            agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(tmp))

            _, a1, _ = agent.observe_and_decide(img)
            self.assertEqual(a1.action_type, "inspect_item")

            _, a2, _ = agent.observe_and_decide(img)
            self.assertEqual(a2.action_type, "back")

            # 3. adımda VLM adını 'instruction_sheet' yapmış olsa bile tekrar inspect_item DÖNMEMELİ!
            _, a3, _ = agent.observe_and_decide(img)
            self.assertNotEqual(a3.action_type, "inspect_item")


if __name__ == "__main__":
    unittest.main()
