"""
Streamlit Canlı Sınıf Demosu Kokpiti (app.py)
Çalıştırmak için:
  .venv/bin/streamlit run app.py
"""

from __future__ import annotations
from pathlib import Path
from PIL import Image
import streamlit as st
from benchmarks import run_all_benchmarks
from orchestrator import HybridTrickyDoorsAgent
from perception import auto_detect_game_window, capture_game_window, parse_game_region
from puzzle_pipeline import solve_extracted_minigame
from schemas import (
    ButtonPermutationSpec,
    MinigameExtraction,
    ScaleBalanceSpec,
)
from solvers import ascii_to_slider_spec, infer_permutation_from_observation, slider_spec_to_ascii
from vlm_client import GeminiVLMClient

st.set_page_config(page_title="BLG521E Tricky Doors Hybrid AI", layout="wide")
st.title("🚪 BLG521E — Tricky Doors Zero-Shot Hybrid AI Solver")

with st.sidebar:
    st.header("⚙️ Kokpit Ayarları")
    mock_mode = st.toggle("Çevrimdışı Mock Modu", value=False)
    if "region_txt" not in st.session_state:
        reg_def = parse_game_region()
        st.session_state["region_txt"] = f"{reg_def['left']},{reg_def['top']},{reg_def['width']},{reg_def['height']}"
    if st.button("🔍 Oyun Penceresini Otomatik Bul", use_container_width=True):
        found = auto_detect_game_window()
        if found:
            st.session_state["region_txt"] = f"{found['left']},{found['top']},{found['width']},{found['height']}"
            st.success(f"Bulundu: {st.session_state['region_txt']}")
        else:
            st.warning("'Tricky Doors' penceresi algılanamadı.")
    region_txt = st.text_input("Oyun Penceresi (left,top,width,height)", key="region_txt")
    if st.button("🔄 Ajan Hafızasını Sıfırla", use_container_width=True):
        for k in ("agent", "last_obs", "last_action", "last_vis", "last_raw"):
            st.session_state.pop(k, None)
        st.rerun()

if "agent" not in st.session_state or st.session_state.get("mock_flag") != mock_mode:
    st.session_state["agent"] = HybridTrickyDoorsAgent(
        vlm_client=GeminiVLMClient(force_mock=mock_mode),
        run_dir=Path("runs/streamlit_session"),
    )
    st.session_state["mock_flag"] = mock_mode

agent: HybridTrickyDoorsAgent = st.session_state["agent"]
if agent.vlm_client.is_mock:
    st.info("ℹ️ Şu an **Mock Modu** açık. Gerçek oyun için `.env` dosyasına `GEMINI_API_KEYS` ekleyin.")

tab_live, tab_puzzle, tab_bench = st.tabs(
    [
        "🎮 Canlı Oyun & Sahne Grafiği",
        "🧩 Mini-Bulmaca Stüdyosu (A* / BFS / Online Öğrenme)",
        "📊 Algoritma Karşılaştırma Tablosu (BFS vs DFS vs A* vs MDP/RL)",
    ]
)

with tab_live:
    col_img, col_info = st.columns([1.15, 1.0])

    with col_img:
        b1, b2, b3 = st.columns(3)
        grab_btn = b1.button("📸 Pencereyi Yakala & Karar Ver", type="primary", use_container_width=True)
        fail_btn = b2.button("❌ İşe Yaramadı (Kara Liste + Replan)", use_container_width=True)
        force_puz_btn = b3.button("🧩 Mini-Bulmaca Olarak Çöz", use_container_width=True)
        uploaded = st.file_uploader("Veya Ekran Görüntüsü Yükle (.png/.jpg)", type=["png", "jpg", "jpeg"])

        raw_img = None
        force_puz = False
        if fail_btn:
            agent.mark_previous_failed()
            raw_img = capture_game_window(parse_game_region(region_txt))
        elif grab_btn:
            raw_img = capture_game_window(parse_game_region(region_txt))
        elif force_puz_btn:
            force_puz = True
            raw_img = st.session_state.get("last_raw") or capture_game_window(parse_game_region(region_txt))
        elif uploaded is not None and st.button("🧠 Yüklenen Görseli İşle", use_container_width=True):
            raw_img = Image.open(uploaded).convert("RGB")

        if raw_img is not None:
            obs, action, vis = agent.observe_and_decide(raw_img, force_minigame=force_puz)
            st.session_state["last_raw"] = raw_img
            st.session_state["last_obs"] = obs
            st.session_state["last_action"] = action
            st.session_state["last_vis"] = vis

        if "last_vis" in st.session_state:
            st.image(
                st.session_state["last_vis"],
                caption="Sarı: 10x8 Set-of-Mark Izgarası | Turuncu: Seçilecek Envanter | Yeşil: Tıklanacak Hedef",
                use_container_width=True,
            )

    with col_info:
        if "last_action" in st.session_state:
            act = st.session_state["last_action"]
            obs = st.session_state["last_obs"]
            st.success(f"### 👉 ŞİMDİ YAP (`{act.action_type.upper()}`)\n\n{act.instruction_tr}")
            st.caption(f"**AI Gerekçesi:** {act.reason_tr}")
            if agent.last_events:
                st.write("**🔄 Kapalı-Çevrim İzleme:**", " | ".join(agent.last_events))
            if act.active_plan:
                st.markdown("**📋 Aktif Çapraz-Sahne STRIPS Planı ($h_{\\max}$ A\*):**")
                for line in act.active_plan:
                    st.write(line)
            if act.solver_stats:
                st.json(act.solver_stats)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Adım", agent.memory.step_count)
        c2.metric("Sahne Düğümü", len(agent.memory.nodes))
        c3.metric("İpucu Görseli", len(agent.clue_bank.records))
        c4.metric("Tabu / Replan", f"{len(agent.memory.tabu_actions)} / {agent.memory.replan_count}")

        with st.expander("🗺️ Küresel Sahne Grafiği & Açık Engeller", expanded=True):
            for lid, node in agent.memory.nodes.items():
                st.write(f"- **`{lid}`** ({node.scene_type}, ziyaret={node.visit_count}): {node.summary}")
            st.write("**Çözülmemiş Küresel Engeller:**", list(agent.memory.global_unresolved_obstacles().keys()))

        with st.expander("🖼️ Görsel İpucu Bankası (ClueBank)", expanded=False):
            st.write("**Metin Notları:**", agent.clue_bank.text_notes)
            for rec in agent.clue_bank.records:
                st.image(rec.image, caption=f"{rec.location_id}: {rec.notes}", width=320)

with tab_puzzle:
    st.subheader("Yarı-Otomatik Doğrulamalı Klasik Arama Stüdyosu")
    p_mode = st.selectbox(
        "Bulmaca Ailesi:",
        [
            "Terazi & İksir Dengesi (ScaleBalance A*)",
            "2B Yön Kısıtlı Blok & Mücevher Kaydırma (ASCII A*)",
            "Buton Permütasyon & Online Geçiş Öğrenici (BFS / A*)",
        ],
    )

    if p_mode.startswith("Terazi"):
        default_scale = ScaleBalanceSpec.model_validate(
            {
                "fixed_weights": {"Weight_8": 8, "Weight_3": 3},
                "pots": [
                    {"pot_name": "Pot_2", "weight_value": 2, "ingredient_label": "Koyu Yeşil"},
                    {"pot_name": "Pot_4", "weight_value": 4, "ingredient_label": "Açık Yeşil"},
                    {"pot_name": "Pot_5", "weight_value": 5, "ingredient_label": "Turuncu/Kırmızı"},
                    {"pot_name": "Pot_6", "weight_value": 6, "ingredient_label": "Mavi"},
                    {"pot_name": "Pot_7", "weight_value": 7, "ingredient_label": "Pembe"},
                ],
            }
        )
        if agent.last_minigame_spec and agent.last_minigame_spec.scale:
            default_scale = agent.last_minigame_spec.scale
        raw_txt = st.text_area("Terazi Şeması (JSON):", value=default_scale.model_dump_json(indent=2), height=240)
        if st.button("⚖️ A* ile Optimal Tartım Sırasını Bul", type="primary"):
            spec_obj = MinigameExtraction(
                puzzle_family="scale_balance",
                summary_tr="Terazi dengeleme problemi",
                scale=ScaleBalanceSpec.model_validate_json(raw_txt),
            )
            res_act = solve_extracted_minigame(spec_obj)
            st.success(res_act.instruction_tr)
            st.json(res_act.solver_stats)

    elif p_mode.startswith("2B Yön"):
        default_ascii = (
            "  #   #   #   #   #   #\n"
            "  .   .  V1   .   R   .\n"
            "  .   .  V1  H1  H1   .\n"
            "  .   G   .   .   .   .\n"
            "  #   #   #   #   #   #\n"
            "MODE: step\n"
            "GOAL G: [(2, 0)]\n"
            "GOAL R: [(2, 5)]"
        )
        if agent.last_minigame_spec and agent.last_minigame_spec.slider:
            default_ascii = slider_spec_to_ascii(agent.last_minigame_spec.slider)
        ascii_txt = st.text_area(
            "Düzenlenebilir ASCII Izgara (`#`=duvar, `.`=boş, `H*`=yatay blok, `V*`=dikey blok, diğerleri=4 yönlü taş):",
            value=default_ascii,
            height=220,
        )
        if st.button("🧱 A* (Manhattan Heuristic) ile En Kısa Kaydırmayı Bul", type="primary"):
            s_spec = ascii_to_slider_spec(ascii_txt)
            res_act = solve_extracted_minigame(
                MinigameExtraction(
                    puzzle_family="directional_slider",
                    summary_tr="2B yön kısıtlı kayan blok bulmacası",
                    slider=s_spec,
                )
            )
            st.success(res_act.instruction_tr)
            if res_act.solver_stats:
                st.json(res_act.solver_stats)

    else:
        col_a, col_b = st.columns(2)
        before_s = col_a.text_input("Tıklamadan Önceki Yuvalar:", value="P, B, P, B, P, B, B, P")
        after_s = col_b.text_input("Butona 1 Kez Bastıktan Sonra:", value="B, P, P, B, B, P, B, P")
        if st.button("🔍 Tek Gözlemden Permütasyonu Öğren"):
            b_list = [x.strip() for x in before_s.split(",") if x.strip()]
            a_list = [x.strip() for x in after_s.split(",") if x.strip()]
            st.info(f"Öğrenilen `(kaynak, hedef)` permütasyonu: `{infer_permutation_from_observation(b_list, a_list)}`")

        default_btn = ButtonPermutationSpec(
            slot_labels=["P", "B", "P", "P", "B", "B"],
            goal_slots={"0": "B", "1": "B", "2": "B", "3": "P", "4": "P", "5": "P"},
            button_cells={"Sol_Döngü": "D6", "Sağ_Döngü": "F6", "Alt_Kaydır": "E7"},
            known_transitions={
                "Sol_Döngü": [(0, 1), (1, 4), (4, 3), (3, 0)],
                "Sağ_Döngü": [(1, 2), (2, 5), (5, 4), (4, 1)],
                "Alt_Kaydır": [(3, 4), (4, 5), (5, 3)],
            },
        )
        btn_txt = st.text_area("Buton Permütasyon JSON:", value=default_btn.model_dump_json(indent=2), height=220)
        if st.button("🐞 A* ile Hedef Dizilime Çöz", type="primary"):
            res_act = solve_extracted_minigame(
                MinigameExtraction(
                    puzzle_family="button_permutation",
                    summary_tr="Buton kontrollü permütasyon bulmacası",
                    buttons=ButtonPermutationSpec.model_validate_json(btn_txt),
                )
            )
            st.success(res_act.instruction_tr)
            if res_act.solver_stats:
                st.json(res_act.solver_stats)

with tab_bench:
    st.subheader("BLG521E Sunum Karşılaştırma Tablosu (BFS vs. DFS vs. A* vs. MDP Value Iteration vs. Q-Learning)")
    rows = run_all_benchmarks()
    st.table(rows)
