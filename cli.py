"""
Yarı-Otomatik ("İnsan Tıklar, AI Karar Verir") Operatör Döngüsü (cli.py)
Kullanım:
  python3 cli.py                       # Canlı oyun penceresinden yakalar
  python3 cli.py --region 0,40,960,900 # Özel oyun pencere koordinatı
  python3 cli.py --mock                # API anahtarı olmadan çevrimdışı duman testi

Komutlar (Oyun sırasında terminalde):
  [Enter]         -> Yeni ekran görüntüsü al ve sıradaki AI hamlesini üret
  f               -> Az önceki hamle oyunda İŞE YARAMADI (kara listeye al & yeniden planla)
  p               -> Mevcut ekranı Mini-Bulmaca Modunda çöz (düzenlenebilir tahta onayıyla)
  i <dosya.png>   -> Pencere yakalamak yerine belirtilen görüntü dosyasını oku
  s               -> Sahne grafiği, envanter, ipuçları ve STRIPS durum özeti
  q               -> Oturumu kapat ve metrik raporunu kaydet
"""

from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import time
from typing import Optional
from PIL import Image
from orchestrator import HybridTrickyDoorsAgent
from perception import (
    auto_detect_game_window,
    capture_game_window,
    draw_action_overlay,
    draw_som_grid,
    parse_game_region,
)
from puzzle_pipeline import extract_minigame_spec, solve_extracted_minigame
from schemas import AgentAction, MinigameExtraction, SceneObservation
from solvers import ascii_to_slider_spec, infer_permutation_from_observation, slider_spec_to_ascii
from vlm_client import GeminiVLMClient


def write_live_html_viewer(run_dir: Path, obs: SceneObservation, action: AgentAction) -> Path:
    """Tarayıcıda açık bırakıldığında her 1.5 saniyede kendini yenileyen canlı hedef ekranı üretir."""
    html_path = run_dir / "live_view.html"
    plan_html = "".join(f"<li>{html.escape(p)}</li>" for p in action.active_plan)
    steps_html = "".join(f"<li>{html.escape(s)}</li>" for s in action.solver_steps)
    ts = int(time.time() * 1000)
    content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="1.5">
  <title>Tricky Doors AI — Canlı Hedef</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #111827; color: #f9fafb; margin: 16px; display: flex; gap: 20px; }}
    .shot {{ flex: 1.25; }}
    .shot img {{ width: 100%; border-radius: 10px; border: 2px solid #10b981; }}
    .panel {{ flex: 1; background: #1f2937; padding: 18px; border-radius: 10px; }}
    .cmd {{ background: #065f46; padding: 14px; border-radius: 8px; font-size: 1.12rem; line-height: 1.45; white-space: pre-wrap; }}
    .meta {{ color: #9ca3af; font-size: 0.92rem; margin-top: 10px; }}
  </style>
</head>
<body>
  <div class="shot">
    <img src="latest_target.png?t={ts}" alt="AI Target">
  </div>
  <div class="panel">
    <h2>👉 Şimdi Uygula ({html.escape(action.action_type.upper())})</h2>
    <div class="cmd">{html.escape(action.instruction_tr)}</div>
    <p class="meta"><b>Gerekçe:</b> {html.escape(action.reason_tr)}</p>
    <p class="meta"><b>Mekan:</b> {html.escape(obs.location_id)} ({html.escape(obs.scene_type)}) — {html.escape(obs.scene_summary)}</p>
    {"<h4>Aktif STRIPS Planı</h4><ol>" + plan_html + "</ol>" if plan_html else ""}
    {"<h4>Klasik Çözücü Hamleleri</h4><ol>" + steps_html + "</ol>" if steps_html else ""}
  </div>
</body>
</html>"""
    html_path.write_text(content, encoding="utf-8")
    return html_path


def interactive_puzzle_flow(agent: HybridTrickyDoorsAgent, raw_img: Image.Image) -> None:
    """Mini-bulmacada VLM çıktısını kullanıcıya 5 saniyede onaylatıp A*/BFS ile çözer."""
    print("\n[🧩 Mini-Bulmaca Çıkarımı Çalışıyor (ClueBank görselleriyle birlikte)...]")
    spec: MinigameExtraction = extract_minigame_spec(raw_img, agent.memory, agent.vlm_client)
    print(f"  Algılanan Bulmaca Ailesi : {spec.puzzle_family}")
    print(f"  Özet                     : {spec.summary_tr}")

    edit_file = agent.run_dir / "puzzle_edit.txt"
    if spec.puzzle_family == "directional_slider" and spec.slider is not None:
        ascii_board = slider_spec_to_ascii(spec.slider)
        edit_file.write_text(ascii_board, encoding="utf-8")
        print("\n--- Algılanan Kayan Blok Tahtası ---")
        print(ascii_board)
        ans = input(
            f"\nTahta doğruysa [Enter], düzeltmek isterseniz '{edit_file}' dosyasını kaydedip 'e' yazın: "
        ).strip().lower()
        if ans == "e":
            spec.slider = ascii_to_slider_spec(edit_file.read_text(encoding="utf-8"))

    elif spec.puzzle_family == "scale_balance" and spec.scale is not None:
        edit_file.write_text(spec.scale.model_dump_json(indent=2), encoding="utf-8")
        print("\n--- Algılanan Terazi ve Tarif Değerleri ---")
        print(spec.scale.model_dump_json(indent=2))
        ans = input(
            f"\nDeğerler doğruysa [Enter], düzeltmek için '{edit_file}' dosyasını düzenleyip 'e' yazın: "
        ).strip().lower()
        if ans == "e":
            from schemas import ScaleBalanceSpec

            spec.scale = ScaleBalanceSpec.model_validate_json(edit_file.read_text(encoding="utf-8"))

    elif spec.puzzle_family == "button_permutation" and spec.buttons is not None and not spec.buttons.known_transitions:
        print("\n--- Online Buton Geçiş Öğrenme Modu ---")
        print(f"Başlangıç yuvaları : {spec.buttons.slot_labels}")
        print(f"Hedef yuvalar      : {spec.buttons.goal_slots}")
        learned: dict[str, list[tuple[int, int]]] = {}
        current_slots = list(spec.buttons.slot_labels)
        for bname, bcell in spec.buttons.button_cells.items():
            raw_after = input(
                f"  Oyunda '{bname}' ({bcell}) butonuna 1 KEZ tıklayın ve yeni yuva dizisini virgülle girin "
                f"(atlamak için boş bırakın): "
            ).strip()
            if raw_after:
                after_slots = [x.strip() for x in raw_after.split(",") if x.strip()]
                perm = infer_permutation_from_observation(current_slots, after_slots)
                learned[bname] = perm
                current_slots = after_slots
                print(f"    -> Öğrenilen permütasyon {bname}: {perm}")
        if learned:
            spec.buttons.slot_labels = current_slots
            spec.buttons.known_transitions = learned

    solved_action = solve_extracted_minigame(spec)
    gridded = draw_som_grid(raw_img)
    vis = draw_action_overlay(gridded, solved_action)
    vis.save(agent.run_dir / "latest_target.png")
    print("\n" + "=" * 72)
    print(f"🚀 ÇÖZÜM:\n{solved_action.instruction_tr}")
    if solved_action.solver_stats:
        print(f"📊 İstatistik: {solved_action.solver_stats}")
    print("=" * 72)


def print_status(agent: HybridTrickyDoorsAgent) -> None:
    mem = agent.memory
    print("\n--- 📊 AJAN KÜRESEL HAFIZA DURUMU ---")
    print(f"Toplam Adım          : {mem.step_count} | Yeniden Planlama (Replan): {mem.replan_count}")
    print(f"Mevcut Mekan         : {mem.current_location_id}")
    print(f"Keşfedilen Sahneler  : {list(mem.nodes.keys())}")
    print(f"Bilinen Envanter     : {[f'{k}({v.count_current}/{v.count_total})' for k, v in mem.all_known_inventory.items()]}")
    print(f"Açık Engeller        : {list(mem.global_unresolved_obstacles().keys())}")
    print(f"Kayıtlı İpuçları     : {mem.clue_bank.text_notes}")
    print(f"Tabu (No-Op) Sayısı  : {len(mem.tabu_actions)}")


def save_session_report(agent: HybridTrickyDoorsAgent) -> Path:
    report_path = agent.run_dir / "session_report.json"
    mem = agent.memory
    payload = {
        "total_steps": mem.step_count,
        "replans": mem.replan_count,
        "vlm_calls": agent.vlm_client.total_calls,
        "visited_locations": list(mem.nodes.keys()),
        "clues_collected": mem.clue_bank.text_notes,
        "resolved_obstacles": sorted(mem.resolved_obstacles),
        "tabu_actions_count": len(mem.tabu_actions),
    }
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tricky Doors Hybrid AI Operator Loop")
    parser.add_argument("--region", type=str, default=None, help="Oyun penceresi: left,top,width,height")
    parser.add_argument("--mock", action="store_true", help="API anahtarı olmadan çevrimdışı test modu")
    parser.add_argument("--reset", action="store_true", help="Önceki kayıtlı hafızayı sıfırlayarak başla")
    parser.add_argument("--run-dir", type=str, default="runs/latest", help="Çıktı ve log klasörü")
    args = parser.parse_args()

    region = parse_game_region(args.region)
    client = GeminiVLMClient(force_mock=args.mock)
    agent = HybridTrickyDoorsAgent(vlm_client=client, run_dir=Path(args.run_dir))
    if args.reset:
        agent.reset_memory()
    elif agent.load_checkpoint():
        print(
            f"♻️ Önceki oturum hafızası yüklendi! (Adım: {agent.memory.step_count}, "
            f"Mekanlar: {list(agent.memory.nodes.keys())}) — Sıfırdan başlamak için 'r' yazabilirsiniz."
        )

    print("=" * 74)
    print("🚪 BLG521E — Tricky Doors Zero-Shot Hybrid AI Agent (Yarı-Otomatik Mod)")
    print(f"   Mod             : {'MOCK (Çevrimdışı Test)' if client.is_mock else f'CANLI ({client.fast_model} + {client.reasoning_model})'}")
    print(f"   Pencere Bölgesi : {region}")
    print(f"   Canlı Görsel    : {(agent.run_dir / 'live_view.html').resolve()} (tarayıcıda açabilirsiniz)")
    print("=" * 74)

    last_img: Optional[Image.Image] = None
    while True:
        cmd = input(
            "\nKomut ([Enter]=Yakala | f=İşe Yaramadı | p=Bulmaca Çöz | s=Durum | r=Hafızayı Sıfırla | q=Çık): "
        ).strip()

        if cmd.lower() == "q":
            rep = save_session_report(agent)
            print(f"Oturum raporu kaydedildi: {rep}")
            break

        if cmd.lower() == "r":
            agent.reset_memory()
            print("🔄 Ajan hafızası sıfırlandı.")
            continue

        if cmd.lower() == "w":
            found = auto_detect_game_window()
            if found:
                region = found
                print(f"✅ Tricky Doors penceresi otomatik bulundu: {region}")
            else:
                print("⚠️ 'Tricky Doors' penceresi otomatik okunamadı; mevcut bölge kullanılıyor:", region)
            continue

        if cmd.lower() == "s":
            print_status(agent)
            continue

        if cmd.lower() == "f":
            agent.mark_previous_failed()
            print("✖ Son hamle kara listeye alındı! Yeni hamle için ekran yakalanıyor...")
            cmd = ""

        if cmd.lower() == "p":
            img = last_img or capture_game_window(region)
            interactive_puzzle_flow(agent, img)
            continue

        if cmd.lower().startswith("i "):
            img_path = Path(cmd[2:].strip())
            if not img_path.exists():
                print(f"Dosya bulunamadı: {img_path}")
                continue
            raw_img = Image.open(img_path).convert("RGB")
        else:
            try:
                import subprocess

                # 1) Şu an aktif olan Terminal/IDE uygulamasını kaydet (2.5 sn timeout)
                front_res = subprocess.run(
                    [
                        "/usr/bin/osascript",
                        "-e",
                        'tell application "System Events" to get name of first application process whose frontmost is true',
                    ],
                    timeout=2.5,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                prev_app = front_res.stdout.strip()

                # 2) Oyunda '||' Pause ikonu çıkmasın diye 0.5 sn oyunu öne getirip görüntüyü çek
                print("📸 Oyun penceresi yakalanıyor...", flush=True)
                subprocess.run(
                    ["/usr/bin/osascript", "-e", 'tell application "Tricky Doors" to activate'],
                    timeout=2.5,
                    check=False,
                    capture_output=True,
                )
                time.sleep(0.55)
                raw_img = capture_game_window(region)

                # 3) Klavye odağını hemen tekrar Terminal'e geri ver!
                if prev_app and "Tricky" not in prev_app:
                    subprocess.run(
                        ["/usr/bin/osascript", "-e", f'tell application "{prev_app}" to activate'],
                        timeout=2.5,
                        check=False,
                        capture_output=True,
                    )
            except Exception as exc:
                print(f"Ekran yakalanamadı ({exc}). 'i <dosya.png>' komutuyla görüntü verebilirsiniz.")
                continue

        last_img = raw_img
        try:
            obs, action, _ = agent.observe_and_decide(raw_img)
        except Exception as exc:
            print(f"\n❌ API isteği şu an tamamlanamadı (hafıza korundu, birkaç saniye sonra [Enter] ile tekrar deneyin): {exc}")
            continue
        viewer = write_live_html_viewer(agent.run_dir, obs, action)

        print("\n" + "-" * 74)
        if agent.last_events:
            print("🔄 İzleme  : " + " | ".join(agent.last_events))
        print(f"📍 Mekan   : {obs.location_id} [{obs.scene_type}] — {obs.scene_summary}")
        print(f"🎒 Envanter: {[f'{i.slot}:{i.id}' for i in obs.inventory]}")
        print(f"\n👉 ŞİMDİ YAP ({action.action_type.upper()}):")
        print(f"   {action.instruction_tr}")
        print(f"💡 Gerekçe : {action.reason_tr}")
        if action.active_plan:
            print("📋 STRIPS Planı:")
            for line in action.active_plan:
                print(f"     {line}")
        print(f"🖼️ Hedef Görsel: {viewer}")
        print("-" * 74)


if __name__ == "__main__":
    main()
