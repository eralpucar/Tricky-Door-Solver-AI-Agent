# 🚪 BLG521E — Tricky Doors Zero-Shot Hybrid AI Solver

İTÜ **BLG521E Artificial Intelligence** dersi grup projesi için geliştirilmiş, **tıklamaları insanın yaptığı ("Human-as-Actuator") ama tüm kararları AI'ın verdiği**, hiçbir bölüme özgü kural/eşya ezberi içermeyen uçtan uca hibrit ajan.

---

## 🧠 Mimari Özet (Ders Konularıyla Eşleşme)

1. **Görsel Algı & İpucu Hafızası (`perception.py`, `vlm_client.py` ):**
   - Oyun ekranına `10x8` (`A1..J8`) kontrastlı **Set-of-Mark** ızgarası + `INV_LEFT`, `INV_1..INV_7`, `INV_RIGHT`, `BACK` etiketleri çizer.
   - Gemini Interactions API (`gemini-4-hydrogen` & `gemini-4-argon`) ile sahneyi yapısal şemaya (`ScenePercept`) çevirir.
   - **`ClueBank`:** İpucu kağıtlarını, baykuş göz renklerini ve taş diyagramlarını **tam çözünürlüklü görsel olarak** saklar; bulmaca ekranı açıldığında VLM'e yan yana referans olarak verir.
   - **Çift Katmanlı Değişim Algılama:** Ateş/ışık titremesine dayanıklı bulanık `dHash` + tek anahtar takma gibi küçük değişimleri yakalayan **Hedef Hücre Yerel RMS Farkı**.

2. **Küresel Sahne Grafiği & $h_{\max}$ STRIPS Planlayıcı (`world_memory.py`, `planner.py`):**
   - Sahneler arası ileri tıklamaları ve otomatik `BACK` dönüşlerini yönlü graf olarak tutar; başka odadaki bir kilide/noktaya en kısa dönüş yolunu **BFS** ile bulur.
   - **Küresel STRIPS + Delete-Relaxation $h_{\max}$ A\*:** Yalnız o anki ekrana değil, **gezilmiş tüm odalardaki çözülmemiş engellere** bakarak çoklu eşya birleştirme (`combine`), aletle parça sökme (`disassemble`) ve eşya kullanma (`use_item`) planları üretir.
   - Başarısız hamleleri (`No-Op`) kara listeye alıp anında yeniden planlar (**Execution Monitoring & Replanning**).

3. **Klasik Arama, MDP & RL Bulmaca Çözücüleri (`solvers.py`, `puzzle_pipeline.py`):**
   - **`DirectionalBlockSliderProblem` (A\* + Manhattan Heuristic):** 4 yöne giden mücevherler + yalnız yatay/dikey kayan bloklar (düzenlenebilir ASCII tahta önizlemesiyle).
   - **`ScaleBalanceProblem` (Gerçek Fizikli A\* / BFS):** Boş kapların ağırlığı `0`'dır; yalnız hedef fark dengelendiğinde doldurulabilir ve dolduktan sonra ağırlık olarak kullanılır (örn. `{8, 3}` ağırlıklarıyla `5 → 2 → 7 → 4 → 6` sırasını sıfır ezberle matematiksel olarak bulur).
   - **`ButtonPermutationProblem` + Online Geçiş Öğrenici:** Bilinmeyen butonların hangi yuvaları kaydırdığını 1'er tıklama gözlemiyle öğrenir (`infer_permutation_from_observation`) ve A\* ile çözer.
   - **MDP Value Iteration & Tabular Q-Learning:** Aynı bulmaca durum uzaylarını MDP ve RL ile çözüp BFS/DFS/A\* ile karşılaştırır.

4. **Yarı-Otomatik Operatör Döngüsü & Canlı Kokpit (`cli.py`, `app.py`, `benchmarks.py`):**
   - `cli.py`: Terminalden tek tuşla (`Enter`) ekran yakalar, `runs/latest/live_view.html` üzerinde nereye tıklanacağını parlak yeşil nişangahla gösterir.
   - `app.py`: Sınıf içi 15 dakikalık demo için Streamlit görsel kokpiti.
   - **Eğitim / Test Ayrımı Kuralı:** Prompt ve sistem ayarlarını **Bölüm 2** üzerinde test edip, kodda sıfır değişiklikle **Bölüm 1** üzerinde final performansını ölçebilirsiniz.

---

## 🚀 Kurulum ve Çalıştırma

# 1. Sanal ortam ve bağımlılıklar
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Gemini API anahtarını ekle
# .env dosyasındaki GEMINI_API_KEYS alanına Google AI Studio anahtarınızı yazın

# 3. Uçtan uca testleri ve algoritma karşılaştırma tablosunu çalıştır
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
.venv/bin/python benchmarks.py

# 4A. Yarı-Otomatik Terminal Moduyla Oyna (Önerilen Pratik Mod)
# Oyunu ekranın sol yarısına alın, sağda terminali ve runs/latest/live_view.html dosyasını açın:
.venv/bin/python cli.py 

# 4B. Veya Streamlit Görsel Kokpitini Başlat
.venv/bin/streamlit run app.py
```
