"""
Çoklu Görsel Destekli Gemini VLM / LLM İstemcisi (vlm_client.py)
- Google GenAI Interactions API (`google-genai >= 3.5.0`) kullanır (`client.interactions.create`).
- Güncel modeller: hızlı algıda `gemini-4-hydrogen`, derin akıl yürütme ve bulmaca/STRIPS sentezinde `gemini-4-argon`.
- Aynı istekte birden fazla görüntü gönderebilir (örn: anlık bulmaca ekranı + ClueBank'taki ipucu fotoğrafları).
- `google-genai` henüz kurulmamışsa standart kütüphane (`urllib.request`) üzerinden `/v1/interactions` REST yedeğiyle çalışır.
- Kota (429) aşımında `.env` içindeki diğer ekip üyelerinin anahtarlarına otomatik geçer.
"""

from __future__ import annotations
import base64
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Optional, Sequence, Type, TypeVar
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)
FALLBACK_LITE_MODEL = "gemini-3.5-flash-lite"


class GeminiVLMClient:
    def __init__(
        self,
        api_keys: Optional[list[str]] = None,
        fast_model: Optional[str] = None,
        reasoning_model: Optional[str] = None,
        force_mock: bool = False,
        verbose: bool = True,
    ):
        raw_keys = os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY", "")
        parsed = [
            k.strip()
            for k in raw_keys.split(",")
            if k.strip() and not k.strip().startswith("your_")
        ]
        self.api_keys = api_keys if api_keys is not None else parsed
        self.fast_model = fast_model or os.getenv("GEMINI_FAST_MODEL", "gemini-4-hydrogen")
        self.reasoning_model = reasoning_model or os.getenv("GEMINI_REASONING_MODEL", "gemini-4-hydrogen")
        self.force_mock = force_mock
        self.verbose = verbose
        self._key_idx = 0
        self.total_calls = 0
        self._cooldown_until: dict[tuple[str, str], float] = {}

    @property
    def is_mock(self) -> bool:
        return self.force_mock or len(self.api_keys) == 0

    @staticmethod
    def encode_image_jpeg(image: Image.Image, max_side: int = 1600, quality: int = 90) -> str:
        """Küçük anahtar, mum, sap ve mücevherlerin net görünmesi için 1600px yüksek kaliteli JPEG üretir."""
        img = image.convert("RGB")
        if max(img.size) > max_side:
            ratio = max_side / float(max(img.size))
            img = img.resize(
                (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def ask_structured(
        self,
        prompt: str,
        schema_cls: Type[T],
        images: Optional[Sequence[tuple[str, Image.Image]]] = None,
        use_reasoning: bool = False,
        system_instruction: Optional[str] = None,
        timeout_sec: Optional[float] = 45.0,
    ) -> T:
        """
        Metin + etiketli görüntüler listesi (`[(etiket, PIL.Image), ...]`) gönderir,
        doğrudan doğrulanmış Pydantic nesnesi döndürür.
        - SDK'nın sessiz 5x iç tekrarını (`_RETRY_ATTEMPTS=5`) kapatır (`attempts=1`).
        - Canlı saniye sayacı basar ve 28 sn kesin duvar saati sınırı uygular (asla sessiz donmaz).
        - `429` hız limitinde anında diğer API anahtarına veya `gemini-3.5-flash-lite` yedek kotasına geçer!
        """
        if self.is_mock:
            return self._mock_response(schema_cls)

        primary_model = self.reasoning_model if use_reasoning else self.fast_model
        thinking_level = "medium"
        input_blocks: list[dict] = [{"type": "text", "text": prompt}]
        if images:
            for caption, img in images:
                input_blocks.append({"type": "text", "text": f"[GÖRSEL: {caption}]"})
                input_blocks.append(
                    {
                        "type": "image",
                        "data": self.encode_image_jpeg(img),
                        "mime_type": "image/jpeg",
                    }
                )

        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema_cls.model_json_schema(),
        }

        # Aktif soğumada (cooldown) olmayan (anahtar, model) çiftlerini sıraya diz:
        # Bir model 429 verirse tekrar tekrar denemez; 65 sn (günlük limitse 30 dk) soğumaya alıp DOĞRUDAN flash-lite'a geçer!
        now = time.time()
        candidates: list[tuple[str, str]] = []
        for k_offset in range(len(self.api_keys)):
            k = self.api_keys[(self._key_idx + k_offset) % len(self.api_keys)]
            if now >= self._cooldown_until.get((k, primary_model), 0.0):
                candidates.append((k, primary_model))
        if primary_model != FALLBACK_LITE_MODEL:
            for k_offset in range(len(self.api_keys)):
                k = self.api_keys[(self._key_idx + k_offset) % len(self.api_keys)]
                if now >= self._cooldown_until.get((k, FALLBACK_LITE_MODEL), 0.0):
                    candidates.append((k, FALLBACK_LITE_MODEL))
        if not candidates:
            # Tüm modeller soğumadaysa en erken açılacak yedek modeli ekle
            candidates.append((self.api_keys[self._key_idx], FALLBACK_LITE_MODEL))

        last_err: Optional[Exception] = None
        for idx, (api_key, model_name) in enumerate(candidates, 1):
            t0 = time.perf_counter()
            if self.verbose:
                img_cnt = len(images) if images else 0
                print(
                    f"   ⏳ [{idx}/{len(candidates)}] Gemini ({schema_cls.__name__}, {model_name}, görsel={img_cnt}): ",
                    end="",
                    flush=True,
                )
            try:
                self.total_calls += 1
                raw_json = self._run_with_wall_timeout(
                    timeout_sec=timeout_sec,
                    api_key=api_key,
                    model_name=model_name,
                    thinking_level=thinking_level,
                    input_blocks=input_blocks,
                    response_format=response_format,
                    system_instruction=system_instruction,
                )
                if self.verbose:
                    print(f" ✓ ({time.perf_counter() - t0:.1f} sn)", flush=True)
                return schema_cls.model_validate_json(raw_json)
            except Exception as exc:
                last_err = exc
                err_txt = str(exc).replace("\n", " ")
                is_quota = "429" in err_txt or "RESOURCE_EXHAUSTED" in err_txt
                if is_quota:
                    is_daily = "PerDay" in err_txt or "per day" in err_txt.lower()
                    cd_sec = 1800.0 if is_daily else 65.0
                    self._cooldown_until[(api_key, model_name)] = time.time() + cd_sec
                self._key_idx = (self._key_idx + 1) % len(self.api_keys)
                is_last = idx == len(candidates)
                if self.verbose:
                    cd_msg = (
                        f" [{model_name} kotası doldu -> soğumaya alındı, anında yedeğe geçiliyor]"
                        if is_quota
                        else ""
                    )
                    print(
                        f"\n   ⚠️ Yanıt alınamadı ({err_txt[:95]}).{cd_msg}",
                        file=sys.stderr,
                        flush=True,
                    )
                if not is_last and not is_quota:
                    time.sleep(2)

        raise RuntimeError(f"Gemini API çağrısı tamamlanamadı: {last_err}")

    def _run_with_wall_timeout(
        self,
        timeout_sec: Optional[float],
        api_key: str,
        model_name: str,
        thinking_level: str,
        input_blocks: list[dict],
        response_format: dict,
        system_instruction: Optional[str],
    ) -> str:
        box: dict[str, object] = {}

        def worker() -> None:
            try:
                box["res"] = self._call_interactions(
                    api_key=api_key,
                    model_name=model_name,
                    thinking_level=thinking_level,
                    input_blocks=input_blocks,
                    response_format=response_format,
                    system_instruction=system_instruction,
                    timeout_sec=timeout_sec,
                )
            except Exception as e:
                box["err"] = e

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        elapsed = 0
        while th.is_alive() and (timeout_sec is None or elapsed < timeout_sec):
            th.join(timeout=1.0)
            elapsed += 1
            if th.is_alive() and self.verbose and elapsed % 2 == 0:
                print(f"{elapsed}s..", end="", flush=True)

        if th.is_alive() and timeout_sec is not None:
            raise TimeoutError(f"{timeout_sec:.0f} sn duvar saati zaman aşımı aşıldı")
        if "err" in box:
            raise box["err"]  # type: ignore[misc]
        return str(box["res"])

    @staticmethod
    def _call_interactions(
        api_key: str,
        model_name: str,
        thinking_level: str,
        input_blocks: list[dict],
        response_format: dict,
        system_instruction: Optional[str],
        timeout_sec: Optional[float] = 45.0,
    ) -> str:
        gen_cfg = {"thinking_level": thinking_level} if "gemini-4" in model_name else None
        try:
            from google import genai  # type: ignore

            # ÖNEMLİ: SDK'nın varsayılan _RETRY_ATTEMPTS=5 sessiz beklemesini attempts=1 ile kapatıyoruz!
            # Bulmacalarda timeout_sec=None geldiğinde HTTP zaman aşımı sınırı tamamen kaldırılır.
            http_opts: dict = {"retry_options": {"attempts": 1}}
            if timeout_sec is not None:
                http_opts["timeout"] = int(timeout_sec * 1000)
            client = genai.Client(
                api_key=api_key,
                http_options=http_opts,
            )
            kwargs: dict = {
                "model": model_name,
                "input": input_blocks,
                "response_format": response_format,
                "store": False,
            }
            if gen_cfg:
                kwargs["generation_config"] = gen_cfg
            if system_instruction:
                kwargs["system_instruction"] = system_instruction
            interaction = client.interactions.create(**kwargs)
            return interaction.output_text
        except ImportError:
            payload: dict = {
                "model": model_name,
                "input": input_blocks,
                "response_format": response_format,
                "store": False,
            }
            if gen_cfg:
                payload["generation_config"] = gen_cfg
            if system_instruction:
                payload["system_instruction"] = system_instruction
            req = urllib.request.Request(
                url="https://generativelanguage.googleapis.com/v1/interactions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                    "Api-Revision": "2026-05-20",
                },
                method="POST",
            )
            try:
                urlopen_kwargs = {"timeout": timeout_sec} if timeout_sec is not None else {}
                with urllib.request.urlopen(req, **urlopen_kwargs) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as http_err:
                detail = http_err.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {http_err.code}: {detail}") from http_err

            if body.get("output_text"):
                return body["output_text"]
            texts: list[str] = []
            for step in body.get("steps", []):
                if step.get("type") == "model_output":
                    for part in step.get("content", []):
                        if part.get("type") == "text" and "text" in part:
                            texts.append(part["text"])
            if texts:
                return "".join(texts)
            raise RuntimeError(f"Interactions yanıtında metin bulunamadı: {body}")

    def _mock_response(self, schema_cls: Type[T]) -> T:
        """API anahtarı olmadan arayüz ve duman testlerini çalıştırmak için çevrimdışı örnek yanıt."""
        from schemas import (
            DetectedObject,
            InventoryItem,
            MinigameExtraction,
            OperatorProposalBatch,
            ProposedOperator,
            ScaleBalanceSpec,
            ScalePotTarget,
            ScenePercept,
        )

        if schema_cls is ScenePercept:
            return ScenePercept(
                location_id="demo_workshop_room",
                scene_type="room",
                scene_summary="Çevrimdışı Mock Sahnesi (.env içine GEMINI_API_KEYS ekleyin)",
                has_back_button=False,
                objects=[
                    DetectedObject(
                        id="loose_key",
                        label="Sandığın Önündeki Anahtar",
                        cell="H6",
                        category="pickup",
                        confidence=0.96,
                    ),
                    DetectedObject(
                        id="dusty_web",
                        label="Sol Duvardaki Örümcek Ağı",
                        cell="B3",
                        category="obstacle",
                        requirement_hint="needs sweeping or cutting tool",
                        confidence=0.91,
                    ),
                    DetectedObject(
                        id="floor_hatch",
                        label="Dört Anahtar Delikli Yer Kapağı",
                        cell="E7",
                        category="obstacle",
                        requirement_hint="needs 4 keys",
                        confidence=0.94,
                    ),
                ],
                inventory=[
                    InventoryItem(slot="INV_1", id="sweeping_brush", label="Süpürge", has_plus=False),
                ],
                is_important_clue=False,
                clue_notes=[],
            )  # type: ignore[return-value]

        if schema_cls is OperatorProposalBatch:
            return OperatorProposalBatch(
                operators=[
                    ProposedOperator(
                        action_type="use_item",
                        item_ids=["sweeping_brush"],
                        target_location_id="demo_workshop_room",
                        target_object_id="dusty_web",
                        consumes_items=False,
                        cost=1.1,
                        explanation_tr="Süpürge ile sol duvardaki örümcek ağını temizle.",
                    )
                ],
            )  # type: ignore[return-value]

        if schema_cls is MinigameExtraction:
            return MinigameExtraction(
                puzzle_family="scale_balance",
                summary_tr="Demo Terazi Bulmacası: 8 ve 3 ağırlıklarıyla kapları dengele.",
                scale=ScaleBalanceSpec(
                    fixed_weights={"Weight_8": 8, "Weight_3": 3},
                    pots=[
                        ScalePotTarget(pot_name="Pot_5", weight_value=5, ingredient_label="Turuncu Şişe"),
                        ScalePotTarget(pot_name="Pot_2", weight_value=2, ingredient_label="Koyu Yeşil Şişe"),
                    ],
                ),
            )  # type: ignore[return-value]

        return schema_cls.model_validate({})
