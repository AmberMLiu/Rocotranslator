import ctypes
import re
import sys
import mss
import cv2
import os
import json

import numpy as np

from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QPushButton
from PyQt6.QtGui import QIcon, QFont
from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from cnocr import CnOcr
from pathlib import Path

from transformers import MarianMTModel, MarianTokenizer

from regions import *

# ----------------------------
# CONFIG
# ----------------------------
# How often OCR scans the screen, in frames per second
FPS = 10

# How sentitive OCR is to potential text
# Between 0.00 - 1.00
# Lower number leads to more garbage text
# Higher number leads to more oversight
OCR_THRESHOLD = 0.40

# How sensitive the page detection mechanism is
# Between 0.00 - 1.00
# Lower number leads to more confusion between different pages
# Higher number leads to ignoring pages
DETECTION_THRESHOLD = 0.95

# ----------------------------
# OCR WORKER THREAD
# ----------------------------

class OCRWorker(QThread):
    text_detected = pyqtSignal(list)

    def __init__(self, ocr, ocr_naive, ocr_highpres, resolution, templates=None, fps=2, threshold=0.85):
        super().__init__()
        self.running = False
        self.fps = fps
        self.last_text = ""
        self.ocr = ocr
        self.ocr_naive = ocr_naive
        self.ocr_highpres = ocr_highpres
        self.threshold = threshold
        self.templates = templates
        self.resolution = resolution


    def run(self):
        self.running = True
        
        sct = mss.mss()

        while self.running:
            monitor = sct.monitors[1]

            img = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            regions, immobile_texts = self.detect_regions(frame)
            items = []

            if regions is None:
                # Enable full screen OCR (no optimization)
                results = self.ocr.ocr(frame)
                self.update_items(items, results, None)   
            else:
                self.update_items(items, immobile_texts, None)
                # OCR by regions
                for region in regions.get("multi", []):
                    # Multi-textbox regions
                    x1, y1 = region[0]
                    x2, y2 = region[2]

                    crop = frame[y1:y2, x1:x2]

                    results = self.ocr.ocr(crop)
                    self.update_items(items, results, region)
                for region in regions.get("naive", []):
                    # Single-textbox regions
                    x1, y1 = region[0]
                    x2, y2 = region[2]

                    crop = frame[y1:y2, x1:x2]

                    out = self.ocr_naive.ocr(crop)

                    all_text = ''.join([item['text'] for item in out])

                    results = [
                        {
                            "text": all_text,
                            "score": 1
                        }
                    ]
                    self.update_items(items, results, region)

            if self.running and items:
                self.text_detected.emit(items)

            self.msleep(int(1000 / self.fps))

        sct.close()

    
    def update_items(self, items, results, region):
        for r in results:
            score = r.get("score", 0)
            if score <= self.threshold:
                continue

            text = r.get("text", "").strip()
            if not text or re.fullmatch("[A-Za-z0-9?？!！\.。/]+", text):
                continue

            pos = r.get("position", None)
            width = None
            if pos is None:
                # Naive detection, does not return position
                x, y = 0, 0
                width = region[2][0] - x
                font_size = int(self.resolution.split("x")[1]) // 50
            else:
                # Top left corner of detected regions
                xs = [int(p[0]) for p in pos]
                ys = [int(p[1]) for p in pos]

                x = xs[0]
                y = ys[0]
                box_h = max(ys) - min(ys)
                font_size = int(box_h * 0.8)

            # adjust for screen offset if needed
            if region is not None:
                x += region[0][0]
                y += region[0][1]

            items.append((text, x, y, font_size, width))


    def stop(self):
        self.running = False


    def detect_regions(self, frame):
        for page in self.templates.keys():
            loaded_templates = self.templates[page]
            if "top_left" in loaded_templates:
                # Top-left region
                top_left = frame[0:400, 0:800]

                res = cv2.matchTemplate(
                    top_left,
                    loaded_templates["top_left"],
                    cv2.TM_CCORR_NORMED,
                    mask=loaded_templates["top_left_mask"]
                )

                _, max_val, _, _ = cv2.minMaxLoc(res)

                if max_val >= DETECTION_THRESHOLD:
                    print("[DEBUG] Detected region:", page)
                    break
        else:
            print("[DEBUG] Detected region: UNKNOWN")
            return None, None
        
        return REGIONS[self.resolution][page], IMMOBILE_TEXT[self.resolution][page]


# ----------------------------
# TRANSLATION WORKER THREAD
# ----------------------------

class TranslationWorker(QObject):
    translated = pyqtSignal(str, str)  # original → translated

    def __init__(self, tokenizer, model, custom_dict):
        super().__init__()
        self.tokenizer = tokenizer
        self.model = model
        self.custom_dict = custom_dict
        self.cache = {}
        self.queue = set()
        self.queue_order = []
        self.running = True

    def apply_custom_dict(self, text):
        for k, v in self.custom_dict.items():
            text = text.replace(k, v)
        return text

    @pyqtSlot(str)
    def enqueue(self, text):
        if text in self.cache:
            self.translated.emit(text, self.cache[text])
            return

        if text in self.queue:
            return

        self.queue.add(text)
        self.queue_order.append(text)

    def process(self):
        while self.running:
            if not self.queue:
                QThread.msleep(10)
                continue

            text = self.queue_order.pop(0)
            self.queue.remove(text)

            processed = self.apply_custom_dict(text)

            chunks = self.chunk_text(processed)

            translated_parts = []

            for chunk in chunks:
                if chunk in self.cache.keys():
                    part = self.cache[chunk]
                else:
                    tokens = self.tokenizer(chunk, return_tensors="pt", padding=True)
                    out = self.model.generate(
                        **tokens,
                        max_new_tokens=128,
                        num_beams=3,
                        do_sample=False,
                        repetition_penalty=1.2,
                        no_repeat_ngram_size=3,
                        early_stopping=True
                    )
                    part = self.tokenizer.decode(out[0], skip_special_tokens=True)

                    self.cache[chunk] = part
                translated_parts.append(part)
            
            translated = " ".join(translated_parts)
            translated = self.fix_punctuation(text, translated)

            self.cache[text] = translated
            self.translated.emit(text, translated)
    
    
    def fix_punctuation(self, original, translated):
        original = original.strip()

        # If original doesn't look like a full sentence, strip ending punctuation
        if not re.search(r"[。.!?！？]$", original):
            translated = re.sub(r"[.!?]\s*$", "", translated)

        return translated
    
    def split_sentences(self, text):
        # Split on Chinese + English sentence punctuation
        sentences = re.split(r'(?<=[。！？；!?;])', text)
        
        # Remove empty strings and strip whitespace
        return [s.strip() for s in sentences if s.strip()]

    def split_long_sentence(self, sentence, max_len=40):
        if len(sentence) <= max_len:
            return [sentence]
        
        # Split on commas if too long
        parts = re.split(r'[，,]', sentence)
        
        chunks = []
        current = ""

        for part in parts:
            if len(current) + len(part) < max_len:
                current += part + "，"
            else:
                chunks.append(current.rstrip("，"))
                current = part + "，"

        if current:
            chunks.append(current.rstrip("，"))

        return chunks

    def chunk_text(self, text, max_len=40):
        sentences = self.split_sentences(text)
        
        final_chunks = []
        for s in sentences:
            final_chunks.extend(self.split_long_sentence(s, max_len))
        
        return final_chunks


# ----------------------------
# TOGGLE OVERLAY UI
# ----------------------------
class Overlay(QWidget):
    def __init__(self):
        super().__init__()

        # ---------------- WINDOW (TRUE OVERLAY) ----------------
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowOpacity(0.75)

        # ---------------- SIZE ----------------
        screen = QApplication.primaryScreen().geometry()
        self.size = screen.width() // 20
        self.setFixedSize(self.size, self.size)
        self.resolution = f"{screen.width()}x{screen.height()}"
        print("[Debug] Game Resulution:", self.resolution)

        self.move(screen.width() - self.size, screen.height() // 2)

        # -------------- LOAD TEMPLATES --------------
        self.templates = {}
        templates_root = Path("templates")
        for page_path in templates_root.iterdir():
            page = page_path.name
            self.templates[page] = {}
            templates = templates_root/page/self.resolution
            if templates.is_dir():
                top_left = templates/"top_left.png"
                top_right = templates/"top_right.png"

                if top_left.is_file():
                    tpl = cv2.imread(top_left, cv2.IMREAD_UNCHANGED)

                    self.templates[page]["top_left"] = tpl[:, :, :3]
                    self.templates[page]["top_left_mask"] = (tpl[:, :, 3] > 0).astype(np.uint8) * 255
                if top_right.is_file():
                    tpl = cv2.imread(top_right, cv2.IMREAD_UNCHANGED)

                    self.templates[page]["top_right"] = tpl[:, :, :3]
                    self.templates[page]["top_right_mask"] = (tpl[:, :, 3] > 0).astype(np.uint8) * 255

        # ---------------- STATE ----------------
        self.translation_on = False
        self.drag_offset = None

        # ---------------- TRANSLATION ----------------
        model_name = "Helsinki-NLP/opus-mt-zh-en"

        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)

        dict_file = Path("dicts/dictionary.json")
        if dict_file.is_file():
            with dict_file.open("r", encoding="utf-8") as file:
                self.custom_dict = json.load(file)
        else:
            self.custom_dict = {}

        cache_file = Path("dicts/cache.json")
        if cache_file.is_file():
            with cache_file.open("r", encoding="utf-8") as file:
                self.translation_cache = json.load(file)
        else:
            self.translation_cache = {}

        # ---------------- TRANSLATION THREAD ----------------
        self.trans_thread = QThread()

        self.translator_worker = TranslationWorker(
            self.tokenizer,
            self.model,
            self.custom_dict
        )

        self.translator_worker.moveToThread(self.trans_thread)

        self.trans_thread.started.connect(self.translator_worker.process)
        self.translator_worker.translated.connect(self.on_translation_ready)

        self.trans_thread.start()

        # ---------------- TOGGLE BUTTON ----------------
        self.toggle_btn = QPushButton(self)
        self.toggle_btn.setGeometry(0, 0, self.size, self.size)
        self.toggle_btn.setFlat(True)
        self.toggle_btn.setStyleSheet("""
            QPushButton {
                border: none;
                background: transparent;
            }
        """)

        self.img_on = QIcon("assets/toggle_on.png")
        self.img_off = QIcon("assets/toggle_off.png")

        self.toggle_btn.setIcon(self.img_off)
        self.toggle_btn.setIconSize(self.toggle_btn.size())
        self.toggle_btn.clicked.connect(self.toggle_translation)

        # ---------------- CLOSE BUTTON ----------------
        btn_size = self.size // 4
        self.close_btn = QPushButton("✕", self)
        self.close_btn.setGeometry(self.size - btn_size, 0, btn_size, btn_size)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(30,30,30,180);
                color: white;
                border: none;
            }
            QPushButton:hover {
                background-color: red;
            }
        """)
        self.close_btn.clicked.connect(self.close_app)

        # ---------------- DRAG ZONE (TOP-LEFT ONLY) ----------------
        self.drag_zone = QPushButton(self)
        self.drag_zone.setGeometry(0, 0, btn_size, btn_size)

        self.drag_zone.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
            }
            QPushButton:hover {
                background: rgba(255, 255, 255, 40);
            }
        """)

        # Drag zone icon
        self.drag_zone.setIcon(QIcon("assets/drag.png"))
        self.drag_zone.setIconSize(self.drag_zone.size())

        # Hook drag events ONLY to drag zone
        self.drag_zone.mousePressEvent = self.drag_mouse_press
        self.drag_zone.mouseMoveEvent = self.drag_mouse_move
        self.drag_zone.mouseReleaseEvent = self.drag_mouse_release

        # ---------------- OCR THREAD ----------------
        self.ocr = CnOcr(det_model_name="ch_PP-OCRv3_det")
        self.ocr_naive = CnOcr(det_model_name="naive_det")
        self.ocr_highpres = CnOcr(det_model_name="ch_PP-OCRv4_det")
        self.ocr_worker = OCRWorker(self.ocr,
                                    self.ocr_naive,
                                    self.ocr_highpres,
                                    templates=self.templates,
                                    resolution=self.resolution,
                                    fps=FPS,
                                    threshold=OCR_THRESHOLD)
        self.ocr_worker.text_detected.connect(self.update_text)

        # ----------------- TEXT LABEL ---------------
        self.text_overlay = TextOverlay()

    # ---------------- TOGGLE LOGIC ----------------
    def toggle_translation(self):
        self.translation_on = not self.translation_on

        if self.translation_on:
            self.toggle_btn.setIcon(self.img_on)

            # recreate thread every time (safe way)
            self.ocr_worker = OCRWorker(self.ocr,
                                        self.ocr_naive,
                                        self.ocr_highpres,
                                        templates=self.templates,
                                        resolution=self.resolution,
                                        fps=FPS,
                                        threshold=OCR_THRESHOLD)
            self.ocr_worker.text_detected.connect(self.update_text)
            self.ocr_worker.start()

        else:
            self.toggle_btn.setIcon(self.img_off)

            if self.ocr_worker:
                self.ocr_worker.stop()
                self.ocr_worker.quit()
                self.ocr_worker.wait()

            self.text_overlay.reset()
            self.text_overlay.finalize()


    # ---------------- UPDATE UI TEXT ----------------
    def update_text(self, items):
        if not self.translation_on:
            return

        overlay = self.text_overlay
        overlay.reset()

        for text, x, y, font_size, width in items:
            label = overlay.get_label()

            if text in self.translation_cache.keys():
                translated = self.translation_cache[text]
                label.setText(translated)
            elif text not in self.translator_worker.queue:
                self.translator_worker.enqueue(text)
                label.setText(text)
            else:
                label.setText(text)

            font = QFont("Arial")
            font.setPixelSize(font_size)
            label.setFont(font)

            if width is not None:
                label.setWordWrap(True)
                label.setMaximumWidth(width)
            else:
                label.setWordWrap(False)

            label.adjustSize()

            label.move(x, y)

            label.show()

        overlay.finalize()
    

    # ---------------- CLOSE APP ----------------
    def close_app(self):
        # Stop threads
        self.ocr_worker.stop()
        self.ocr_worker.quit()
        self.translator_worker.running = False
        self.trans_thread.quit()
        self.trans_thread.wait()

        # Save cache
        cache_file = Path("dicts/cache.json")
        with cache_file.open("w", encoding="utf-8") as file:
            json.dump(self.translation_cache, file, indent=2, ensure_ascii=False)
        
        # Quit app
        QApplication.quit()

    # ---------------- DRAG SYSTEM ----------------
    def drag_mouse_press(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_offset = event.globalPosition().toPoint() - self.pos()

    def drag_mouse_move(self, event):
        if self.drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self.drag_offset)

    def drag_mouse_release(self, event):
        self.drag_offset = None

    # --------------- TRANSLATE ------------------
    def apply_custom_dict(self, text):
        for k, v in self.custom_dict.items():
            text = text.replace(k, v)
        return text


    def on_translation_ready(self, original, translated):
        self.translation_cache[original] = translated


# ----------------------------
# TEXT OVERLAY UI
# ----------------------------

class TextOverlay(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        # FULLSCREEN
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        self.move(0, 0)

        # CLICK-THROUGH (IMPORTANT)
        hwnd = int(self.winId())
        style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
        ctypes.windll.user32.SetWindowLongW(
            hwnd, -20, style | 0x80000 | 0x20  # WS_EX_LAYERED | WS_EX_TRANSPARENT
        )

        ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)

        self.labels = []
        self.active_count = 0

        self.show()
    

    def get_label(self):
        if self.active_count < len(self.labels):
            label = self.labels[self.active_count]
        else:
            label = QLabel(self)
            label.setStyleSheet("""
                QLabel {
                    color: white;
                    background-color: rgba(0, 0, 0, 180);
                    padding: 6px;
                    border-radius: 6px;
                }
            """)
            label.show()
            self.labels.append(label)

        self.active_count += 1
        return label

    def reset(self):
        self.active_count = 0

    def finalize(self):
        # Hide unused labels
        for i in range(self.active_count, len(self.labels)):
            self.labels[i].hide()

# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    os.environ["QT_SCALE_FACTOR"] = "1"
    # ctypes.windll.shcore.SetProcessDpiAwareness(2)

    app = QApplication(sys.argv)

    overlay = Overlay()
    overlay.show()

    sys.exit(app.exec())