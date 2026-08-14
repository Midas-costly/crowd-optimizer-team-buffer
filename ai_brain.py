# shoved the huggingface pipeline in here so it doesnt block the main render loop

import threading
import queue
import numpy as np
from PIL import Image
from settings import *
from physics_stuff import colormap

class AIManager:
    def __init__(self):
        self.status = "INITIALIZING"
        self.score = 0.0
        self.ready = False
        self.busy = False
        self.lock = threading.Lock()
        self.action_queue = queue.Queue()
        self.classifier = None
        self.candidate_labels = [
            "an aerial heatmap showing safe, evenly distributed crowd flow",
            "an aerial heatmap showing a dangerous, critical crowd bottleneck",
        ]
        self.label_map = {
            self.candidate_labels[0]: "Safe Flow",
            self.candidate_labels[1]: "Critical Bottleneck",
        }
        # start loading model in background thread
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            # takes 10 years to load on first run lol
            from transformers import pipeline
            clf = pipeline(
                "zero-shot-image-classification",
                model="openai/clip-vit-base-patch32",
                device=-1, # CPU only for now, gpu setup was being annoying
            )
            self.classifier = clf
            with self.lock:
                self.ready = True
                self.status = "Safe Flow"
        except Exception:
            with self.lock:
                self.ready = False
                self.status = "AI OFFLINE"

    def get_status(self):
        with self.lock:
            return self.status, self.score, self.ready, self.busy

    def submit(self, density_snapshot, frame_index):
        with self.lock:
            if not self.ready or self.busy:
                return
            self.busy = True
        
        # send it off to infer
        threading.Thread(
            target=self._run_inference,
            args=(density_snapshot, frame_index),
            daemon=True,
        ).start()

    def _build_image(self, density_snapshot):
        # scale down so the AI doesnt cry
        normalized = np.clip(density_snapshot / DENSITY_CAP, 0.0, 1.0)
        rgb = colormap(normalized).astype(np.uint8)
        image = Image.fromarray(rgb, "RGB")
        return image.resize((160, 120), Image.NEAREST)

    def _run_inference(self, density_snapshot, frame_index):
        try:
            image = self._build_image(density_snapshot)
            result = self.classifier(image, candidate_labels=self.candidate_labels)
            top = result[0]
            label = self.label_map.get(top["label"], top["label"])
            score = float(top["score"])
            
            with self.lock:
                self.status = label
                self.score = score
            
            # if score is high enough, yeet a warning to the queue
            if label == "Critical Bottleneck" and score > BOTTLENECK_SCORE_THRESHOLD:
                self.action_queue.put(("bottleneck_alert", frame_index))
        except Exception:
            with self.lock:
                self.status = "AI ERROR"
        finally:
            with self.lock:
                self.busy = False
