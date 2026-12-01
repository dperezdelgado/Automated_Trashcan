import threading
import time

import cv2
import torch


class LiveCamera:
    def __init__(
        self,
        camera_index,
        general_model,
        battery_model,
        classify_function,
        image_size,
        candidate_confidence,
        general_threshold,
        battery_threshold
    ):
        self.general_model = general_model
        self.battery_model = battery_model
        self.classify_function = classify_function
        self.image_size = image_size
        self.candidate_confidence = candidate_confidence

        self.general_threshold = general_threshold
        self.battery_threshold = battery_threshold

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_frame = None
        self.latest_frame_id = 0
        self.latest_analysis = None
        self.error = None

        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.capture_thread = None
        self.inference_thread = None

    def start(self):
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Could not open camera.")

        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )
        self.inference_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True
        )

        self.capture_thread.start()
        self.inference_thread.start()

    def _capture_loop(self):
        while not self.stop_event.is_set():
            success, frame = self.cap.read()

            if not success:
                with self.lock:
                    self.error = "Camera frame capture failed."
                time.sleep(0.05)
                continue

            with self.lock:
                self.latest_frame = frame
                self.latest_frame_id += 1
                self.error = None

    def _inference_loop(self):
        last_processed_id = -1

        try:
            device = 0 if torch.cuda.is_available() else "cpu"

            while not self.stop_event.is_set():
                with self.lock:
                    if self.latest_frame is None:
                        frame = None
                        frame_id = -1
                    else:
                        frame = self.latest_frame.copy()
                        frame_id = self.latest_frame_id

                    general_threshold = self.general_threshold
                    battery_threshold = self.battery_threshold

                if frame is None or frame_id == last_processed_id:
                    time.sleep(0.01)
                    continue

                last_processed_id = frame_id

                general_result = self.general_model.predict(
                    source=frame,
                    imgsz=self.image_size,
                    conf=self.candidate_confidence,
                    device=device,
                    verbose=False
                )[0]

                battery_result = self.battery_model.predict(
                    source=frame,
                    imgsz=self.image_size,
                    conf=self.candidate_confidence,
                    device=device,
                    verbose=False
                )[0]

                items = self.classify_function(
                    general_result,
                    battery_result,
                    general_threshold,
                    battery_threshold
                )

                annotated = frame.copy()

                colors = {
                    "Trash": (130, 130, 130),
                    "Recycling": (0, 180, 0),
                    "Battery Collection": (0, 200, 255),
                    "Manual Review": (0, 80, 255)
                }

                for item in items:
                    x1, y1, x2, y2 = [
                        int(round(v)) for v in item["bbox"]
                    ]
                    color = colors.get(
                        item["destination"], (255, 255, 255)
                    )
                    label = (
                        f"#{item['object_id']} "
                        f"{item['material']} "
                        f"{item['confidence']:.0%}"
                    )

                    if item["subtype"]:
                        label += f" ({item['subtype']})"

                    cv2.rectangle(
                        annotated, (x1, y1), (x2, y2), color, 2
                    )
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(y1 - 9, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        color,
                        2,
                        cv2.LINE_AA
                    )

                with self.lock:
                    self.latest_analysis = {
                        "frame_id": frame_id,
                        "timestamp": time.time(),
                        "image": cv2.cvtColor(
                            annotated, cv2.COLOR_BGR2RGB
                        ),
                        "items": items
                    }

        except Exception as exc:
            with self.lock:
                self.error = f"AI analysis failed: {exc}"

    def update_thresholds(self, general, battery):
        with self.lock:
            self.general_threshold = general
            self.battery_threshold = battery

    def snapshot(self):
        with self.lock:
            frame = (
                self.latest_frame.copy()
                if self.latest_frame is not None
                else None
            )
            analysis = self.latest_analysis
            error = self.error
            frame_id = self.latest_frame_id

        return frame, analysis, error, frame_id

    def stop(self):
        self.stop_event.set()

        if self.capture_thread is not None:
            self.capture_thread.join(timeout=2)

        if self.inference_thread is not None:
            self.inference_thread.join(timeout=2)

        self.cap.release()
