import hashlib
import time
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

GENERAL_MODEL_PATH = (
    PROJECT_DIR / 'training_runs' /
    'synwastenet_baseline_100ep' / 'weights' / 'best.pt'
)
BATTERY_MODEL_PATH = (
    PROJECT_DIR / 'training_runs' /
    'recybat24_experiment6_corrected_100ep' / 'weights' / 'best.pt'
)

sys.path.insert(0, str(APP_DIR))
from decision_engine import classify_objects
from live_camera import LiveCamera

MODEL_CANDIDATE_CONFIDENCE = 0.05
IMAGE_SIZE = 480
torch.set_num_threads(12)

st.set_page_config(
    page_title='Smart Waste Sorting Prototype',
    page_icon='??',
    layout='wide'
)


@st.cache_resource
def load_models():
    if not GENERAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f'General model not found: {GENERAL_MODEL_PATH}'
        )
    if not BATTERY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f'Battery model not found: {BATTERY_MODEL_PATH}'
        )

    return (
        YOLO(str(GENERAL_MODEL_PATH)),
        YOLO(str(BATTERY_MODEL_PATH))
    )


def draw_results(image_rgb, items):
    image = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)

    colors = {
        'Trash': (130, 130, 130),
        'Recycling': (0, 180, 0),
        'Battery Collection': (0, 200, 255),
        'Manual Review': (0, 80, 255)
    }

    for item in items:
        x1, y1, x2, y2 = [
            int(round(v)) for v in item['bbox']
        ]
        color = colors.get(
            item['destination'], (255, 255, 255)
        )

        label = (
            f"#{item['object_id']} "
            f"{item['material']} "
            f"{item['confidence']:.0%}"
        )

        if item['subtype']:
            label += f" ({item['subtype']})"

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 9, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def add_counts(items):
    for item in items:
        st.session_state.counts[item['destination']] += 1


def initialize_session():
    if 'counts' not in st.session_state:
        st.session_state.counts = {
            'Trash': 0,
            'Recycling': 0,
            'Battery Collection': 0,
            'Manual Review': 0
        }

    if 'last_result' not in st.session_state:
        st.session_state.last_result = None

    if 'live_running' not in st.session_state:
        st.session_state.live_running = False

    if 'live_camera' not in st.session_state:
        st.session_state.live_camera = None


@st.fragment(run_every=0.2)
def live_camera_fragment():
    camera = st.session_state.live_camera

    if camera is None:
        st.warning("Camera is not running.")
        return

    camera.update_thresholds(
        st.session_state.general_threshold,
        st.session_state.battery_threshold
    )

    frame, analysis, error, frame_id = camera.snapshot()

    if error:
        st.error(error)

    if frame is None:
        st.info("Waiting for the first camera frame...")
        return

    preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    left, right = st.columns([1.5, 1])

    with left:
        st.image(preview_rgb, caption="Live camera preview", width="stretch")

    with right:
        st.metric("Camera frames captured", frame_id)

        if analysis is None:
            st.info("Waiting for the first AI analysis.")
        else:
            age = time.time() - analysis["timestamp"]
            st.metric("Last analyzed objects", len(analysis["items"]))
            st.caption(f"AI analysis age: {age:.1f} seconds")

            if age > 2:
                st.warning(
                    "AI analysis is delayed. Do not use it for a new sorting decision."
                )

            for destination in [
                "Trash", "Recycling", "Battery Collection", "Manual Review"
            ]:
                number = sum(
                    1 for item in analysis["items"]
                    if item["destination"] == destination
                )
                st.write(f"**{destination}:** {number}")

    if analysis is not None:
        st.subheader("Last completed AI analysis")
        st.caption(
            "This annotated image is the exact frame analyzed by both models, "
            "not the newest live camera frame."
        )
        st.image(analysis["image"], width="stretch")

        items = analysis["items"]

        if items:
            with st.expander("Analyzed object details"):
                for item in items:
                    st.write(
                        f"Object {item['object_id']}: "
                        f"{item['material']} - {item['destination']} "
                        f"({item['confidence']:.1%})"
                    )
                    st.caption(
                        f"{item['status']} | Source: {item['source']}"
                    )
        else:
            st.info("No waste objects detected in the last analyzed frame.")

        if st.button(
            "Record last analyzed frame in compartment totals",
            key="record_live_frame"
        ):
            add_counts(items)
            st.success(
                f"Recorded {len(items)} analyzed object decisions."
            )

initialize_session()

st.title('Smart Waste Sorting System')
st.caption(
    'Multi-object AI classification and virtual sorting prototype'
)

st.info(
    'Analyze uploaded images, capture still images, '
    'or use the live camera to demonstrate continuous waste detection.'
)

with st.sidebar:
    st.header('System Settings')

    general_threshold = st.slider(
        'General decision threshold',
        0.10, 0.95, 0.50, 0.05
    )

    battery_threshold = st.slider(
        'Battery confirmation threshold',
        0.10, 0.95, 0.50, 0.05
    )

    st.session_state.general_threshold = general_threshold
    st.session_state.battery_threshold = battery_threshold

    st.caption(
        f'Model candidate threshold: '
        f'{MODEL_CANDIDATE_CONFIDENCE:.2f}'
    )

    st.divider()
    st.write('**General model:** SynWasteNet')
    st.write('**Battery model:** RecyBat24 Experiment 6')

    if st.button('Reset compartment counts'):
        st.session_state.counts = {
            'Trash': 0,
            'Recycling': 0,
            'Battery Collection': 0,
            'Manual Review': 0
        }
        st.session_state.last_result = None
        st.rerun()

st.subheader('1. Select operating mode')

source = st.radio(
    'Operating mode',
    ['Upload Image', 'Capture Still Image', 'Live Camera'],
    horizontal=True
)

if source != 'Live Camera' and st.session_state.live_running:
    if st.session_state.live_camera is not None:
        st.session_state.live_camera.stop()
        st.session_state.live_camera = None
    st.session_state.live_running = False

if source == 'Live Camera':
    st.subheader('Live Camera Detection')

    st.write(
        'The camera preview and AI analysis run independently. '
        'Both AI models remain active during analysis.'
    )

    start_col, stop_col = st.columns(2)

    with start_col:
        if st.button(
            'Start Live Camera',
            type='primary',
            disabled=st.session_state.live_running
        ):
            try:
                general_model, battery_model = load_models()

                camera = LiveCamera(
                    camera_index=0,
                    general_model=general_model,
                    battery_model=battery_model,
                    classify_function=classify_objects,
                    image_size=IMAGE_SIZE,
                    candidate_confidence=MODEL_CANDIDATE_CONFIDENCE,
                    general_threshold=general_threshold,
                    battery_threshold=battery_threshold
                )

                camera.start()
                st.session_state.live_camera = camera
                st.session_state.live_running = True
                st.rerun()

            except Exception as exc:
                st.error(f'Could not start live camera: {exc}')

    with stop_col:
        if st.button(
            'Stop Live Camera',
            disabled=not st.session_state.live_running
        ):
            camera = st.session_state.live_camera

            if camera is not None:
                camera.stop()

            st.session_state.live_camera = None
            st.session_state.live_running = False
            st.rerun()

    if st.session_state.live_running:
        live_camera_fragment()

elif source == 'Upload Image':
    uploaded = st.file_uploader(
        'Choose an image containing one or more waste objects',
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()

        image_rgb = np.array(
            Image.open(uploaded).convert('RGB')
        )
        image_bgr = cv2.cvtColor(
            image_rgb, cv2.COLOR_RGB2BGR
        )

        st.image(
            image_rgb,
            caption='Input image',
            use_container_width=True
        )

        if st.button('Analyze and Sort Objects', type='primary'):
            try:
                with st.spinner('Running both AI models...'):
                    general_model, battery_model = load_models()
                    device = 0 if torch.cuda.is_available() else 'cpu'

                    general_result = general_model.predict(
                        source=image_bgr,
                        imgsz=IMAGE_SIZE,
                        conf=MODEL_CANDIDATE_CONFIDENCE,
                        device=device,
                        verbose=False
                    )[0]

                    battery_result = battery_model.predict(
                        source=image_bgr,
                        imgsz=IMAGE_SIZE,
                        conf=MODEL_CANDIDATE_CONFIDENCE,
                        device=device,
                        verbose=False
                    )[0]

                    items = classify_objects(
                        general_result,
                        battery_result,
                        general_threshold,
                        battery_threshold
                    )

                    annotated = draw_results(image_rgb, items)

                    st.session_state.last_result = {
                        'image_key': image_key,
                        'image': annotated,
                        'items': items
                    }

                    add_counts(items)

            except Exception as exc:
                st.error(f'Analysis failed: {exc}')

        last = st.session_state.last_result

        if last is not None and last['image_key'] == image_key:
            items = last['items']

            st.divider()
            st.subheader('2. Individual object results')

            left, right = st.columns([1.35, 1])

            with left:
                st.image(
                    last['image'],
                    caption='Individual object sorting decisions',
                    use_container_width=True
                )

            with right:
                st.metric('Objects identified', len(items))
                st.write('**Decisions in this image**')

                for destination in [
                    'Trash',
                    'Recycling',
                    'Battery Collection',
                    'Manual Review'
                ]:
                    number = sum(
                        1 for item in items
                        if item['destination'] == destination
                    )
                    st.write(f'- {destination}: **{number}**')

            if not items:
                st.warning(
                    'No objects were detected above the model '
                    'candidate threshold.'
                )
            else:
                st.subheader('Object-by-object decisions')

                for item in items:
                    title = (
                        f"Object {item['object_id']}: "
                        f"{item['material'].replace('_', ' ').title()}"
                    )

                    with st.expander(
                        f"{title} — {item['destination']} "
                        f"({item['confidence']:.1%})",
                        expanded=True
                    ):
                        a, b, c = st.columns(3)

                        a.metric(
                            'Material',
                            item['material'].replace('_', ' ').title()
                        )
                        b.metric(
                            'Confidence',
                            f"{item['confidence']:.1%}"
                        )
                        c.metric(
                            'Destination',
                            item['destination']
                        )

                        if item['subtype']:
                            st.write(
                                f"**Battery type:** "
                                f"{item['subtype'].title()}"
                            )

                        st.write(f"**Status:** {item['status']}")
                        st.caption(
                            f"Prediction source: {item['source']}"
                        )

elif source == 'Capture Still Image':
    uploaded = st.camera_input(
        'Capture a scene containing waste objects'
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()

        image_rgb = np.array(
            Image.open(uploaded).convert('RGB')
        )
        image_bgr = cv2.cvtColor(
            image_rgb, cv2.COLOR_RGB2BGR
        )

        st.image(
            image_rgb,
            caption='Captured input image',
            use_container_width=True
        )

        if st.button('Analyze and Sort Objects', type='primary'):
            try:
                with st.spinner('Running both AI models...'):
                    general_model, battery_model = load_models()
                    device = 0 if torch.cuda.is_available() else 'cpu'

                    general_result = general_model.predict(
                        source=image_bgr,
                        imgsz=IMAGE_SIZE,
                        conf=MODEL_CANDIDATE_CONFIDENCE,
                        device=device,
                        verbose=False
                    )[0]

                    battery_result = battery_model.predict(
                        source=image_bgr,
                        imgsz=IMAGE_SIZE,
                        conf=MODEL_CANDIDATE_CONFIDENCE,
                        device=device,
                        verbose=False
                    )[0]

                    items = classify_objects(
                        general_result,
                        battery_result,
                        general_threshold,
                        battery_threshold
                    )

                    annotated = draw_results(image_rgb, items)

                    st.session_state.last_result = {
                        'image_key': image_key,
                        'image': annotated,
                        'items': items
                    }

                    add_counts(items)

            except Exception as exc:
                st.error(f'Analysis failed: {exc}')

        last = st.session_state.last_result

        if last is not None and last['image_key'] == image_key:
            st.subheader('Individual object results')

            left, right = st.columns([1.35, 1])

            with left:
                st.image(
                    last['image'],
                    caption='Individual object sorting decisions',
                    use_container_width=True
                )

            with right:
                st.metric(
                    'Objects identified',
                    len(last['items'])
                )

                for destination in [
                    'Trash',
                    'Recycling',
                    'Battery Collection',
                    'Manual Review'
                ]:
                    number = sum(
                        1 for item in last['items']
                        if item['destination'] == destination
                    )
                    st.write(f'**{destination}:** {number}')

st.divider()
st.subheader('Virtual Sorting Compartments')

c1, c2, c3, c4 = st.columns(4)

c1.metric('Trash', st.session_state.counts['Trash'])
c2.metric('Recycling', st.session_state.counts['Recycling'])
c3.metric(
    'Battery Collection',
    st.session_state.counts['Battery Collection']
)
c4.metric(
    'Manual Review',
    st.session_state.counts['Manual Review']
)

st.caption(
    'Counts represent recorded object decisions across the session. '
    'Live detections are not added to totals unless recorded. '
    'Routing rules are simplified demonstration rules. '
    'This prototype does not physically sort waste or guarantee '
    'safe disposal.'
)
