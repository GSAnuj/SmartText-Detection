
import streamlit as st
import numpy as np
import cv2
import pandas as pd
import time
import io
from PIL import Image
from paddleocr import PaddleOCR


def refine_word_box(image, box, line_box=None):
    word_box = np.asarray(box, dtype=np.float32)
    if word_box.size == 4:
        x1, y1, x2, y2 = word_box.flatten()
        original_points = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float32)
    else:
        original_points = word_box.reshape(-1, 2)

    if len(original_points) != 4:
        return original_points.astype(np.int32)

    source_points = original_points.copy()
    if line_box is not None and word_box.size == 4:
        line_box_points = np.asarray(line_box, dtype=np.float32)
        if line_box_points.size == 8:
            line_points = line_box_points.reshape(4, 2)
        else:
            line_points = np.empty((0, 2), dtype=np.float32)

        if len(line_points) == 4 and np.isfinite(line_points).all():
            # PaddleX converts each word polygon to an AABB; recover its interval
            # on the matching text-line polygon before refining.
            is_vertical = (
                np.ptp(line_points[:, 1]) > 1.5 * np.ptp(line_points[:, 0])
            )
            if is_vertical:
                axis_start = line_points[0, 1]
                axis_length = line_points[2, 1] - axis_start
                word_start, word_end = original_points[0, 1], original_points[2, 1]
            else:
                axis_start = line_points[0, 0]
                axis_length = line_points[1, 0] - axis_start
                word_start, word_end = original_points[0, 0], original_points[1, 0]

            if abs(axis_length) > 1:
                if axis_length > 0:
                    start = (word_start - axis_start) / axis_length
                    end = (word_end - axis_start) / axis_length
                else:
                    start = (word_end - axis_start) / axis_length
                    end = (word_start - axis_start) / axis_length

                if 0 <= start < end <= 1:
                    if is_vertical:
                        start_left = line_points[0] + start * (line_points[3] - line_points[0])
                        start_right = line_points[1] + start * (line_points[2] - line_points[1])
                        end_right = line_points[1] + end * (line_points[2] - line_points[1])
                        end_left = line_points[0] + end * (line_points[3] - line_points[0])
                        source_points = np.array([
                            start_left,
                            start_right,
                            end_right,
                            end_left
                        ], dtype=np.float32)
                    else:
                        source_points = np.array([
                            line_points[0] + start * (line_points[1] - line_points[0]),
                            line_points[0] + end * (line_points[1] - line_points[0]),
                            line_points[3] + end * (line_points[2] - line_points[3]),
                            line_points[3] + start * (line_points[2] - line_points[3])
                        ], dtype=np.float32)

    image_height, image_width = image.shape[:2]
    if (
        np.any(source_points[:, 0] < 0)
        or np.any(source_points[:, 0] >= image_width)
        or np.any(source_points[:, 1] < 0)
        or np.any(source_points[:, 1] >= image_height)
    ):
        return original_points.astype(np.int32)

    top_width = np.linalg.norm(source_points[1] - source_points[0])
    bottom_width = np.linalg.norm(source_points[2] - source_points[3])
    left_height = np.linalg.norm(source_points[3] - source_points[0])
    right_height = np.linalg.norm(source_points[2] - source_points[1])
    width = int(round((top_width + bottom_width) / 2))
    height = int(round((left_height + right_height) / 2))

    if width < 4 or height < 4 or abs(cv2.contourArea(source_points)) < 4:
        return original_points.astype(np.int32)

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source_points, destination)
    if not np.isfinite(transform).all():
        return original_points.astype(np.int32)

    patch = cv2.warpPerspective(image, transform, (width, height))

    border_width = max(1, int(round(min(width, height) * 0.08)))
    border = np.concatenate((
        patch[:border_width, :, :].reshape(-1, 3),
        patch[-border_width:, :, :].reshape(-1, 3),
        patch[:, :border_width, :].reshape(-1, 3),
        patch[:, -border_width:, :].reshape(-1, 3)
    ), axis=0)

    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_lab = cv2.cvtColor(
        border.reshape(-1, 1, 3),
        cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)
    background = np.median(border_lab, axis=0)
    border_distance = np.linalg.norm(border_lab - background, axis=1)
    noise = np.median(np.abs(border_distance - np.median(border_distance)))
    threshold = max(8.0, float(np.median(border_distance) + 4.5 * noise))
    foreground = np.linalg.norm(lab - background, axis=2) > threshold

    if (
        not np.any(foreground)
        or np.count_nonzero(foreground) < max(4, int(width * height * 0.0005))
        or np.count_nonzero(foreground) > width * height * 0.65
    ):
        return original_points.astype(np.int32)

    ys, xs = np.nonzero(foreground)
    if xs.min() == 0 or ys.min() == 0 or xs.max() == width - 1 or ys.max() == height - 1:
        return original_points.astype(np.int32)

    padding = 1
    x1 = max(0, int(xs.min()) - padding)
    y1 = max(0, int(ys.min()) - padding)
    x2 = min(width - 1, int(xs.max()) + padding)
    y2 = min(height - 1, int(ys.max()) + padding)

    if x1 == 0 and y1 == 0 and x2 == width - 1 and y2 == height - 1:
        return original_points.astype(np.int32)

    refined_patch_points = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float32).reshape(-1, 1, 2)
    try:
        inverse_transform = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return original_points.astype(np.int32)

    refined_points = cv2.perspectiveTransform(
        refined_patch_points,
        inverse_transform
    ).reshape(-1, 2)
    return np.rint(refined_points).astype(np.int32)


def split_combined_word_box(image, text, box, line_box):
    words = text.split()
    if len(words) < 2:
        return None

    polygon = refine_word_box(image, box, line_box).astype(np.float32)
    if polygon.shape != (4, 2):
        return None

    image_height, image_width = image.shape[:2]
    top_width = np.linalg.norm(polygon[1] - polygon[0])
    bottom_width = np.linalg.norm(polygon[2] - polygon[3])
    left_height = np.linalg.norm(polygon[3] - polygon[0])
    right_height = np.linalg.norm(polygon[2] - polygon[1])
    width = int(round((top_width + bottom_width) / 2))
    height = int(round((left_height + right_height) / 2))
    if width < 4 or height < 4:
        return None

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(polygon, destination)
    patch = cv2.warpPerspective(image, transform, (width, height))

    border_width = max(1, int(round(min(width, height) * 0.08)))
    border = np.concatenate((
        patch[:border_width, :, :].reshape(-1, 3),
        patch[-border_width:, :, :].reshape(-1, 3),
        patch[:, :border_width, :].reshape(-1, 3),
        patch[:, -border_width:, :].reshape(-1, 3)
    ), axis=0)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_lab = cv2.cvtColor(
        border.reshape(-1, 1, 3),
        cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)
    background = np.median(border_lab, axis=0)
    border_distance = np.linalg.norm(border_lab - background, axis=1)
    noise = np.median(np.abs(border_distance - np.median(border_distance)))
    threshold = max(8.0, float(np.median(border_distance) + 4.5 * noise))
    foreground = np.linalg.norm(lab - background, axis=2) > threshold

    if not np.any(foreground):
        return None

    vertical = np.ptp(polygon[:, 1]) > 1.5 * np.ptp(polygon[:, 0])
    reading_axis = 1 if vertical else 0
    cross_coordinates = np.nonzero(foreground)[1 if vertical else 0]
    cross_extent = np.ptp(cross_coordinates) + 1
    projection = np.count_nonzero(foreground, axis=1 if vertical else 0)
    active = projection > max(1, int(cross_extent * 0.02))
    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return None

    min_gap = max(2, int(round(cross_extent * 0.08)))
    gaps = []
    cursor = int(active_indices[0])
    last_active = int(active_indices[-1])
    while cursor <= last_active:
        if active[cursor]:
            cursor += 1
            continue
        gap_start = cursor
        while cursor <= last_active and not active[cursor]:
            cursor += 1
        gap_end = cursor - 1
        if gap_end - gap_start + 1 >= min_gap:
            gaps.append((gap_start, gap_end))

    if len(gaps) < len(words) - 1:
        return None

    selected_gaps = sorted(
        sorted(gaps, key=lambda gap: gap[1] - gap[0], reverse=True)[:len(words) - 1]
    )
    bounds = [
        (int(active_indices[0]), selected_gaps[0][0] - 1)
    ]
    for previous, following in zip(selected_gaps, selected_gaps[1:]):
        bounds.append((previous[1] + 1, following[0] - 1))
    bounds.append((selected_gaps[-1][1] + 1, last_active))

    try:
        inverse_transform = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return None

    split_boxes = []
    for word, (start, end) in zip(words, bounds):
        if start > end:
            return None
        segment = foreground[:, start:end + 1] if reading_axis == 0 else foreground[start:end + 1, :]
        ys, xs = np.nonzero(segment)
        if xs.size == 0:
            return None

        if reading_axis == 0:
            x1, x2 = start + int(xs.min()), start + int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
        else:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = start + int(ys.min()), start + int(ys.max())

        x1 = max(0, x1 - 1)
        y1 = max(0, y1 - 1)
        x2 = min(width - 1, x2 + 1)
        y2 = min(height - 1, y2 + 1)
        patch_polygon = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float32).reshape(-1, 1, 2)
        word_polygon = cv2.perspectiveTransform(
            patch_polygon,
            inverse_transform
        ).reshape(-1, 2)
        if (
            np.any(word_polygon[:, 0] < 0)
            or np.any(word_polygon[:, 0] >= image_width)
            or np.any(word_polygon[:, 1] < 0)
            or np.any(word_polygon[:, 1] >= image_height)
        ):
            return None
        split_boxes.append((word, np.rint(word_polygon).astype(np.int32)))

    return split_boxes


def get_word_box_pairs(image, words, boxes, line_box):
    word_items = [words] if isinstance(words, str) else [str(word) for word in words]
    box_array = np.asarray(boxes)
    box_items = [box_array] if box_array.ndim == 1 and box_array.size == 4 else list(boxes)

    if len(word_items) == 1 and len(box_items) > 1:
        split_words = word_items[0].split()
        if len(split_words) == len(box_items):
            return [
                (word, box, line_box)
                for word, box in zip(split_words, box_items)
            ]
    pairs = []
    for word, box in zip(word_items, box_items):
        word = word.strip()
        if not word:
            continue
        if len(word.split()) > 1:
            split_boxes = split_combined_word_box(image, word, box, line_box)
            if split_boxes is not None:
                pairs.extend((part, polygon, None) for part, polygon in split_boxes)
                continue
        pairs.append((word, box, line_box))
    return pairs


def is_plausible_word_box(points, image_shape, confidence):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if (
        len(points) != 4
        or not np.isfinite(points).all()
        or not np.isfinite(confidence)
    ):
        return False

    image_height, image_width = image_shape[:2]
    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= image_width)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= image_height)
    ):
        return False

    width = (np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[3])) / 2
    height = (np.linalg.norm(points[2] - points[1]) + np.linalg.norm(points[3] - points[0])) / 2
    area = abs(cv2.contourArea(points))
    if width <= 0 or height <= 0 or area <= 0:
        return False

    image_area = image_width * image_height
    area_ratio = area / image_area
    aspect_ratio = max(width, height) / min(width, height)
    if area_ratio > 0.30:
        return False
    if confidence < 0.75 and (area_ratio > 0.08 or aspect_ratio > 30):
        return False
    return True


st.set_page_config(
    page_title="SmartText - PaddleOCR",
    page_icon="🔍",
    layout="wide"
)

st.title("SmartText Detection — PaddleOCR")
st.caption("Alternative text detection and recognition engine")

@st.cache_resource
def load_ocr():
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        engine="paddle"
    )

with st.spinner("Loading PaddleOCR model..."):
    ocr = load_ocr()

st.sidebar.header("Detection Settings")

threshold = st.sidebar.slider(
    "Minimum recognition confidence",
    0.0, 1.0, 0.55, 0.05
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"]
)

if uploaded_file:
    image = Image.open(uploaded_file)

    if getattr(image, "is_animated", False):
        image.seek(0)

    image = image.convert("RGB")
    image_np = np.array(image)

    st.subheader("Original Image")
    st.image(image_np, use_container_width=True)

    if st.button("Detect Text", type="primary"):

        try:
            with st.spinner("Running PaddleOCR..."):
                start = time.time()

            results = ocr.predict(input=image_np, return_word_box=True)

            processing_time = time.time() - start

            annotated = image_np.copy()
            detections = []

            for result in results:

                output = result.json

                # PaddleOCR 3.x result structure
                if isinstance(output, dict) and "res" in output:
                    output = output["res"]

                texts = output.get("rec_texts", [])
                scores = output.get("rec_scores", [])

                # Word-level recognition and bounding boxes
                word_texts = output.get("text_word", [])
                word_boxes = output.get("text_word_boxes", [])
                line_boxes = output.get("rec_polys", [])
    
                for line_idx, words in enumerate(word_texts):

                    if line_idx >= len(word_boxes):
                        continue

                    word_line_boxes = word_boxes[line_idx]
                    line_polygon = (
                        line_boxes[line_idx]
                        if line_idx < len(line_boxes)
                        else None
                    )

                    confidence = (
                            float(scores[line_idx])
                            if line_idx < len(scores)
                            else 0.0
                            )

                    if confidence < threshold:
                         continue

                    for word, box, word_line_polygon in get_word_box_pairs(
                        image_np,
                        words,
                        word_line_boxes,
                        line_polygon
                    ):
                        points = refine_word_box(
                            image_np,
                            box,
                            word_line_polygon
                        )

                        if not is_plausible_word_box(
                            points,
                            image_np.shape,
                            confidence
                        ):
                            continue

                        cv2.polylines(
                            annotated,
                            [points],
                            True,
                            (0, 255, 0),
                            2
                        )

                        detections.append({
                            "Text": word,
                            "Confidence": round(confidence, 4),
                            "Bounding Box": points.tolist()
                        })
            st.divider()
            st.subheader("Detection Results")

            col1, col2, col3 = st.columns(3)

            col1.metric("Detected regions", len(detections))
            col2.metric(
                "Average confidence",
                f"{np.mean([d['Confidence'] for d in detections]):.2%}"
                if detections else "N/A"
            )
            col3.metric("Processing time", f"{processing_time:.2f}s")

            left, right = st.columns(2)

            with left:
                st.markdown("**Original Image**")
                st.image(image_np, use_container_width=True)

            with right:
                st.markdown("**PaddleOCR Detection**")
                st.image(annotated, use_container_width=True)

            st.subheader("Extracted Text")

            if detections:
                df = pd.DataFrame(detections)

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download CSV",
                    df.to_csv(index=False),
                    "paddle_detections.csv",
                    "text/csv"
                )

            else:
                st.warning("No text detected above the confidence threshold.")

            buffer = io.BytesIO()
            Image.fromarray(annotated).save(buffer, format="PNG")

            st.download_button(
                "Download annotated image",
                buffer.getvalue(),
                "paddle_annotated.png",
                "image/png"
            )

        except Exception as error:
            st.error(f"PaddleOCR error: {error}")
            st.exception(error)

else:
    st.info("Upload an image to begin.")

st.divider()
st.caption("SmartText Detection | PaddleOCR 3.x")
