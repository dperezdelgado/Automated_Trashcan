GENERAL_CLASSES = {
    0: 'plastic', 1: 'paper', 2: 'cardboard', 3: 'metal',
    4: 'glass', 5: 'organic', 6: 'battery', 7: 'e_waste',
    8: 'cloth', 9: 'other_waste'
}

BATTERY_CLASSES = {
    0: 'cylindrical', 1: 'pouch', 2: 'prismatic'
}

RECYCLING_MATERIALS = {'plastic', 'paper', 'cardboard', 'metal', 'glass'}
TRASH_MATERIALS = {'organic', 'e_waste', 'cloth', 'other_waste'}

DUPLICATE_IOU_THRESHOLD = 0.85
BATTERY_MATCH_IOU_THRESHOLD = 0.10
BATTERY_MATCH_COVER_THRESHOLD = 0.40
BATTERY_DUPLICATE_IOU_THRESHOLD = 0.70


def choose_destination(material):
    if material == 'battery':
        return 'Battery Collection'
    if material in RECYCLING_MATERIALS:
        return 'Recycling'
    if material in TRASH_MATERIALS:
        return 'Trash'
    return 'Manual Review'


def _read_boxes(result, class_map):
    output = []
    boxes = getattr(result, 'boxes', None)

    if boxes is None:
        return output

    for box in boxes:
        class_id = int(box.cls[0].item())

        if class_id not in class_map:
            continue

        output.append({
            'label': class_map[class_id],
            'confidence': float(box.conf[0].item()),
            'bbox': [float(v) for v in box.xyxy[0].tolist()]
        })

    return output


def _overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0., ix2 - ix1) * max(0., iy2 - iy1)
    area_a = max(0., ax2 - ax1) * max(0., ay2 - ay1)
    area_b = max(0., bx2 - bx1) * max(0., by2 - by1)
    union = area_a + area_b - intersection

    iou = intersection / union if union > 0 else 0.
    smaller_area = min(area_a, area_b)
    cover = intersection / smaller_area if smaller_area > 0 else 0.

    return iou, cover


def _suppress_duplicates(detections, threshold=DUPLICATE_IOU_THRESHOLD):
    detections = sorted(
        detections,
        key=lambda item: item['confidence'],
        reverse=True
    )

    kept = []

    for candidate in detections:
        duplicate = any(
            _overlap(candidate['bbox'], existing['bbox'])[0]
            >= threshold
            for existing in kept
        )

        if not duplicate:
            kept.append(candidate)

    return kept


def classify_objects(
    general_result,
    battery_result,
    general_threshold=0.50,
    battery_threshold=0.50
):
    general = _suppress_duplicates(
        _read_boxes(general_result, GENERAL_CLASSES)
    )

    batteries = _suppress_duplicates(
        _read_boxes(battery_result, BATTERY_CLASSES),
        threshold=BATTERY_DUPLICATE_IOU_THRESHOLD
    )

    matched = {}
    used_batteries = set()

    for bi, battery in enumerate(batteries):
        best = None
        best_score = 0.

        for gi, general_item in enumerate(general):
            if gi in matched:
                continue

            iou, cover = _overlap(
                general_item['bbox'],
                battery['bbox']
            )

            if (
                iou >= BATTERY_MATCH_IOU_THRESHOLD
                or cover >= BATTERY_MATCH_COVER_THRESHOLD
            ):
                score = max(iou, cover)

                if score > best_score:
                    best = gi
                    best_score = score

        if best is not None:
            matched[best] = bi
            used_batteries.add(bi)

    items = []

    for gi, general_item in enumerate(general):
        bi = matched.get(gi)
        battery = batteries[bi] if bi is not None else None

        if general_item['label'] == 'battery':
            if (
                battery is not None
                and battery['confidence'] >= battery_threshold
                and general_item['confidence'] >= general_threshold
            ):
                material = 'battery'
                subtype = battery['label']
                confidence = min(
                    general_item['confidence'],
                    battery['confidence']
                )
                destination = 'Battery Collection'
                status = 'Both models confirmed battery'
                source = 'General + battery models'
            else:
                material = 'battery'
                subtype = battery['label'] if battery else None
                confidence = general_item['confidence']
                destination = 'Manual Review'
                status = 'Battery not confirmed by both models'
                source = 'General model only or insufficient confirmation'

        elif battery is not None:
            material = general_item['label']
            subtype = battery['label']
            confidence = min(
                general_item['confidence'],
                battery['confidence']
            )
            destination = 'Manual Review'
            status = 'Models disagree: possible battery false positive'
            source = 'General + battery models'

        elif general_item['confidence'] < general_threshold:
            material = general_item['label']
            subtype = None
            confidence = general_item['confidence']
            destination = 'Manual Review'
            status = 'Below general confidence threshold'
            source = 'General model'

        else:
            material = general_item['label']
            subtype = None
            confidence = general_item['confidence']
            destination = choose_destination(material)
            status = 'Accepted'
            source = 'General model'

        items.append({
            'material': material,
            'subtype': subtype,
            'confidence': confidence,
            'destination': destination,
            'status': status,
            'bbox': general_item['bbox'],
            'source': source
        })

    # Battery-only detections are never sufficient for battery routing.
    for bi, battery in enumerate(batteries):
        if bi not in used_batteries:
            items.append({
                'material': 'battery',
                'subtype': battery['label'],
                'confidence': battery['confidence'],
                'destination': 'Manual Review',
                'status': 'Battery model detected; general model did not confirm',
                'bbox': battery['bbox'],
                'source': 'Battery model only'
            })

    for i, item in enumerate(items, 1):
        item['object_id'] = i

    return items
