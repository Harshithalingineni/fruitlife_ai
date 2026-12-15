"""Context-aware local Ask Me assistant service (zero paid APIs)."""

from core.knowledge.fruit_data import FRUIT_KNOWLEDGE, RIPENESS_EXPLANATIONS, get_fruit_knowledge
from core.services.fruit_doctor import answer_fruit_doctor_question
from core.utils.image_utils import DISPLAY_FRUIT_CHOICES


def _format_inventory_summary(inventory_items) -> str:
    """Summarize only the requesting user's own inventory items."""
    items = list(inventory_items or [])
    if not items:
        return (
            'Your Fruit Inventory is currently empty. You can add batches from the Inventory page '
            'or link scans directly to an inventory batch.'
        )

    active = [i for i in items if i.status in ('Active', 'Check Soon')]
    check_soon = [i for i in items if i.status == 'Check Soon']
    lines = [
        f'You have {len(items)} saved inventory batch(es) ({len(active)} active, {len(check_soon)} marked Check Soon):'
    ]
    for item in active[:5]:
        rem = item.estimated_days_remaining
        rem_txt = (
            f'est. {rem} day(s) left'
            if rem is not None and rem >= 0
            else ('estimated window passed — inspect manually' if rem is not None else 'no check date set')
        )
        lines.append(
            f'• {item.fruit_name} ({item.quantity} {item.unit}, {item.get_storage_condition_display()}, '
            f'status: {item.status}, {rem_txt})'
        )
    return ' '.join(lines)


def generate_assistant_reply(message: str, scan=None, inventory_items=None) -> dict:
    """Reply in simple English using local FruitLife AI knowledge plus user's own scan & inventory."""
    text = (message or '').strip()
    if not text:
        return {
            'reply': 'Ask me about ripeness stages, fruit storage, nutrition reference values, shelf life, your scan, or your inventory!',
            'source': 'system',
        }

    q = text.lower()
    scan_fruit = getattr(scan, 'fruit_name', '') if scan else ''
    scan_stage = getattr(scan, 'ripeness', '') if scan else ''
    inv_list = list(inventory_items or [])

    # Safety boundary: never claim a fruit is safe to eat from an image or text alone
    if any(k in q for k in ('safe to eat', 'is it safe', 'edible', 'food poisoning', 'can i eat')):
        return {
            'reply': (
                'I cannot confirm whether a fruit is safe to eat from a photograph or text description alone. '
                'Visual analysis only checks surface appearance and cannot detect internal rot, bacteria, or smell. '
                'Always inspect firmness, aroma, and interior texture before eating, and discard fruit showing mold, '
                'sliminess, or a sour/fermented odor.'
            ),
            'source': 'safety_notice',
        }

    # User inventory context queries (strictly using the current user's own inventory_items)
    if any(k in q for k in ('inventory', 'my fruit', 'my stock', 'batch', 'batches', 'check soon', 'what do i have')):
        if 'check soon' in q:
            flagged = [i for i in inv_list if i.status == 'Check Soon']
            if not flagged:
                return {
                    'reply': 'None of your inventory items are currently flagged "Check Soon".',
                    'source': 'inventory_context',
                }
            names = ', '.join(f'{i.fruit_name} ({i.quantity} {i.unit})' for i in flagged[:5])
            return {
                'reply': (
                    f'Inventory items marked "Check Soon": {names}. '
                    'Please inspect their texture, aroma, and skin condition manually.'
                ),
                'source': 'inventory_context',
            }
        return {
            'reply': _format_inventory_summary(inv_list),
            'source': 'inventory_context',
        }

    # App navigation / how-to help
    if any(k in q for k in ('how to use', 'how does', 'how to scan', 'camera', 'upload', 'unknown image', 'yolo', 'accuracy', 'tracker', 'pdf')):
        if 'unknown' in q:
            return {
                'reply': (
                    'FruitLife AI checks images before ripeness prediction to filter out non-fruit objects '
                    '(such as bottles, pens, phones, or people) and untrained fruits. Supported fruits are: '
                    + ', '.join(DISPLAY_FRUIT_CHOICES) + '.'
                ),
                'source': 'local_kb',
            }
        if 'yolo' in q:
            return {
                'reply': (
                    f'FruitLife AI uses a MobileNetV2 classifier for {len(DISPLAY_FRUIT_CHOICES)} fruit types and 5 ripeness stages. '
                    'Optional YOLOv8 bounding-box detection activates automatically once trained weights '
                    '(ml_models/yolo_fruit.pt) are generated from a complete validated dataset.'
                ),
                'source': 'local_kb',
            }
        if 'accuracy' in q or 'model' in q:
            return {
                'reply': (
                    'The MobileNetV2 model measured 100% fruit accuracy and 86.06% ripeness accuracy on 251 '
                    'internal test images. Real-world phone photos in different lighting may vary, so always '
                    'check confidence and inspect the fruit manually.'
                ),
                'source': 'local_kb',
            }
        if 'tracker' in q:
            return {
                'reply': (
                    'The Ripeness Progression Tracker plots your real saved scans over time so you can observe '
                    'stage transitions (for example, Unripe -> Turning -> Ripe) for a fruit or inventory batch.'
                ),
                'source': 'local_kb',
            }
        if 'pdf' in q or 'report' in q:
            return {
                'reply': (
                    'Open any saved scan in History and click "Download PDF Report" to export the image, '
                    'predictions, reference nutrition, and shelf-life estimate.'
                ),
                'source': 'local_kb',
            }
        return {
            'reply': (
                'Open the Scanner from the sidebar (or Guest Scanner before login) to upload a photo or capture one '
                'with your camera. One supported fruit image runs fruit identification, ripeness classification, '
                'surface checks, reference nutrition lookup, and an approximate shelf-life forecast.'
            ),
            'source': 'local_kb',
        }

    # Active scan context queries
    if scan and scan_fruit and scan_stage != 'Pending' and any(
        k in q for k in ('this fruit', 'my scan', 'current scan', 'scanned', 'how long', 'shelf life', 'last', 'confidence', 'result')
    ):
        if any(k in q for k in ('how long', 'shelf', 'days', 'expire', 'last')):
            return {
                'reply': (
                    f'For your {scan_stage} {scan_fruit}, the approximate shelf-life estimate is '
                    f'{scan.estimated_shelf_life_days or "listed on your scan details"} '
                    f'({scan.shelf_life_summary or "estimate only"}). '
                    f'Recommended next action: {scan.recommended_action or "Inspect manually before eating."}'
                ),
                'source': 'scan_context',
            }
        if any(k in q for k in ('confidence', 'sure', 'result')):
            return {
                'reply': (
                    f'Your scan predicted {scan_fruit} ({scan.fruit_confidence_pct or "N/A"}% confidence) '
                    f'at the {scan_stage} stage ({scan.ripeness_confidence_pct or "N/A"}% confidence). '
                    f'Freshness summary: {scan.freshness}.'
                ),
                'source': 'scan_context',
            }

    # Greeting
    if q in {'hi', 'hello', 'hey', 'help'}:
        ctx_parts = []
        if scan_fruit and scan_stage and scan_stage != 'Pending':
            ctx_parts.append(f'latest scan: {scan_stage} {scan_fruit}')
        if inv_list:
            ctx_parts.append(f'{len(inv_list)} inventory batch(es)')
        ctx_hint = f' I see your {" and ".join(ctx_parts)}.' if ctx_parts else ''
        return {
            'reply': (
                f'Hello! I am the FruitLife AI assistant.{ctx_hint} '
                'Ask me about ripeness stages, fruit storage, nutrition per 100 g, shelf-life estimates, '
                'your inventory, or how to use the app.'
            ),
            'source': 'local_kb',
        }

    # Check if user mentions a fruit from their inventory for shelf-life / storage
    if any(k in q for k in ('shelf', 'how long', 'last', 'nutrition', 'calorie', 'vitamin', 'store', 'storage')):
        for fname in DISPLAY_FRUIT_CHOICES:
            if fname.lower() in q:
                if any(k in q for k in ('shelf', 'how long', 'last')):
                    kb = get_fruit_knowledge(fname)
                    room = kb['shelf_life_days']['room_temp']['Ripe']
                    fridge = kb['shelf_life_days']['refrigerated']['Ripe']
                    return {
                        'reply': (
                            f'Approximate shelf-life estimate for Ripe {fname}: {room[0]}–{room[1]} days at room temperature, '
                            f'or {fridge[0]}–{fridge[1]} days refrigerated (varies by initial ripeness and handling; '
                            'estimate only, not an exact expiry date).'
                        ),
                        'source': 'local_kb',
                    }

    # Delegate fruit / ripeness / storage / nutrition / browning questions to Fruit Doctor KB
    mentions_known_fruit = any(f.lower() in q for f in DISPLAY_FRUIT_CHOICES)
    mentions_stage = any(s.lower() in q for s in RIPENESS_EXPLANATIONS)
    mentions_domain_kw = any(
        kw in q
        for kw in (
            'brown', 'spot', 'store', 'storage', 'fridge', 'slow', 'ripen',
            'spoil', 'mold', 'eat', 'consume', 'nutrition', 'calorie',
            'vitamin', 'fiber', 'potassium', 'fresh', 'fruit', 'stage',
        )
    )

    if mentions_known_fruit or mentions_stage or (mentions_domain_kw and scan_fruit):
        doctor_res = answer_fruit_doctor_question(
            text,
            fruit_name=scan_fruit or None,
            ripeness=scan_stage if scan_stage in RIPENESS_EXPLANATIONS else None,
        )
        if doctor_res['answered']:
            return {'reply': doctor_res['answer'], 'source': 'fruit_doctor_kb'}

    # Honest limitation when outside local knowledge base
    return {
        'reply': (
            'I cannot answer that from my local FruitLife AI knowledge base. '
            'I can help with ripeness stages, storage guidance, shelf-life estimates, reference nutrition per 100 g, '
            f'your own scans and inventory, and the {len(DISPLAY_FRUIT_CHOICES)} supported fruits: '
            + ', '.join(DISPLAY_FRUIT_CHOICES) + '.'
        ),
        'source': 'limitation',
    }
