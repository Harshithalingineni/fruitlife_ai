"""Fruit Doctor diagnostic and storage guidance service using a controlled KB."""

from core.knowledge.fruit_data import (
    FRUIT_KNOWLEDGE,
    RIPENESS_EXPLANATIONS,
    get_fruit_knowledge,
)
from core.utils.image_utils import DISPLAY_FRUIT_CHOICES

COMMON_TOPICS = [
    ('browning', 'Why is this fruit turning brown?'),
    ('store', 'How should I store this fruit?'),
    ('slow', 'How can I slow down ripening?'),
    ('ripeness', 'What does this ripeness category mean?'),
    ('consume', 'When should I consume this fruit?'),
    ('deterioration', 'What are common visible signs of deterioration?'),
]


def get_fruit_doctor_guide(fruit_name: str, ripeness: str = 'Ripe') -> dict:
    """Return structured Fruit Doctor Q&A cards for a fruit and ripeness stage."""
    kb = get_fruit_knowledge(fruit_name)
    stage_info = RIPENESS_EXPLANATIONS.get(
        ripeness,
        {
            'meaning': 'Ripeness stage indicates visual maturity based on surface features.',
            'default_action': 'Inspect firmness, aroma, and skin condition manually before eating.',
        },
    )

    qa_items = [
        {
            'question': f'Why might {fruit_name} turn brown or develop dark spots?',
            'answer': kb['browning_cause'],
        },
        {
            'question': f'How should I store {fruit_name}?',
            'answer': kb['storage_guide'],
        },
        {
            'question': f'How can I slow down ripening in {fruit_name}?',
            'answer': kb['slow_ripening'],
        },
        {
            'question': f'What does the "{ripeness}" ripeness category mean?',
            'answer': stage_info['meaning'],
        },
        {
            'question': f'When should I consume this {fruit_name}?',
            'answer': stage_info['default_action'],
        },
        {
            'question': f'What are common visible signs of deterioration in {fruit_name}?',
            'answer': kb['visible_deterioration'],
        },
    ]

    return {
        'fruit_name': fruit_name,
        'ripeness': ripeness,
        'ethylene_note': kb['ethylene_note'],
        'qa_items': qa_items,
        'safety_note': (
            'Fruit Doctor provides general post-harvest storage and visual quality education only. '
            'It cannot make medical or definitive food-safety determinations from an image.'
        ),
    }


def answer_fruit_doctor_question(
    question: str,
    fruit_name: str | None = None,
    ripeness: str | None = None,
) -> dict:
    """Answer a specific Fruit Doctor query from the controlled knowledge base."""
    q = (question or '').strip()
    if not q:
        return {
            'answered': False,
            'answer': 'Please enter a question about fruit storage, ripening, browning, or visible deterioration.',
            'topic': 'empty',
        }

    q_lower = q.lower()

    # Detect fruit mentioned in question if not explicitly chosen
    detected_fruit = fruit_name
    for fname in DISPLAY_FRUIT_CHOICES:
        if fname.lower() in q_lower:
            detected_fruit = fname
            break

    # Detect ripeness stage mentioned in question
    detected_stage = ripeness
    for stage in RIPENESS_EXPLANATIONS:
        if stage.lower() in q_lower:
            detected_stage = stage
            break

    if not detected_fruit or detected_fruit not in FRUIT_KNOWLEDGE:
        if detected_stage and detected_stage in RIPENESS_EXPLANATIONS:
            info = RIPENESS_EXPLANATIONS[detected_stage]
            return {
                'answered': True,
                'fruit_name': None,
                'ripeness': detected_stage,
                'answer': f'{detected_stage}: {info["meaning"]} Recommended action: {info["default_action"]}',
                'safety_note': 'General ripeness guidance only; inspect manually before consumption.',
            }
        return {
            'answered': False,
            'fruit_name': None,
            'ripeness': detected_stage,
            'answer': (
                f'My knowledge base covers these {len(DISPLAY_FRUIT_CHOICES)} fruits: '
                + ', '.join(DISPLAY_FRUIT_CHOICES)
                + '. Please select a fruit or mention one of them in your question.'
            ),
            'safety_note': 'Fruit Doctor only answers from its documented post-harvest knowledge base.',
        }

    kb = get_fruit_knowledge(detected_fruit)
    stage = detected_stage or 'Ripe'
    stage_info = RIPENESS_EXPLANATIONS.get(stage, RIPENESS_EXPLANATIONS['Ripe'])

    if any(w in q_lower for w in ('brown', 'spot', 'black', 'bruise', 'dark')):
        ans = f'Browning / Darkening in {detected_fruit}: {kb["browning_cause"]}'
    elif any(w in q_lower for w in ('slow', 'delay', 'longer', 'extend', 'keep fresh')):
        ans = f'Slowing ripening in {detected_fruit}: {kb["slow_ripening"]}'
    elif any(w in q_lower for w in ('store', 'storage', 'fridge', 'refrigerat', 'keep')):
        ans = f'Storing {detected_fruit}: {kb["storage_guide"]} ({kb["ethylene_note"]})'
    elif any(w in q_lower for w in ('spoil', 'rot', 'mold', 'bad', 'deteriorat', 'safe', 'eat')):
        ans = (
            f'Visible deterioration signs in {detected_fruit}: {kb["visible_deterioration"]} '
            'Note: visual cues alone cannot guarantee food safety — always check smell, firmness, and inside before eating.'
        )
    elif any(w in q_lower for w in ('when', 'consume', 'ready', 'mean', 'stage', 'ripeness')):
        ans = (
            f'{detected_fruit} ({stage}): {stage_info["meaning"]} '
            f'Guidance: {stage_info["default_action"]}'
        )
    elif any(w in q_lower for w in ('nutrition', 'calorie', 'vitamin', 'fiber', 'potassium')):
        nut = kb['nutrition_per_100g']
        ans = (
            f'Reference nutrition for {detected_fruit} (per 100 g): '
            f'{nut["calories_kcal"]} kcal, Carbs {nut["carbohydrates_g"]} g, '
            f'Protein {nut["protein_g"]} g, Fat {nut["fat_g"]} g, Fiber {nut["fiber_g"]} g, '
            f'Vitamin C {nut["vitamin_c_mg"]} mg, Potassium {nut["potassium_mg"]} mg. '
            f'Source: {nut["source"]}.'
        )
    else:
        ans = (
            f'{detected_fruit} guidance: {kb["storage_guide"]} '
            f'To slow ripening: {kb["slow_ripening"]} '
            f'Watch for: {kb["visible_deterioration"]}'
        )

    return {
        'answered': True,
        'fruit_name': detected_fruit,
        'ripeness': stage,
        'answer': ans,
        'safety_note': (
            'Guidance comes from the documented FruitLife AI knowledge base and is not a medical or lab food-safety verdict.'
        ),
    }
