"""Approximate shelf-life forecasting service based on documented baselines."""

from datetime import timedelta
from django.utils import timezone
from core.knowledge.fruit_data import FRUIT_KNOWLEDGE, RIPENESS_EXPLANATIONS, get_fruit_knowledge

STORAGE_LABELS = {
    'room_temp': 'Room Temperature (20–25°C)',
    'cool_dry': 'Cool & Dry Pantry (15–20°C)',
    'refrigerated': 'Refrigerated (2–6°C)',
    'paper_bag': 'Paper Bag (Ripening)',
}


def forecast_shelf_life(
    fruit_name: str,
    ripeness: str,
    storage_condition: str = 'room_temp',
    surface_obs: dict | None = None,
    iot_reading: dict | None = None,
) -> dict:
    """Compute an approximate remaining shelf-life range and storage recommendations."""
    kb = get_fruit_knowledge(fruit_name)
    storage_key = storage_condition if storage_condition in STORAGE_LABELS else 'room_temp'
    storage_table = kb['shelf_life_days'].get(storage_key, kb['shelf_life_days']['room_temp'])
    base_min, base_max = storage_table.get(ripeness, (1, 3))

    adj_min = float(base_min)
    adj_max = float(base_max)
    factors = [
        f'Fruit type: {fruit_name}',
        f'Predicted ripeness stage: {ripeness}',
        f'Storage condition: {STORAGE_LABELS[storage_key]}',
    ]
    recommendations = []

    stage_info = RIPENESS_EXPLANATIONS.get(ripeness, {})
    if stage_info.get('default_action'):
        recommendations.append(stage_info['default_action'])
    if kb.get('storage_guide'):
        recommendations.append(kb['storage_guide'])

    # Surface condition adjustment
    dark_pct = float((surface_obs or {}).get('dark_pct', 0.0))
    if ripeness != 'Spoiled' and dark_pct >= 20.0:
        adj_min = max(0.0, adj_min * 0.7)
        adj_max = max(adj_min, adj_max * 0.75)
        factors.append(f'Visible dark surface regions ({dark_pct}%) reduced estimate.')
        recommendations.append(
            'Separate any bruised or darkened fruit from healthy fruit and inspect manually before eating.'
        )

    # IoT environmental adjustment (only if actual reading is supplied)
    if iot_reading and iot_reading.get('temperature') is not None:
        temp = float(iot_reading['temperature'])
        hum = float(iot_reading.get('humidity', 60.0))
        factors.append(f'Latest connected IoT sensor reading: {temp:.1f}°C, {hum:.1f}% RH')

        if ripeness != 'Spoiled' and storage_key != 'refrigerated':
            if temp >= 28.0:
                adj_min = max(0.0, adj_min * 0.7)
                adj_max = max(adj_min, adj_max * 0.75)
                recommendations.append(
                    f'Ambient temperature is warm ({temp:.1f}°C); move fruit to a cooler spot to slow ripening.'
                )
            elif temp <= 14.0 and adj_max > 0:
                adj_max = adj_max * 1.15
        if hum >= 85.0:
            recommendations.append(
                f'High humidity ({hum:.1f}%) detected; improve ventilation to reduce surface mold risk.'
            )
        elif hum <= 35.0:
            recommendations.append(
                f'Low humidity ({hum:.1f}%) detected; fruit may dehydrate/wrinkle faster if uncovered.'
            )

    if ripeness == 'Spoiled':
        final_min, final_max = 0, 0
        range_text = '0 days (visibly deteriorated)'
        midpoint_days = 0
        consume_by_date = None
    else:
        final_min = max(0, int(round(adj_min)))
        final_max = max(final_min, int(round(adj_max)))
        if final_min == final_max:
            range_text = f'Approx. {final_max} day{"s" if final_max != 1 else ""}'
        else:
            range_text = f'Approx. {final_min}–{final_max} days'
        midpoint_days = max(1 if final_max > 0 else 0, int(round((final_min + final_max) / 2)))
        consume_by_date = (timezone.localdate() + timedelta(days=midpoint_days)).isoformat()

    if kb.get('ethylene_note'):
        recommendations.append(kb['ethylene_note'])

    # Deduplicate recommendations while preserving order
    unique_recs = list(dict.fromkeys(recommendations))

    return {
        'range_text': range_text,
        'min_days': final_min,
        'max_days': final_max,
        'midpoint_days': midpoint_days,
        'estimated_consume_by': consume_by_date,
        'storage_condition': storage_key,
        'storage_label': STORAGE_LABELS[storage_key],
        'factors_considered': factors,
        'recommendations': unique_recs,
        'summary': (
            f'{range_text} under {STORAGE_LABELS[storage_key]}. '
            'This is an approximate storage estimate, not an exact expiry date or food-safety guarantee.'
        ),
        'disclaimer': (
            'Estimate only — actual shelf life depends on cultivar, harvest timing, handling, '
            'internal condition, and real-time storage temperature/humidity. Always inspect smell and texture.'
        ),
    }
