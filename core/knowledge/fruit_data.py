"""Documented fruit reference nutrition, shelf-life baselines, and Fruit Doctor KB.

Nutrition figures are standard reference values per 100 g raw edible portion
(USDA FoodData Central / standard food composition tables). They are NEVER
claimed to be measured directly from a photograph.
"""

RIPENESS_EXPLANATIONS = {
    'Unripe': {
        'meaning': 'Fruit is still firm and developing sugars, aroma, and full skin color.',
        'default_action': 'Allow additional ripening at room temperature (or in a breathable paper bag for climacteric fruits) before eating.',
    },
    'Turning': {
        'meaning': 'Fruit is actively transitioning from unripe to ripe, with color shifting and gradual softening.',
        'default_action': 'Monitor daily; keep at room temperature until desired ripeness, then refrigerate if you want to slow further softening.',
    },
    'Ripe': {
        'meaning': 'Fruit shows typical peak-ripeness color and texture indicators.',
        'default_action': 'Consume soon for peak quality, or refrigerate promptly (for chill-tolerant fruits) to extend freshness.',
    },
    'Overripe': {
        'meaning': 'Fruit shows visual signs of being past peak ripeness (deeper coloration, darkening, or wrinkling).',
        'default_action': 'Inspect manually for firmness and odor; consume immediately or use in smoothies/cooking if otherwise sound.',
    },
    'Spoiled': {
        'meaning': 'Visual features resemble spoilage indicators (heavy darkening, surface breakdown, or mold-like patches).',
        'default_action': 'Do not rely on an image alone — inspect smell, texture, and inside carefully; discard if any decay, mold, or off-odor is present.',
    },
}

FRUIT_KNOWLEDGE = {
    'Apple': {
        'nutrition_per_100g': {
            'calories_kcal': 52,
            'carbohydrates_g': 13.8,
            'protein_g': 0.3,
            'fat_g': 0.2,
            'fiber_g': 2.4,
            'vitamin_c_mg': 4.6,
            'potassium_mg': 107,
            'source': 'USDA FoodData Central reference (raw apple with skin, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (7, 14), 'Turning': (5, 10), 'Ripe': (4, 7), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (10, 21), 'Turning': (7, 14), 'Ripe': (7, 10), 'Overripe': (1, 3), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (21, 35), 'Turning': (14, 28), 'Ripe': (14, 21), 'Overripe': (2, 4), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (4, 8), 'Turning': (3, 6), 'Ripe': (2, 4), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Store crisp apples in the refrigerator crisper drawer (2–4°C) away from leafy greens, as apples release ethylene gas.',
        'slow_ripening': 'Refrigerate immediately in a perforated bag and keep separated from bananas or avocados.',
        'browning_cause': 'Whole apples brown due to bruising, cold-storage scald, or tissue senescence; cut apples brown rapidly from polyphenol oxidase (PPO) enzyme oxidation.',
        'visible_deterioration': 'Shriveling skin, soft sunken bruises, dull brown spots, or fuzzy mold near the stem or calyx.',
        'ethylene_note': 'High ethylene producer — accelerates ripening of nearby produce.',
    },
    'Banana': {
        'nutrition_per_100g': {
            'calories_kcal': 89,
            'carbohydrates_g': 22.8,
            'protein_g': 1.1,
            'fat_g': 0.3,
            'fiber_g': 2.6,
            'vitamin_c_mg': 8.7,
            'potassium_mg': 358,
            'source': 'USDA FoodData Central reference (raw banana, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (4, 7), 'Turning': (2, 4), 'Ripe': (1, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (5, 8), 'Turning': (3, 5), 'Ripe': (2, 3), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (5, 8), 'Turning': (4, 6), 'Ripe': (3, 5), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 4), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Keep unripe/turning bananas at room temperature with good airflow, ideally hung or separated from other ethylene-sensitive fruit.',
        'slow_ripening': 'Wrap the crown/stems tightly, separate individual bananas, or refrigerate once fully ripe (the peel will darken in the fridge, though the flesh remains firmer for a few extra days).',
        'browning_cause': 'Sugar spots and peel browning occur naturally as starch converts to sugar and ethylene triggers cell-wall softening; cold temperatures below 13°C also cause chilling-induced peel browning.',
        'visible_deterioration': 'Weeping liquid, split skin, pervasive black mushy patches, fermented odor, or white/grey mold at the stem.',
        'ethylene_note': 'Strong ethylene producer; ripens quickly in closed bags.',
    },
    'Custard Apple': {
        'nutrition_per_100g': {
            'calories_kcal': 94,
            'carbohydrates_g': 23.6,
            'protein_g': 2.1,
            'fat_g': 0.3,
            'fiber_g': 4.4,
            'vitamin_c_mg': 36.3,
            'potassium_mg': 247,
            'source': 'USDA FoodData Central reference (raw sugar-apple / custard apple, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (3, 5), 'Turning': (1, 3), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (3, 6), 'Turning': (2, 3), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (4, 6), 'Turning': (3, 4), 'Ripe': (2, 3), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 3), 'Turning': (1, 2), 'Ripe': (1, 1), 'Overripe': (0, 0), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Ripen firm custard apples at room temperature until segments give gently to light pressure; refrigerate only after ripe to avoid chilling injury.',
        'slow_ripening': 'Once just ripe, move to a cool pantry or refrigerator (around 5–7°C) and consume within 2–3 days.',
        'browning_cause': 'Custard apple skin darkens naturally along segment seams during ripening, and can blacken rapidly if refrigerated while still unripe.',
        'visible_deterioration': 'Mushy collapsed segments, sour/fermented smell, oozing juice, or mold between scale crevices.',
        'ethylene_note': 'Climacteric fruit — softens rapidly after harvest.',
    },
    'Dragon Fruit': {
        'nutrition_per_100g': {
            'calories_kcal': 57,
            'carbohydrates_g': 15.2,
            'protein_g': 0.4,
            'fat_g': 0.1,
            'fiber_g': 3.1,
            'vitamin_c_mg': 4.3,
            'potassium_mg': 116,
            'source': 'USDA FoodData Central reference (raw pitaya / dragon fruit, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (3, 5), 'Turning': (2, 4), 'Ripe': (2, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (4, 6), 'Turning': (3, 5), 'Ripe': (2, 4), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (6, 10), 'Turning': (5, 8), 'Ripe': (4, 7), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 4), 'Turning': (2, 3), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Store ripe dragon fruit in a sealed container or crisper drawer in the refrigerator to prevent moisture loss.',
        'slow_ripening': 'Keep cool (4–7°C) and avoid stacking heavy items on top of the soft fins/bracts.',
        'browning_cause': 'Dry brown tips on the green bracts are normal aging/dehydration; dark wet blotches on the body indicate bruising or fungal decay.',
        'visible_deterioration': 'Shriveled leathery skin with sunken dark wet spots, slimy texture, or mold around the stem.',
        'ethylene_note': 'Low ethylene sensitivity; does not improve much in sweetness after picking.',
    },
    'Grape': {
        'nutrition_per_100g': {
            'calories_kcal': 69,
            'carbohydrates_g': 18.1,
            'protein_g': 0.7,
            'fat_g': 0.2,
            'fiber_g': 0.9,
            'vitamin_c_mg': 3.2,
            'potassium_mg': 191,
            'source': 'USDA FoodData Central reference (raw grapes, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (2, 3), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (3, 4), 'Turning': (2, 3), 'Ripe': (2, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (7, 12), 'Turning': (6, 10), 'Ripe': (5, 10), 'Overripe': (1, 3), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (1, 2), 'Turning': (1, 2), 'Ripe': (1, 1), 'Overripe': (0, 0), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Refrigerate unwashed grapes in a ventilated bag or perforated container at 0–4°C; wash only right before eating.',
        'slow_ripening': 'Keep dry and cold; moisture trapped on skins accelerates gray mold (Botrytis).',
        'browning_cause': 'Brown, brittle stems and darkened berries indicate dehydration and post-harvest aging.',
        'visible_deterioration': 'Wrinkled sticky berries, leaking juice, detached mushy fruit, or white/gray fuzzy mold.',
        'ethylene_note': 'Non-climacteric — grapes do not ripen sweeter after harvest.',
    },
    'Kiwi': {
        'nutrition_per_100g': {
            'calories_kcal': 61,
            'carbohydrates_g': 14.7,
            'protein_g': 1.1,
            'fat_g': 0.5,
            'fiber_g': 3.0,
            'vitamin_c_mg': 92.7,
            'potassium_mg': 312,
            'source': 'USDA FoodData Central reference (raw green kiwifruit, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (4, 7), 'Turning': (2, 4), 'Ripe': (1, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (5, 9), 'Turning': (3, 5), 'Ripe': (2, 4), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (14, 28), 'Turning': (10, 18), 'Ripe': (5, 10), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 4), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Keep firm kiwis at room temperature to soften, then refrigerate ripe kiwis in a vented bag.',
        'slow_ripening': 'Store unripe or just-ripe kiwis in the refrigerator away from apples and bananas.',
        'browning_cause': 'Deepening skin darkness and wrinkling occur from moisture loss and enzymatic breakdown after peak ripeness.',
        'visible_deterioration': 'Severely shriveled skin, collapsing soft spots, weeping juice, or fermented smell.',
        'ethylene_note': 'Highly sensitive to ethylene — softens fast near apples or bananas.',
    },
    'Mango': {
        'nutrition_per_100g': {
            'calories_kcal': 60,
            'carbohydrates_g': 15.0,
            'protein_g': 0.8,
            'fat_g': 0.4,
            'fiber_g': 1.6,
            'vitamin_c_mg': 36.4,
            'potassium_mg': 168,
            'source': 'USDA FoodData Central reference (raw mango, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (4, 7), 'Turning': (2, 4), 'Ripe': (1, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (5, 8), 'Turning': (3, 5), 'Ripe': (2, 4), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (6, 10), 'Turning': (4, 7), 'Ripe': (4, 6), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 4), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 0), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Ripen firm mangoes at room temperature; once slightly yielding and aromatic, refrigerate to hold freshness.',
        'slow_ripening': 'Refrigerate ripe mangoes at 4–6°C; avoid chilling rock-hard green mangoes below 10°C to prevent chilling injury.',
        'browning_cause': 'Small dark freckles can appear from anthracnose or sugar-spot aging on ripe skin; sunken black rings around the stem indicate decay.',
        'visible_deterioration': 'Black sunken lesions, sap leakage, overly mushy flesh, or sour alcoholic odor.',
        'ethylene_note': 'Climacteric fruit — responds well to paper-bag ripening.',
    },
    'Orange': {
        'nutrition_per_100g': {
            'calories_kcal': 47,
            'carbohydrates_g': 11.8,
            'protein_g': 0.9,
            'fat_g': 0.1,
            'fiber_g': 2.4,
            'vitamin_c_mg': 53.2,
            'potassium_mg': 181,
            'source': 'USDA FoodData Central reference (raw navel/sweet orange, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (6, 10), 'Turning': (5, 8), 'Ripe': (4, 7), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (10, 14), 'Turning': (7, 12), 'Ripe': (7, 10), 'Overripe': (1, 3), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (18, 28), 'Turning': (14, 24), 'Ripe': (14, 21), 'Overripe': (2, 4), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (4, 7), 'Turning': (3, 6), 'Ripe': (2, 5), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Store loose in a breathable mesh bag in the refrigerator crisper drawer (3–6°C); avoid airtight plastic bags that trap condensation.',
        'slow_ripening': 'Keep cool, dry, and ventilated; discard or separate any single orange showing soft spots immediately.',
        'browning_cause': 'Pith/rind browning comes from dehydration, stem-end aging, or cold storage breakdown.',
        'visible_deterioration': 'Spongy soft peel patches, white/green powdery mold (Penicillium), or strong fermented citrus odor.',
        'ethylene_note': 'Non-climacteric — does not sweeten further after harvest.',
    },
    'Pineapple': {
        'nutrition_per_100g': {
            'calories_kcal': 50,
            'carbohydrates_g': 13.1,
            'protein_g': 0.5,
            'fat_g': 0.1,
            'fiber_g': 1.4,
            'vitamin_c_mg': 47.8,
            'potassium_mg': 109,
            'source': 'USDA FoodData Central reference (raw pineapple, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (4, 6), 'Turning': (3, 5), 'Ripe': (2, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (5, 7), 'Turning': (3, 5), 'Ripe': (2, 4), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (6, 9), 'Turning': (5, 7), 'Ripe': (4, 6), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (3, 4), 'Turning': (2, 3), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Keep whole pineapple upright in a cool dry spot for 1–3 days; refrigerate once golden or after cutting (in an airtight container).',
        'slow_ripening': 'Refrigerate whole ripe pineapple (at 5–7°C) to preserve aroma and slow fermentation.',
        'browning_cause': 'Base darkening and dull brown eyes occur as sugars ferment or tissue suffers bruising/chilling.',
        'visible_deterioration': 'Soft leaking base, brown wilted crown leaves, mold at the bottom, or sharp vinegar/alcohol odor.',
        'ethylene_note': 'Non-climacteric — color changes slightly after harvest, but starch no longer converts to sugar.',
    },
    'Strawberry': {
        'nutrition_per_100g': {
            'calories_kcal': 32,
            'carbohydrates_g': 7.7,
            'protein_g': 0.7,
            'fat_g': 0.3,
            'fiber_g': 2.0,
            'vitamin_c_mg': 58.8,
            'potassium_mg': 153,
            'source': 'USDA FoodData Central reference (raw strawberries, per 100 g)',
        },
        'shelf_life_days': {
            'room_temp': {'Unripe': (1, 2), 'Turning': (1, 1), 'Ripe': (0, 1), 'Overripe': (0, 0), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (2, 3), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (4, 6), 'Turning': (3, 5), 'Ripe': (2, 4), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (1, 2), 'Turning': (1, 1), 'Ripe': (0, 1), 'Overripe': (0, 0), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Refrigerate unwashed in a single paper-towel-lined ventilated container at 1–4°C; remove bruised berries immediately.',
        'slow_ripening': 'Keep cold and completely dry until right before serving; moisture triggers rapid mold growth.',
        'browning_cause': 'Dark bruised areas result from cellular crushing or over-maturity in fragile berries.',
        'visible_deterioration': 'Watery collapsed patches, white/gray fuzzy mold, or sour fermented aroma.',
        'ethylene_note': 'Non-climacteric — pick and store gently.',
    },
}


def get_fruit_knowledge(fruit_name: str) -> dict:
    """Return documented fruit knowledge or a safe generic fallback."""
    if fruit_name in FRUIT_KNOWLEDGE:
        return FRUIT_KNOWLEDGE[fruit_name]
    return {
        'nutrition_per_100g': None,
        'shelf_life_days': {
            'room_temp': {'Unripe': (3, 5), 'Turning': (2, 3), 'Ripe': (1, 3), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
            'cool_dry': {'Unripe': (4, 7), 'Turning': (3, 4), 'Ripe': (2, 4), 'Overripe': (1, 1), 'Spoiled': (0, 0)},
            'refrigerated': {'Unripe': (7, 14), 'Turning': (5, 10), 'Ripe': (4, 7), 'Overripe': (1, 2), 'Spoiled': (0, 0)},
            'paper_bag': {'Unripe': (2, 4), 'Turning': (1, 2), 'Ripe': (1, 2), 'Overripe': (0, 1), 'Spoiled': (0, 0)},
        },
        'storage_guide': 'Keep clean, dry, and separated from bruised produce.',
        'slow_ripening': 'Store in a cool or refrigerated environment once ripe.',
        'browning_cause': 'Browning is typically caused by enzymatic oxidation, bruising, or natural aging.',
        'visible_deterioration': 'Soft sunken spots, leaking liquid, sour odor, or visible mold.',
        'ethylene_note': 'Monitor moisture and ventilation.',
    }
