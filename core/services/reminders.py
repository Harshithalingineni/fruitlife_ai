"""Database reminder generator for inventory storage checks."""

from datetime import timedelta
from django.utils import timezone
from user.models import FruitInventory, Notification


def generate_inventory_reminders(user=None) -> int:
    """Inspect active inventory items and create reminders for approaching consumption dates.

    Never automatically claims a fruit has spoiled just because an estimated date passed;
    instead prompts the user to manually check the fruit.
    """
    today = timezone.localdate()
    soon_cutoff = today + timedelta(days=2)

    qs = FruitInventory.objects.select_related('user').filter(
        status__in=['Active', 'Check Soon'],
        estimated_consume_by__isnull=False,
        estimated_consume_by__lte=soon_cutoff,
    )
    if user is not None:
        qs = qs.filter(user=user)

    created_count = 0
    recent_cutoff = timezone.now() - timedelta(hours=24)

    for item in qs:
        days_left = (item.estimated_consume_by - today).days
        if days_left < 0:
            category = 'Check Soon'
            title = f'Check {item.fruit_name} (estimated window passed)'
            message = (
                f'Your batch of {item.fruit_name} ({item.quantity} {item.unit}) passed its '
                f'estimated storage window ({item.estimated_consume_by:%d %b %Y}). '
                'Please inspect firmness, smell, and skin condition manually before eating.'
            )
            if item.status == 'Active':
                item.status = 'Check Soon'
                item.save(update_fields=['status', 'updated_at'])
        elif days_left == 0:
            category = 'Consume Soon'
            title = f'{item.fruit_name}: estimated consumption window today'
            message = (
                f'Your {item.fruit_name} ({item.quantity} {item.unit}) is near the end of its '
                'estimated storage window today. Inspect and enjoy soon if still fresh.'
            )
        else:
            category = 'Inventory Reminder'
            title = f'{item.fruit_name}: check within {days_left} day{"s" if days_left != 1 else ""}'
            message = (
                f'Estimated remaining storage window for {item.fruit_name} ({item.quantity} {item.unit}) '
                f'is ~{days_left} day{"s" if days_left != 1 else ""} (by {item.estimated_consume_by:%d %b %Y}).'
            )

        already_notified = Notification.objects.filter(
            user=item.user,
            related_inventory=item,
            category=category,
            created_at__gte=recent_cutoff,
        ).exists()
        if not already_notified:
            Notification.objects.create(
                user=item.user,
                category=category,
                title=title,
                message=message,
                related_inventory=item,
            )
            created_count += 1

    return created_count
