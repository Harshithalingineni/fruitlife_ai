"""Template context processors for user notifications."""

from .models import Notification


def unread_notifications(request):
    """Expose unread notification count for authenticated users."""
    if not getattr(request, 'user', None) or not request.user.is_authenticated:
        return {'unread_notification_count': 0}
    count = Notification.objects.filter(
        user=request.user,
        is_read=False
    ).count()
    return {'unread_notification_count': count}
