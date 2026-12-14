"""Inspect and remove corrupted/undecodable rows from django_session without touching user data."""

from django.contrib.sessions.backends.db import SessionStore
from django.contrib.sessions.models import Session
from django.core import signing
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = 'Safely remove undecodable/corrupted rows from django_session (preserves db.sqlite3 and all valid sessions).'

    def handle(self, *args, **options):
        store = SessionStore()
        total = Session.objects.count()
        removed = 0

        for session in Session.objects.all():
            try:
                signing.loads(
                    session.session_data,
                    salt=store.key_salt,
                    serializer=store.serializer,
                )
            except Exception as exc:
                self.stdout.write(
                    f'Removing corrupted/stale session {session.session_key[:8]}... ({type(exc).__name__})'
                )
                session.delete()
                removed += 1

        self.stdout.write(
            self.style.SUCCESS(
                f'Checked {total} session(s); removed {removed} corrupted session row(s).'
            )
        )
