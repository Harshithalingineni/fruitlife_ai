"""Create an initial superuser from DJANGO_SUPERUSER_* environment variables if missing.

Useful for platforms without interactive shell access (such as Render Free Tier).
Never stores or hardcodes credentials in source code.
"""

import os
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = 'Idempotently create a superuser from DJANGO_SUPERUSER_USERNAME / EMAIL / PASSWORD env vars.'

    def handle(self, *args, **options):
        username = os.environ.get('DJANGO_SUPERUSER_USERNAME', '').strip()
        email = os.environ.get('DJANGO_SUPERUSER_EMAIL', '').strip()
        password = os.environ.get('DJANGO_SUPERUSER_PASSWORD', '')

        if not username or not password:
            self.stdout.write('DJANGO_SUPERUSER_USERNAME/PASSWORD not set; skipping superuser creation.')
            return

        User = get_user_model()
        existing = User.objects.filter(username=username).first()
        if existing:
            self.stdout.write(f'Superuser "{username}" already exists.')
            return

        User.objects.create_superuser(username=username, email=email, password=password)
        self.stdout.write(self.style.SUCCESS(f'Created superuser "{username}".'))
