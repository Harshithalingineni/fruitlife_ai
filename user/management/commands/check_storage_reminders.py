"""Management command to check inventory storage reminders (can run via Windows Task Scheduler)."""

from django.core.management.base import BaseCommand
from core.services.reminders import generate_inventory_reminders


class Command(BaseCommand):
    help = 'Check active FruitInventory items and create database reminders for upcoming/past check dates.'

    def handle(self, *args, **options):
        created = generate_inventory_reminders()
        self.stdout.write(self.style.SUCCESS(f'Created {created} storage reminder notification(s).'))
